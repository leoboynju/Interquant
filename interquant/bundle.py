"""Standalone π₀.₅ bundles for dense, packed Triton, or fused SM89 execution.

Build: python -m interquant build --modules VLE --bits 2 --out work/bundles/VLE_2bit
The directory includes unquantized tensors, packed layers, config, norm and tokenizer.
"""

import ctypes
import dataclasses
import json
import math
import os
import pathlib
import shutil
import stat
import tempfile
import threading
import time

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from interquant import runtime
from interquant.calibration.recipe import (
    LOSSES,
    OBSERVATIONS,
    PROTOCOL,
    RELEASE_VISION,
    check_block,
    check_recipe,
    check_root_values,
    root_batches,
)

ARTIFACTS = runtime.ARTIFACTS
SCOPES = runtime.SCOPES
GEOMETRY = ("shape", "root2", "expic", "transdim1", "transdim2", "orig_ic", "orig_dtype")
_LOAD_LOCK = threading.Lock()


def artifact_paths(modules, bits, directory, kv_directory):
    bit = f"{bits:g}"
    for module in modules:
        source = kv_directory if module in "LE" else directory
        for index in range(SCOPES[module][1]):
            yield source / f"{module}_b{index:02d}_{bit}bit.pt"
    if "E" in modules:
        for name in runtime.EXPERT_EXTRA_LINEARS:
            yield directory / f"root_{name}_{bit}bit.pt"


def layer_name(report, relative):
    if report["modules"] == "R":
        return report["block_index"]
    return f"{SCOPES[report['modules']][0]}{report['block_index']}.{relative}"


def build(modules, bits, out, directory=ARTIFACTS, kv_directory=runtime.KV_ARTIFACTS):
    from openpi.training import config

    if modules not in runtime.MODULES:
        raise ValueError(f"unsupported module scope: {modules}")
    out = pathlib.Path(out)
    sm89_out = out.with_name(out.name + "-sm89") if modules == "VLE" else None
    for destination in (out, sm89_out):
        if destination is not None and os.path.lexists(destination):
            raise FileExistsError(destination)
    paths = list(artifact_paths(modules, bits, directory, kv_directory))
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"calibration incomplete: {missing}")
    packed, reports = {}, []
    for path in paths:
        artifact = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        report = artifact["report"]
        module, index = report["modules"], report["block_index"]
        stem = f"root_{index}" if module == "R" else f"{module}_b{index:02d}"
        if path.name != f"{stem}_{bits:g}bit.pt":
            raise ValueError(f"calibration block mismatch: {path}")
        protocol = report.get("protocol", "block-output-only")
        if report["bits"] != bits:
            raise ValueError(f"wrong calibration bit width: {path}")
        if report.get("calibration_subset") is not None or report.get("observation_ids") is not None:
            raise ValueError(f"expected the full calibration set: {path}")
        calls = OBSERVATIONS * runtime.DENOISE_STEPS if module in "ER" else OBSERVATIONS
        if module == "R":
            calls = root_batches(index, OBSERVATIONS)
            check_root_projection(index, artifact, bits)
        check_block(report, OBSERVATIONS, calls, path)
        for relative, entry in artifact["packed"].items():
            name = layer_name(report, relative)
            if name in packed:
                raise ValueError(f"duplicate quantized layer: {name}")
            packed[name] = entry
        summary = {k: report[k] for k in ("modules", "block_index", "bits", "observations", "calls", "stage1", "stage2")}
        summary.update(protocol=protocol, loss=report.get("loss"))
        if module == "V":
            summary.update(vision_calibration=report["vision_calibration"],
                           views_per_observation=report["views_per_observation"])
        reports.append(summary)
        del artifact

    payload = {}
    source = runtime.CHECKPOINT / "model.safetensors"
    with safe_open(source, framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        expected = runtime.projection_names(modules)
        if not all(f"{name}.weight" in keys for name in expected):
            raise ValueError("source checkpoint lacks required π₀.₅ projections")
        if set(packed) != expected:
            raise ValueError(f"quantized scope mismatch: missing={expected - set(packed)}, extra={set(packed) - expected}")
        aliases = checkpoint.metadata() or {}
        for key in keys:
            if key.endswith(".weight") and key[:-7] in packed:
                if list(checkpoint.get_slice(key).get_shape()) != packed[key[:-7]]["shape"]:
                    raise ValueError(f"weight shape mismatch: {key}")
                continue
            payload[key] = checkpoint.get_tensor(key).contiguous()
    geometry = {}
    for name, entry in packed.items():
        geometry[name] = {field: entry[field] for field in GEOMETRY}
        for field in runtime.PACKED_FIELDS:
            payload[f"quant.{name}.{field}"] = entry[field].contiguous()

    cfg = dataclasses.replace(config.get_config("pi05_libero").model, pytorch_compile_mode=None)
    meta = {"format": "pi05-liftquant-v1", "modules": modules, "bits": bits,
            "calibration_protocol": "block-output-only" if modules == "V" else PROTOCOL,
            "backend": runtime.DENSE, "model_config": dataclasses.asdict(cfg),
            "quantized": geometry, "aliases": aliases, "calibration": reports,
            "source_checkpoint_bytes": source.stat().st_size,
            "source_commit": runtime.openpi_commit()}
    if "V" in modules:
        meta["vision_calibration"] = RELEASE_VISION
    norm = runtime.ASSETS / runtime.ASSET_ID / "norm_stats.json"
    tokenizer = pathlib.Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model"
    meta["original_deployment_bytes"] = (source.stat().st_size + norm.stat().st_size + tokenizer.stat().st_size
                                         + sum(p.stat().st_size for p in runtime.CHECKPOINT.glob("*.json")))
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = pathlib.Path(tmp) / out.name
        total = _write_bundle(stage, meta, payload, norm, tokenizer)
        if sm89_out is None:
            _rename_noreplace(stage, out)
        else:
            from .inference.sm89 import repack_weights

            repack_weights(payload, geometry)
            fused_meta = {**meta, "format": runtime.FUSED_FORMAT, "backend": runtime.FUSED}
            fused_stage = stage.with_name(sm89_out.name)
            fused_total = _write_bundle(fused_stage, fused_meta, payload, norm, tokenizer)
            # Only roll back entries created by this build, including nested asset directories.
            owned = {p.relative_to(stage): p.lstat() for p in (stage, *stage.rglob("*"))}
            _rename_noreplace(stage, out)
            try:
                _rename_noreplace(fused_stage, sm89_out)
            except BaseException:
                _remove_bundle(out, owned)
                raise
    _print_bundle(out, meta, total)
    if sm89_out is not None:
        _print_bundle(sm89_out, fused_meta, fused_total)
    return out


def _write_bundle(out, meta, payload, norm, tokenizer):
    calibration_recipe(meta)
    out.mkdir()
    save_file(payload, str(out / "model.safetensors"))
    norm_out = out / "assets" / runtime.ASSET_ID / "norm_stats.json"
    norm_out.parent.mkdir(parents=True)
    shutil.copy2(norm, norm_out)
    tokenizer_out = out / "cache/big_vision/paligemma_tokenizer.model"
    tokenizer_out.parent.mkdir(parents=True)
    shutil.copy2(tokenizer, tokenizer_out)
    (out / "bundle.json").write_text(json.dumps(meta, indent=1))
    return sum(p.stat().st_size for p in out.rglob("*") if p.is_file())


def _rename_noreplace(source, destination):
    # Linux renameat2(AT_FDCWD, ..., RENAME_NOREPLACE) also protects empty destinations.
    renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
    renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    renameat2.restype = ctypes.c_int
    if renameat2(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), destination)


def _remove_bundle(path, owned):
    for relative, original in reversed(owned.items()):
        entry = path / relative
        try:
            if os.path.samestat(original, entry.lstat()):
                if stat.S_ISDIR(original.st_mode):
                    entry.rmdir()
                else:
                    entry.unlink()
        except OSError:
            continue  # A concurrent change must not mask the publication failure.


def _print_bundle(out, meta, total):
    print(json.dumps({"bundle": str(out), "modules": meta["modules"], "bits": meta["bits"], "format": meta["format"],
                      "quantized_layers": len(meta["quantized"]), "deployment_bytes": total,
                      "original_deployment_bytes": meta["original_deployment_bytes"],
                      "reduction": 1 - total / meta["original_deployment_bytes"]}), flush=True)


def calibration_recipe(meta):
    modules = meta["modules"]
    reports = meta["calibration"]
    observations, = {report["observations"] for report in reports}
    recipe = {key: meta[key] for key in ("modules", "bits", "calibration_protocol", "calibration_subset", "init_seed",
                                         "vision_calibration", "views_per_observation", "name") if key in meta}
    recipe["observations"] = observations
    expected_blocks = {(m, i) for m in modules for i in range(SCOPES[m][1])}
    if "E" in modules:
        expected_blocks.update(("R", name) for name in runtime.EXPERT_EXTRA_LINEARS)
    if len(reports) != len(expected_blocks) or {(r["modules"], r["block_index"]) for r in reports} != expected_blocks:
        raise ValueError("expected one calibration report per block and extra expert projection")
    if meta["format"] == runtime.FUSED_FORMAT:
        recipe.update(format=runtime.FUSED_FORMAT, backend=meta["backend"])
    check_recipe(recipe)
    for report in reports:
        module = report["modules"]
        expected = PROTOCOL if module in "LE" else "block-output-only"
        # Published bundles predate per-block vision metadata and carry the protocol at the top level.
        if module == "V" and "name" not in recipe:
            check_block(report, OBSERVATIONS, OBSERVATIONS, report["block_index"])
        elif (report.get("loss") != LOSSES.get(module) or "vision_calibration" in report
              or report.get("views_per_observation") is not None):
            raise ValueError(f"unexpected calibration metadata for {module} block {report['block_index']}")
        if report.get("protocol") != expected or report["bits"] != meta["bits"]:
            raise ValueError(f"inconsistent calibration for {module} block {report['block_index']}")
    return recipe


def check_root_projection(name, artifact, bits):
    key = f"{name}.linear"
    if set(artifact["packed"]) != {key}:
        raise ValueError(f"expected exactly one root projection: {key}")
    weight = artifact["weights"][key]
    with safe_open(runtime.CHECKPOINT / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        shape = checkpoint.get_slice(f"{name}.weight").get_shape()
    entry = artifact["packed"][key]
    check_projection(name, entry, weight, True, bits, prepacked=False)
    check_root_values(name, shape, weight, entry)


def check_projection(name, entry, weight, has_bias, bits, *, prepacked):
    """Check the LiftQuant buffer layout before resuming training or running SM89 kernels."""
    n, k = weight.shape
    d2 = 128 if k > 10000 else 64
    d1 = math.ceil(k / d2)
    d3 = int(d2 * bits)
    lifted_k = d1 * d3
    root2 = 16 if bits == 4 else int(bits * 8)
    if (entry["shape"] != [n, k] or entry["orig_dtype"] != str(weight.dtype) or entry["orig_ic"] != k
            or (entry["transdim1"], entry["transdim2"], entry["expic"], entry["root2"])
            != (d1, d2, d1 * d2, root2)
            or any(type(value) is not int for value in entry["shape"])
            or any(type(entry[key]) is not int for key in ("transdim1", "transdim2", "expic", "orig_ic", "root2"))):
        raise ValueError(f"invalid SM89 projection geometry: {name}")

    repacked = prepacked and weight.dtype == torch.bfloat16
    transform_dtype = torch.float16 if repacked else torch.float32
    if repacked:
        pair = name.startswith((runtime.V_PREFIX, runtime.L_PREFIX)) and n != 256
        packed_shape = (lifted_k // 32, math.ceil(n / 128) * 128 if pair else n)
        packed_dtype = torch.int32
    else:
        packed_shape = (n * lifted_k // 8,)
        packed_dtype = torch.uint8
    expected = {"packed": (packed_shape, packed_dtype), "scale": ((n, 1), torch.float32),
                "a1": ((d1 * d2,), torch.float32), "a2": ((lifted_k,), torch.float32),
                "trans_left": ((d1, d1), transform_dtype), "trans_right": ((d3, d2), transform_dtype)}
    for field, (shape, dtype) in expected.items():
        tensor = entry[field]
        if tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError(f"invalid SM89 tensor layout: {name}.{field}; expected {shape} {dtype}")
    bias = entry["bias"]
    if (bias is not None) != has_bias or (bias is not None and bias.shape != (n,)):
        raise ValueError(f"invalid SM89 projection bias: {name}")


def load_policy(path, device="cuda:0", *, packed=False, fused=False):
    """Load a local policy. Use fused=True for the published SM89 weights."""
    # Accelerate patches parameter registration and OpenPI reads a process-wide cache path.
    with _LOAD_LOCK:
        return _load_policy(path, device, packed, fused)


def _load_policy(path, device, packed, fused):
    started = time.monotonic()
    path = pathlib.Path(path).resolve()
    meta = json.loads((path / "bundle.json").read_text())
    prepacked = meta["format"] == runtime.FUSED_FORMAT
    if prepacked and not fused:
        raise ValueError("Published SM89 bundles require fused=True (packed-fused backend)")
    if not prepacked and meta["format"] != "pi05-liftquant-v1":
        raise ValueError("Expected a canonical pi05-liftquant-v1 bundle")
    if packed and fused:
        raise ValueError("Choose one weight backend: packed or fused")
    if fused:
        if meta["modules"] != "VLE" or meta["bits"] not in (2, 2.5, 3, 4):
            raise ValueError("packed-fused requires a VLE bundle at 2, 2.5, 3, or 4 bits")
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (8, 9):
            raise ValueError("packed-fused requires an NVIDIA CUDA device with compute capability 8.9 (SM89)")
    if meta["modules"] not in runtime.MODULES or set(meta["quantized"]) != runtime.projection_names(meta["modules"]):
        raise ValueError("bundle projection names do not match the declared module scope")
    recipe = calibration_recipe(meta)
    tokenizer = path / "cache/big_vision/paligemma_tokenizer.model"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"Missing bundle tokenizer: {tokenizer}")

    from accelerate import init_empty_weights
    from openpi.models.pi0_config import Pi0Config
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training import config

    if fused:
        from .inference.sm89 import fused_linear, grouped_expert
    elif packed:
        from .inference.packed_linear import PackedLinear
    else:
        from .calibration.blocks import decode_packed

    cfg = config.get_config("pi05_libero")
    if fused:
        model_config = dataclasses.replace(cfg.model, pytorch_compile_mode=None)
        if meta["model_config"] != dataclasses.asdict(model_config):
            raise ValueError("packed-fused requires the standard uncompiled pi05_libero model configuration")
    else:
        model_config = Pi0Config(**meta["model_config"])
    cfg = dataclasses.replace(cfg, model=model_config)
    with init_empty_weights():
        model = PI0Pytorch(cfg.model)
    blob = load_file(str(path / "model.safetensors"), device="cpu")
    if prepacked or "paligemma_with_expert.gemma_expert.lm_head.weight" not in blob:
        model.paligemma_with_expert.gemma_expert.lm_head = None
    dtypes = {name: value.dtype for name, value in model.state_dict().items()}
    state = {key: value.to(dtypes[key]) for key, value in blob.items() if not key.startswith("quant.")}
    for name, geometry in meta["quantized"].items():
        target = model.get_submodule(name)
        if list(target.weight.shape) != geometry["shape"]:
            raise ValueError(f"bundle projection shape mismatch: {name}")
        entry = dict(geometry)
        entry.update({field: blob[f"quant.{name}.{field}"] for field in runtime.PACKED_FIELDS})
        if packed or fused:
            entry["bias"] = state.pop(f"{name}.bias", None)
            if fused:
                check_projection(name, entry, target.weight, target.bias is not None, meta["bits"], prepacked=prepacked)
                entry["prepacked"] = prepacked
                layer = fused_linear(name, entry)
            else:
                layer = PackedLinear(entry)
            model.set_submodule(name, layer)
            state.update({f"{name}.{key}": value for key, value in layer.state_dict().items()})
        else:
            state[f"{name}.weight"] = decode_packed(entry).to(dtypes[f"{name}.weight"])
    for alias, target in meta["aliases"].items():
        state[alias] = state[target]
    model.load_state_dict(state, strict=True, assign=True)
    # Restore tied parameters before moving to the device so storage stays shared.
    for alias, target in meta["aliases"].items():
        parent, _, attribute = alias.rpartition(".")
        setattr(model.get_submodule(parent), attribute, model.get_parameter(target))
    if packed or fused:
        model.paligemma_with_expert.gemma_expert.lm_head = None
    del blob, state

    # OpenPI changes permissions on its cache root. Keep the model directory read-only.
    with tempfile.TemporaryDirectory() as tmp:
        cache = pathlib.Path(tmp) / "cache"
        (cache / "big_vision").mkdir(parents=True)
        shutil.copyfile(tokenizer, cache / "big_vision" / tokenizer.name)
        previous_cache = os.environ.get("OPENPI_DATA_HOME")
        os.environ["OPENPI_DATA_HOME"] = str(cache)
        try:
            policy = runtime.make_policy(model, cfg, path / "assets", device)
        finally:
            if previous_cache is None:
                os.environ.pop("OPENPI_DATA_HOME")
            else:
                os.environ["OPENPI_DATA_HOME"] = previous_cache
    policy._quantization = meta
    if fused:
        grouped_expert.install(model.paligemma_with_expert.gemma_expert.model)
        grouped_expert.fuse_prefix(model.paligemma_with_expert.paligemma.language_model)
        backend = runtime.FUSED
    else:
        backend = runtime.PACKED if packed else runtime.DENSE
    policy._quant_report = {**recipe, "backend": backend}
    policy._load_seconds = time.monotonic() - started
    return policy
