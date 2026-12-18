"""Capture FP teachers and calibrate vision blocks and expert input/output projections.

Language and expert transformer blocks use the objectives in interaction.py.
Replay reconstructs each expert's FP prefix from the corresponding language layer.
"""

import copy
import hashlib
import json
import os
import pathlib
import pickle
import tempfile
import time

import numpy as np
import torch
from torch import nn

from interquant import runtime
from interquant.calibration import liftquant as la
from interquant.calibration.blocks import (
    CALIB,
    calib_observations,
    input_stats,
    log,
    replay_kw,
)
from interquant.calibration.recipe import (
    RELEASE_VISION,
    check_block,
    root_batches,
    root_rows,
)

torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))

CAP = runtime.CALIB.parent / "capture"
ART = runtime.ARTIFACTS
SCOPES = runtime.SCOPES


def odir(j):
    return CAP / f"o{j:03d}"


def save_capture(data, path):
    # Preserve the last usable capture if serialization fails or runs out of space.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = pathlib.Path(tmp) / path.name
        torch.save(data, staged)
        staged.replace(path)


def set_eager(model, tag):
    """The live policy runs both Gemma stacks with eager attention (pi0_pytorch.sample_actions).

    The captured masks are float additive masks, so any other backend changes the numbers.
    """
    if tag == "V":
        return
    cfg = (model.paligemma_with_expert.paligemma.language_model if tag == "L"
           else model.paligemma_with_expert.gemma_expert.model).config
    cfg._attn_implementation = "eager"


def check_checkpoint(info):
    source = info.get("checkpoint")
    if not source or pathlib.Path(source).resolve() != runtime.CHECKPOINT.resolve():
        raise ValueError(f"capture checkpoint mismatch: {source} != {runtime.CHECKPOINT}")


@torch.no_grad()
def cmd_capture(args):
    """One policy load records every target block's FP input/output for each observation."""
    if (CAP / 'manifest.json').exists():
        raise FileExistsError(f"Capture already exists in {CAP}; use a fresh PI05_MODEL_ROOT for new inputs")
    CAP.mkdir(parents=True, exist_ok=True)
    policy = runtime.load_policy()
    model = policy._model
    vision = model.paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers
    llm = model.paligemma_with_expert.paligemma.model.language_model.layers
    expert = model.paligemma_with_expert.gemma_expert.model.layers

    # The released weights were calibrated on the masked third call to the shared tower.
    vision_records, valid_views = [], []
    original_embed = model.embed_prefix

    def embed_prefix(images, img_masks, *args, **kwargs):
        valid_views.extend(bool(mask.item()) for mask in img_masks)
        return original_embed(images, img_masks, *args, **kwargs)

    model.embed_prefix = embed_prefix
    handles = []
    language = []
    for records, layers in ((vision_records, vision), (language, llm)):
        def start(m, a, records=records):
            record = None
            if records is not vision_records or len(records) == 2:
                record = {"x0": a[0].detach().to("cpu", copy=True), "outs": []}
            records.append(record)
        handles.append(layers[0].register_forward_pre_hook(start))
        for layer in layers:
            def save(m, a, o, records=records):
                record = records[-1]
                if record is not None:
                    value = o[0] if isinstance(o, (tuple, list)) else o
                    record["outs"].append(value.detach().to("cpu", copy=True))
            handles.append(layer.register_forward_hook(save))
    e_calls = [[] for _ in range(SCOPES["E"][1])]
    for i in range(SCOPES["E"][1]):
        def e_hook(m, a, o, _i=i):
            out = o[0] if isinstance(o, (tuple, list)) else o
            e_calls[_i].append({"x": a[0].detach().to("cpu", copy=True),
                                "teacher": out.detach().to("cpu", copy=True)})
        handles.append(expert[i].register_forward_hook(e_hook))

    e_cond = [[] for _ in range(SCOPES["E"][1])]
    for i in range(SCOPES["E"][1]):
        def e_pre(m, a, kw, _i=i):
            c = kw.get("adarms_cond")
            e_cond[_i].append(None if c is None else c.detach().to("cpu", copy=True))
        handles.append(expert[i].register_forward_pre_hook(e_pre, with_kwargs=True))

    shared = {}

    def grab(tag):
        def fn(m, a, kw):
            shared[tag] = {
                "attention_mask": kw.get("attention_mask"),
                "position_ids": kw.get("position_ids"),
                "cos": kw["position_embeddings"][0], "sin": kw["position_embeddings"][1],
                "cache_position": kw.get("cache_position"),
            }
        return fn
    handles.append(llm[0].register_forward_pre_hook(grab("L"), with_kwargs=True))
    handles.append(expert[0].register_forward_pre_hook(grab("E"), with_kwargs=True))

    obs, metas = calib_observations(args.obs)
    started = time.monotonic()
    for j, o in enumerate(obs):
        torch.manual_seed(runtime.SEED + j)
        policy.infer(o)
        assert valid_views == [True, True, False] and len(vision_records) == 3, (j, valid_views)
        assert len(language) == 1
        record = {"observation": j, "meta": metas[j], "vision_format": RELEASE_VISION, **vision_records[2]}
        check_view(record, j, metas[j])
        d = odir(j)
        d.mkdir(parents=True, exist_ok=True)
        torch.save({k: {n: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v)
                        for n, v in kw.items()} for k, kw in shared.items()}, d / "shared.pt")
        torch.save(record, d / "V.pt")
        torch.save(language.pop(), d / "L.pt")
        vision_records.clear()
        valid_views.clear()
        torch.save([{"calls": e_calls[i], "cond": e_cond[i]} for i in range(SCOPES["E"][1])],
                   d / "E.pt")
        for i in range(SCOPES["E"][1]):
            e_calls[i], e_cond[i] = [], []
        shared.clear()
        log("captured-obs", obs=j, minutes=round((time.monotonic() - started) / 60, 2))
    for h in handles:
        h.remove()
    model.embed_prefix = original_embed

    (CAP / "manifest.json").write_text(json.dumps({
        "obs": len(obs), "meta": metas, "scopes": {k: v[1] for k, v in SCOPES.items()},
        "vision_format": RELEASE_VISION, "checkpoint": str(runtime.CHECKPOINT.resolve()),
        "orig_dtypes": {n: str(m.weight.dtype) for n, m in model.named_modules()
                        if isinstance(m, nn.Linear)},
        "capture_seconds": time.monotonic() - started}))
    log("capture-done", obs=len(obs), seconds=round(time.monotonic() - started, 1))
    del policy, model
    torch.cuda.empty_cache()


def load_obs_shared(j):
    return torch.load(odir(j) / "shared.pt", weights_only=True)


def check_view(record, index, meta):
    if (record.get("observation") != index or record.get("meta") != meta
            or record.get("vision_format") != RELEASE_VISION
            or len(record["outs"]) != SCOPES["V"][1]
            or any(t.shape[0] != 1 for t in (record["x0"], *record["outs"]))):
        raise ValueError(f"expected the released LIBERO vision capture at observation {index}")


def vision_info(nobs=None):
    info = json.loads((CAP / "manifest.json").read_text())
    if info.get("vision_format") != RELEASE_VISION:
        raise ValueError(f"expected vision capture {RELEASE_VISION!r} in {CAP}; recapture in a fresh PI05_MODEL_ROOT")
    check_checkpoint(info)
    if nobs is not None and not 1 <= nobs <= info["obs"]:
        raise ValueError(f"requested {nobs} vision observations, capture has {info['obs']}")
    return info


def vision_calls(block_idx, nobs):
    vision_info(nobs)
    with np.load(CALIB) as data:
        metadata = data["meta"]
    calls, teachers = [], []
    for j in range(nobs):
        record = torch.load(odir(j) / "V.pt", map_location="cpu", weights_only=True, mmap=True)
        check_view(record, j, json.loads(metadata[j]))
        x = record["x0"] if block_idx == 0 else record["outs"][block_idx - 1]
        calls.append({"x": x, "kw": {"attention_mask": None}})
        teachers.append(record["outs"][block_idx])
    return calls, teachers


def language_calls(block_idx, nobs):
    calls, teachers = [], []
    for j in range(nobs):
        d = torch.load(odir(j) / "L.pt", weights_only=True, mmap=True)
        x = d["x0"] if block_idx == 0 else d["outs"][block_idx - 1]
        sh = load_obs_shared(j)["L"]
        calls.append({"x": x, "gemma": True,
                      "kw": {"attention_mask": sh["attention_mask"], "position_ids": sh["position_ids"],
                             "position_embeddings": (sh["cos"], sh["sin"]),
                             "cache_position": sh["cache_position"], "adarms_cond": None}})
        teachers.append(d["outs"][block_idx])
    return calls, teachers


@torch.no_grad()
def rebuild_prefix_kv(model, block_idx, nobs):
    """Prefix KV for expert block `block_idx`, from the real unquantized LLM layer."""
    from transformers.cache_utils import DynamicCache
    (model.paligemma_with_expert.paligemma.language_model.config
     ._attn_implementation) = "eager"
    layer = model.paligemma_with_expert.paligemma.model.language_model.layers[block_idx]
    param = next(layer.parameters())
    device = param.device
    out = []
    for j in range(nobs):
        sh = load_obs_shared(j)["L"]
        d = torch.load(odir(j) / "L.pt", weights_only=True, mmap=True)
        x = d["x0"] if block_idx == 0 else d["outs"][block_idx - 1]
        cache = DynamicCache()
        layer(x.to(param), attention_mask=sh["attention_mask"].to(device),
              position_ids=sh["position_ids"].to(device), past_key_value=cache, use_cache=True,
              cache_position=sh["cache_position"].to(device),
              position_embeddings=(sh["cos"].to(device), sh["sin"].to(device)), adarms_cond=None)
        out.append((cache.key_cache[block_idx].detach().to("cpu", copy=True),
                    cache.value_cache[block_idx].detach().to("cpu", copy=True)))
        del cache, d
    torch.cuda.empty_cache()
    return out


def e_calls(block_idx, nobs, kvs):
    calls, teachers = [], []
    for j in range(nobs):
        sh = load_obs_shared(j)["E"]
        per = torch.load(odir(j) / "E.pt", weights_only=True)[block_idx]
        for c, cond in zip(per["calls"], per["cond"], strict=True):
            calls.append({"gemma": True, "x": c["x"], "cache_layer": block_idx, "cache": kvs[j],
                          "kw": {"attention_mask": sh["attention_mask"], "position_ids": sh["position_ids"],
                                 "position_embeddings": (sh["cos"], sh["sin"]),
                                 "cache_position": sh["cache_position"], "adarms_cond": cond}})
            teachers.append(c["teacher"])
    return calls, teachers


def block_calls(tag, block_idx, nobs, model):
    if tag == "V":
        return vision_calls(block_idx, nobs)
    if tag == "L":
        return language_calls(block_idx, nobs)
    return e_calls(block_idx, nobs, rebuild_prefix_kv(model, block_idx, nobs))


@torch.no_grad()
def cmd_check(args):
    """Measure replay error against the captured block outputs."""
    vision_info(args.obs)
    if replay_check_complete(args.blocks, args.obs):
        log("skip-existing-check", blocks=args.blocks, observations=args.obs)
        return
    policy = runtime.load_policy()
    model = policy._model
    out = {}
    for spec in args.blocks:
        tag, idx = spec.split(":")
        idx = int(idx)
        set_eager(model, tag)
        block = model.get_submodule(f"{SCOPES[tag][0]}{idx}")
        calls, teachers = block_calls(tag, idx, args.obs, model)
        work = copy.deepcopy(block).to(next(block.parameters()).dtype).cuda()
        calls = la.cast_calls(calls, dtype=next(block.parameters()).dtype)
        errs = [float((work(c["x"].cuda(), **replay_kw(c, "cuda"))[0].float()
                       - teachers[k].cuda().float()).norm() / teachers[k].cuda().float().norm())
                for k, c in enumerate(calls[: min(4, len(calls))])]
        out[spec] = {"calls": len(calls), "replay_rel_err": errs,
                     "input_shape": list(calls[0]["x"].shape)}
        log("check", block=spec, **out[spec])
        del work, calls, teachers
        torch.cuda.empty_cache()
    out["_capture_manifest_sha256"] = hashlib.sha256((CAP / "manifest.json").read_bytes()).hexdigest()
    (CAP / "replay_check.json").write_text(json.dumps(out, indent=1))
    del policy, model


def replay_check_complete(blocks, nobs):
    try:
        path = CAP / "replay_check.json"
        manifest = CAP / "manifest.json"
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            return False
        if "_capture_manifest_sha256" in result:
            if result["_capture_manifest_sha256"] != hashlib.sha256(manifest.read_bytes()).hexdigest():
                return False
        elif path.stat().st_mtime_ns < manifest.stat().st_mtime_ns:
            return False
        for block in blocks:
            tag = block.split(":", 1)[0]
            calls = nobs * runtime.DENOISE_STEPS if tag == "E" else nobs
            item = result[block]
            errors = item["replay_rel_err"]
            if (item["calls"] != calls or not isinstance(errors, list) or len(errors) != min(4, calls)
                    or any(type(error) not in (int, float) or not np.isfinite(error) or error < 0 for error in errors)
                    or not item["input_shape"]
                    or any(type(size) is not int or size <= 0 for size in item["input_shape"])):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def cmd_calibrate(args):
    info = vision_info(args.obs or None)
    nobs = args.obs or info["obs"]
    recipe = {
        "bits": args.bits, "modules": args.module, "vision_calibration": RELEASE_VISION,
        "views_per_observation": 1, "loss": "MSE",
        "observations": nobs, "calls": nobs, "epochs": {"stage1": args.epochs1, "stage2": args.epochs2},
    }
    directory = args.out or ART
    directory.mkdir(parents=True, exist_ok=True)
    policy = None
    expc = la.EXPCS[la.bits_key(args.bits)]
    done = []
    for i in args.blocks:
        out = directory / f"{args.module}_b{i:02d}_{la.bits_key(args.bits)}bit.pt"
        if out.exists() and not args.force:
            saved = torch.load(out, map_location="cpu", weights_only=True, mmap=True)["report"]
            if saved.get("block_index") != i or any(saved.get(k) != v for k, v in recipe.items()):
                raise ValueError(f"different vision calibration at {out}; use --force or a fresh --out")
            check_block(saved, nobs, nobs, out, epochs=(args.epochs1, args.epochs2))
            log("skip-existing", block=f"{args.module}{i}")
            done.append({"block": i, "skipped": True})
            continue
        calls, teachers = vision_calls(i, nobs)
        if policy is None:
            policy = runtime.load_policy(device="cpu")
        block = policy._model.get_submodule(f"{SCOPES[args.module][0]}{i}")
        work = copy.deepcopy(block).float().cuda()
        calls = la.cast_calls(calls)
        teachers = [t.float() for t in teachers]
        stats = input_stats(work, calls)
        fp_err = []
        with torch.no_grad():
            for k, c in enumerate(calls[: min(4, len(calls))]):
                o = work(c["x"].cuda(), **replay_kw(c, "cuda"))[0].float()
                t = teachers[k].cuda()
                fp_err.append(float((o - t).norm() / t.norm()))
        q = la.BlockQuantizer(work, calls, teachers, expc, log=log,
                              orig_dtypes={n: m.weight.dtype for n, m in block.named_modules()
                                           if isinstance(m, nn.Linear)})
        t0 = time.monotonic()
        q.install_tmp(stats)
        t_inst = time.monotonic()
        s1 = q.stage1(args.epochs1)
        t1 = time.monotonic()
        search = q.to_fwt()
        t2 = time.monotonic()
        s2 = q.stage2(args.epochs2)
        t3 = time.monotonic()
        err = q.block_error()
        calibration_device = str(next(work.parameters()).device)
        weights, packed, report = q.export("")
        t4 = time.monotonic()
        save_capture({"weights": weights, "packed": packed, "report": {
            **recipe, "expc": expc, "block_index": i,
            "scope": f"{args.module} block {i} ({SCOPES[args.module][0]}{i})",
            "calibration_device": calibration_device,
            "backend": runtime.DENSE,
            "fp32_replay_rel_err": {"mean": float(np.mean(fp_err)), "max": float(np.max(fp_err))},
            "proxy_wbits": la.PROXY_WBITS, "stage1": s1, "stage2": s2, "search": search,
            "block_error": err, "bytes": report, "layers": list(weights),
            "batch_size": 1, "samples": len(calls),
            "optimizer_steps_per_epoch": len(calls),
            "timing_s": {"install": t_inst - t0, "stage1": t1 - t_inst, "fwt_search": t2 - t1,
                         "stage2": t3 - t2, "export": t4 - t3, "total": t4 - t0},
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}}, out)
        log("block-done", module=args.module, block=i, total_s=round(t4 - t0, 1),
            search_s=round(t2 - t1, 1), block_error=err["rel_out_mean"], fp=float(np.mean(fp_err)))
        done.append({"block": i, "seconds": round(t4 - t0, 1)})
        del q, work, calls, teachers
        torch.cuda.empty_cache()
    log("shard-done", module=args.module, bits=args.bits, blocks=done)
    del policy
    torch.cuda.empty_cache()


@torch.no_grad()
def cmd_capture_root(args):
    """Capture the action, time and final normalization projections."""
    vision_info(args.obs)
    missing = [j for j in range(args.obs) if not root_complete(read_root(j), args.linears)]
    if not missing:
        log("capture-root-complete", obs=args.obs)
        return
    policy = runtime.load_policy()
    model = policy._model
    buf = {n: [] for n in args.linears}
    handles = []
    for n in args.linears:
        def grab(m, a, o, _n=n):
            buf[_n].append({"x": a[0].detach().to("cpu", copy=True),
                            "teacher": o.detach().to("cpu", copy=True)})
        handles.append(model.get_submodule(n).register_forward_hook(grab))
    obs, _ = calib_observations(args.obs)
    for j in missing:
        torch.manual_seed(runtime.SEED + j)
        policy.infer(obs[j])
        d = odir(j)
        d.mkdir(parents=True, exist_ok=True)
        previous = read_root(j)
        for name in args.linears:
            if not root_complete(previous, [name]):
                previous[name] = buf[name]
        if not root_complete(previous, args.linears):
            raise ValueError(f"root capture is incomplete at observation {j}")
        save_capture(previous, d / "R.pt")
        buf = {n: [] for n in args.linears}
        log("captured-root", obs=j)
    for h in handles:
        h.remove()
    log("capture-root-done", obs=len(obs))
    del policy, model
    torch.cuda.empty_cache()


def read_root(j):
    try:
        data = torch.load(odir(j) / "R.pt", map_location="cpu", weights_only=True, mmap=True)
    except (FileNotFoundError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError, IndexError):
        return {}
    return data if isinstance(data, dict) else {}


def root_complete(records, linears=runtime.EXPERT_EXTRA_LINEARS):
    for name in linears:
        calls = records.get(name)
        if not isinstance(calls, list) or len(calls) != runtime.DENOISE_STEPS:
            return False
        rows = root_rows(name)
        for call in calls:
            if not isinstance(call, dict):
                return False
            x, teacher = call.get("x"), call.get("teacher")
            if (not torch.is_tensor(x) or not torch.is_tensor(teacher) or x.ndim < 2
                    or x.shape[:-1] != teacher.shape[:-1] or not x.numel() or not teacher.numel()
                    or x.numel() != rows * x.shape[-1]):
                return False
    return True


class RootUnit(torch.nn.Module):
    """Single Linear as its own correction unit; forward returns a tuple like a block."""

    def __init__(self, ic, oc, bias):
        super().__init__()
        self.linear = torch.nn.Linear(ic, oc, bias=bias)

    def forward(self, x, **kw):
        return (self.linear(x),)


def root_calls(name, nobs, rows_per_call=runtime.ROOT_BATCH_ROWS):
    """Rows of a pointwise Linear are independent, so flatten and use real minibatches."""
    xs, ts = [], []
    for j in range(nobs):
        records = read_root(j)
        if not root_complete(records, [name]):
            raise ValueError(f"incomplete root capture for {name} at observation {j}; run capture-root")
        for c in records[name]:
            xs.append(c["x"].reshape(-1, c["x"].shape[-1]).float())
            ts.append(c["teacher"].reshape(-1, c["teacher"].shape[-1]).float())
    x, t = torch.cat(xs), torch.cat(ts)
    calls = [{"x": x[i : i + rows_per_call], "kw": {}}
             for i in range(0, x.shape[0], rows_per_call)]
    teachers = [t[i : i + rows_per_call] for i in range(0, t.shape[0], rows_per_call)]
    return calls, teachers


def cmd_run_root(args):
    """Calibrate the action, timestep and final normalization projections."""
    from safetensors import safe_open

    from interquant.bundle import check_root_projection

    ART.mkdir(parents=True, exist_ok=True)
    info = vision_info(args.obs or None)
    nobs = args.obs or info["obs"]
    expc = la.EXPCS[la.bits_key(args.bits)]
    for name in args.linears:
        out = ART / f"root_{name}_{la.bits_key(args.bits)}bit.pt"
        if out.exists() and not args.force:
            try:
                saved = torch.load(out, map_location="cpu", weights_only=True, mmap=True)
                report = saved["report"]
                check_block(report, nobs, root_batches(name, nobs), out, epochs=(args.epochs1, args.epochs2))
                if (report["bits"] != args.bits or report["expc"] != expc or report["modules"] != "R"
                        or report["block_index"] != name or report["backend"] != runtime.DENSE
                        or report["layers"] != [f"{name}.linear"]):
                    raise ValueError("projection identity does not match")
                check_root_projection(name, saved, args.bits)
            except Exception as exc:
                raise ValueError(f"invalid existing root projection at {out}: {exc}; use --force to replace") from exc
            log("skip-existing", block=name)
            continue
        calls, teachers = root_calls(name, nobs)
        with safe_open(runtime.CHECKPOINT / "model.safetensors", framework="pt", device="cpu") as checkpoint:
            weight = checkpoint.get_tensor(f"{name}.weight").float()
            bias = checkpoint.get_tensor(f"{name}.bias").float()
        unit = RootUnit(weight.shape[1], weight.shape[0], True)
        with torch.no_grad():
            unit.linear.weight.copy_(weight)
            unit.linear.bias.copy_(bias)
        work = copy.deepcopy(unit).float().cuda()
        calls = la.cast_calls(calls)
        teachers = [t.float() for t in teachers]
        stats = input_stats(work, calls)
        fp_err = []
        with torch.no_grad():
            for k, c in enumerate(calls[: min(4, len(calls))]):
                o = work(c["x"].cuda())[0].float()
                fp_err.append(float((o - teachers[k].cuda()).norm() / teachers[k].cuda().norm()))
        q = la.BlockQuantizer(work, calls, teachers, expc, log=log,
                              orig_dtypes={"linear": torch.float32})
        t0 = time.monotonic()
        q.install_tmp(stats)
        t_inst = time.monotonic()
        s1 = q.stage1(args.epochs1)
        t1 = time.monotonic()
        search = q.to_fwt()
        t2 = time.monotonic()
        s2 = q.stage2(args.epochs2)
        t3 = time.monotonic()
        err = q.block_error()
        weights, packed, report = q.export("")
        t4 = time.monotonic()
        full = {f"{name}.{k.split('.')[-1]}": v for k, v in weights.items()}
        packed_full = {f"{name}.{k.split('.')[-1]}": v for k, v in packed.items()}
        bytes_full = {f"{name}.{k.split('.')[-1]}": v for k, v in report.items()}
        save_capture({"weights": full, "packed": packed_full, "report": {
            "bits": args.bits, "expc": expc, "modules": "R", "block_index": name,
            "scope": f"root linear {name} (single-Linear correction unit)",
            "observations": nobs, "calls": len(calls),
            "backend": runtime.DENSE,
            "fp32_replay_rel_err": {"mean": float(np.mean(fp_err)), "max": float(np.max(fp_err))},
            "proxy_wbits": la.PROXY_WBITS, "stage1": s1, "stage2": s2, "search": search,
            "block_error": err, "bytes": bytes_full, "layers": list(full),
            "timing_s": {"install": t_inst - t0, "stage1": t1 - t_inst, "fwt_search": t2 - t1,
                         "stage2": t3 - t2, "export": t4 - t3, "total": t4 - t0},
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}}, out)
        log("block-done", module="R", block=name, bits=args.bits, total_s=round(t4 - t0, 1),
            block_error=err["rel_out_mean"], fp=float(np.mean(fp_err)))
        del q, work, calls, teachers
        torch.cuda.empty_cache()
    log("root-done", bits=args.bits)
    torch.cuda.empty_cache()
