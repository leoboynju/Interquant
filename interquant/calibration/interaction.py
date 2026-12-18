"""InterQuant language calibration, prefix capture and dual-prefix expert calibration."""

import copy
import hashlib
import json
import pickle
import time

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from interquant import runtime
from interquant.calibration import capture as fc
from interquant.calibration import liftquant as la
from interquant.calibration.blocks import (
    calib_observations,
    decode_packed,
    input_stats,
    log,
    replay_kw,
)
from interquant.calibration.recipe import (
    LOSSES,
    PROTOCOL,
    check_block,
    check_expert_source,
    language_digests,
)


def relative_mse(value, target, mask=None):
    target = target.to(value.device).float()
    error = value.float() - target
    if mask is not None:
        mask = mask.to(value.device)
        return (error.square() * mask).sum() / (target.square() * mask).sum()
    return error.square().mean() / target.square().mean()


def prefix_mask(call):
    return call["kw"]["attention_mask"][0, 0].amax(dim=0).eq(0)


def language_loss(output, teacher, kv, call):
    mask = prefix_mask(call)
    interface = sum(relative_mse(value, target, mask[None, None, :, None])
                    for value, target in zip(kv, call["teacher_kv"], strict=True))
    return relative_mse(output, teacher, mask[None, :, None]) + interface


class KVQuantizer(la.BlockQuantizer):
    def __init__(self, *args, module, layer, **kwargs):
        super().__init__(*args, **kwargs)
        self.module, self.layer = module, layer

    def replay(self, call):
        if self.module == "E":
            return super().replay(call)
        kw = replay_kw(call, self.device)
        cache = DynamicCache()
        kw.update(past_key_value=cache, use_cache=True)
        result = self.block(call["x"].to(self.device), **kw)
        self.current_kv = (cache.key_cache[self.layer], cache.value_cache[self.layer])
        return result

    def loss(self, index, output):
        call, teacher = self.calls[index], self.teachers[index]
        if self.module == "L":
            return language_loss(output, teacher, self.current_kv, call)
        loss = relative_mse(output, teacher)
        quant_output = super().replay({**call, "cache": call["quant_cache"]})[0]
        return (loss + relative_mse(quant_output, teacher)) / 2

    @torch.no_grad()
    def measurements(self):
        records = []
        for index in np.linspace(0, len(self.calls) - 1, min(8, len(self.calls)), dtype=int):
            call, teacher = self.calls[index], self.teachers[index]
            output = self.replay(call)[0]
            row = {"call": int(index), "output_relative": float(relative_mse(output, teacher).sqrt())}
            if self.module == "L":
                mask = prefix_mask(call)[None, None, :, None]
                for name, value, target in zip(("key", "value"), self.current_kv, call["teacher_kv"]):
                    row[name + "_relative"] = float(relative_mse(value, target, mask).sqrt())
            else:
                output = super().replay({**call, "cache": call["quant_cache"]})[0]
                row["quant_prefix_output_relative"] = float(relative_mse(output, teacher).sqrt())
            records.append(row)
        return records


@torch.no_grad()
def teacher_kv(block, calls, layer):
    dtype = next(block.parameters()).dtype
    targets = []
    for call in la.cast_calls(calls, dtype=dtype):
        cache = DynamicCache()
        kw = replay_kw(call, "cuda")
        kw.update(past_key_value=cache, use_cache=True)
        block(call["x"].cuda(), **kw)
        targets.append((cache.key_cache[layer].detach().cpu(), cache.value_cache[layer].detach().cpu()))
    return targets


def finish_stage2(q, path, report):
    start = time.monotonic()
    stage2 = q.stage2(2)
    stage2_s = time.monotonic() - start
    trained = q.measurements()
    with torch.no_grad():
        expected = [q.replay(call)[0].cpu() for call in q.calls[:4]]
    weights, packed, sizes = q.export("")
    exported = q.measurements()
    with torch.no_grad():
        export_relative = [float(relative_mse(q.replay(call)[0], reference).sqrt())
                           for call, reference in zip(q.calls[:4], expected)]
    assert max(export_relative) < 0.005, export_relative
    assert report["stage1"]["updates"] == stage2["updates"] == 2 * len(q.calls)
    timing = report["timing_s"]
    total = timing["stage1"] + timing["search"] + (time.monotonic() - start)
    report.update(stage2=stage2,
                  trained=trained, exported=exported, forward_export_relative=export_relative, bytes=sizes,
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                  timing_s={**timing, "stage2": stage2_s, "total": total})
    fc.save_capture({"weights": weights, "packed": packed, "report": report}, path)
    log("kv-block-done", module=q.module, block=q.layer, bits=report["bits"], protocol=report["protocol"],
        total_s=total, measurements=exported)


def load_block(path, module, layer, bits, observations):
    artifact = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    report = artifact["report"]
    if (report["modules"], report["bits"], report["block_index"]) != (module, bits, layer):
        raise ValueError(f"different calibration block at {path}")
    calls = observations if module == "L" else observations * runtime.DENOISE_STEPS
    check_block(report, observations, calls, path)
    return artifact


def run(args):
    module = args.module
    info = json.loads((fc.CAP / "manifest.json").read_text())
    fc.check_checkpoint(info)
    if args.obs != info["obs"]:
        raise ValueError("Observation count differs from FP capture")
    args.out.mkdir(parents=True, exist_ok=True)
    pending = []
    if module == "E":
        sources = language_digests(language_layers(args.out, args.bits, args.obs))
    for layer in args.blocks:
        path = args.out / f"{module}_b{layer:02d}_{args.bits:g}bit.pt"
        if path.exists():
            report = load_block(path, module, layer, args.bits, args.obs)["report"]
            if module == "E":
                check_expert_source(report, sources[layer], path)
            log("skip-existing-kv", module=module, block=layer, bits=args.bits)
            continue
        captured = None
        if module == "E":
            captured = load_prefix(args.out, layer, args.bits, args.obs, sources[layer])
            if captured is None:
                raise ValueError(f"missing or stale prefix for expert block {layer}; run calibrate prefix first")
        pending.append((layer, path, captured))
    if not pending:
        return
    policy = runtime.load_policy(device="cpu" if module == "L" else "cuda")
    model = policy._model
    fc.set_eager(model, module)
    for layer, path, captured in pending:
        block = model.get_submodule(f"{fc.SCOPES[module][0]}{layer}")
        prepared = time.monotonic()
        calls, teachers = fc.block_calls(module, layer, args.obs, model)
        if module == "L":
            for call, kv in zip(calls, teacher_kv(block.cuda(), calls, layer)):
                call["teacher_kv"] = kv
            block.cpu()
            torch.cuda.empty_cache()
        else:
            for i, call in enumerate(calls):
                call["quant_cache"] = captured["kv"][i // runtime.DENOISE_STEPS]
        work = copy.deepcopy(block).float().cuda()
        calls = la.cast_calls(calls)
        stats = input_stats(work, calls)
        quantizer = KVQuantizer(work, calls, teachers, la.EXPCS[la.bits_key(args.bits)],
                               module=module, layer=layer, log=log,
                               orig_dtypes={name: m.weight.dtype for name, m in block.named_modules()
                                            if isinstance(m, torch.nn.Linear)})
        before = quantizer.measurements()
        start = time.monotonic()
        quantizer.install_tmp(stats)
        stage1 = quantizer.stage1(2)
        t1 = time.monotonic()
        search = quantizer.to_fwt()
        t2 = time.monotonic()
        report = {"modules": module, "block_index": layer, "bits": args.bits,
                  "expc": quantizer.expc, "protocol": PROTOCOL,
                  "observations": args.obs, "calls": len(calls), "batch_size": 1,
                  "optimizer_steps_per_epoch": len(calls), "stage1": stage1,
                  "loss": LOSSES[module],
                  "exclude_padding": True if module == "L" else None,
                  "before": before, "search": search,
                  "timing_s": {"prepare": start-prepared, "stage1": t1-start, "search": t2-t1}}
        if module == "E":
            report["language_sha256"] = captured["language_sha256"]
        finish_stage2(quantizer, path, report)
        del quantizer, work, calls, teachers, stats
        torch.cuda.empty_cache()


def language_layers(directory, bits, observations):
    return [load_block(directory / f"L_b{i:02d}_{bits:g}bit.pt", "L", i, bits, observations)["packed"]
            for i in range(runtime.SCOPES["L"][1])]


def missing_prefixes(directory, bits, observations, sources=None):
    if sources is None:
        sources = language_digests(language_layers(directory, bits, observations))
    return [i for i, source in enumerate(sources)
            if load_prefix(directory, i, bits, observations, source) is None]


def capture_prefix(args):
    fc.vision_info(args.obs)
    layers = language_layers(args.out, args.bits, args.obs)
    sources = language_digests(layers)
    needed = missing_prefixes(args.out, args.bits, args.obs, sources)
    if not needed:
        log("skip-existing-prefix", bits=args.bits, observations=args.obs)
        return
    policy = runtime.load_policy()
    model = policy._model
    with torch.no_grad():
        for layer, packed in enumerate(layers):
            for name, entry in packed.items():
                model.get_submodule(f"{runtime.L_PREFIX}{layer}.{name}").weight.copy_(decode_packed(entry))
    del layers
    caches = {layer: [] for layer in needed}
    original = model.denoise_step
    counter = 0

    def denoise(state, mask, cache, x_t, timestep):
        nonlocal counter
        if counter == 0:
            for i in needed:
                caches[i].append((cache.key_cache[i].detach().cpu().clone(),
                                  cache.value_cache[i].detach().cpu().clone()))
        counter += 1
        return original(state, mask, cache, x_t, timestep)

    model.denoise_step = denoise
    observations, _ = calib_observations(args.obs)
    for index, obs in enumerate(observations):
        counter = 0
        torch.manual_seed(runtime.SEED + index)
        with torch.inference_mode():
            output = policy.infer(obs)
        assert counter == runtime.DENOISE_STEPS and np.isfinite(output["actions"]).all()
        if index % 40 == 0:
            log("kv-prefix-capture", observation=index, bits=args.bits)
    model.denoise_step = original
    dest = args.out / f"prefix_{args.bits:g}bit"
    dest.mkdir(parents=True, exist_ok=True)
    for i, kv in caches.items():
        fc.save_capture({"protocol": PROTOCOL, "observations": args.obs, "bits": args.bits,
                         "block_index": i, "language_sha256": sources[i],
                         "kv_sha256": kv_digest(kv), "kv": kv}, dest / f"L_b{i:02d}.pt")
    log("kv-prefix-capture-done", observations=args.obs, bits=args.bits)


def kv_digest(kv):
    digest = hashlib.sha256()
    for pair in kv:
        for tensor in pair:
            digest.update(tensor.contiguous().view(torch.uint8).numpy())
    return digest.hexdigest()


def load_prefix(directory, layer, bits, observations, source):
    prefix_path = directory / f"prefix_{bits:g}bit" / f"L_b{layer:02d}.pt"
    try:
        artifact = torch.load(prefix_path, map_location="cpu", weights_only=True, mmap=True)
        # π₀.₅ LIBERO caches one KV head for 3 × 256 image tokens and 200 text positions.
        if (isinstance(artifact, dict) and artifact.get("language_sha256") == source
                and artifact["block_index"] == layer and artifact["protocol"] == PROTOCOL
                and artifact["bits"] == bits and len(artifact["kv"]) == artifact["observations"] == observations
                and all(isinstance(pair, (tuple, list)) and len(pair) == 2
                        and all(torch.is_tensor(t) and t.shape == (1, 1, 968, 256) and t.dtype == torch.bfloat16
                                for t in pair) for pair in artifact["kv"])
                and artifact["kv_sha256"] == kv_digest(artifact["kv"])):
            return artifact
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, EOFError, IndexError, pickle.UnpicklingError):
        pass
    return None
