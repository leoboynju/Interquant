"""InterQuant language calibration, prefix capture and dual-prefix expert calibration."""

import copy
import json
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
from interquant.calibration.recipe import LOSSES, PROTOCOL, check_block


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
    torch.save({"weights": weights, "packed": packed, "report": report}, path)
    log("kv-block-done", module=q.module, block=q.layer, bits=report["bits"], protocol=report["protocol"],
        total_s=total, measurements=exported)


def run(args):
    module = args.module
    info = json.loads((fc.CAP / "manifest.json").read_text())
    fc.check_checkpoint(info)
    if args.obs != info["obs"]:
        raise ValueError("Observation count differs from FP capture")
    args.out.mkdir(parents=True, exist_ok=True)
    policy = runtime.load_policy(device="cpu" if module == "L" else "cuda")
    model = policy._model
    fc.set_eager(model, module)
    blocks = list(range(18))
    if args.shard:
        rank, total = map(int, args.shard.split("/"))
        blocks = blocks[rank::total]
    if args.blocks:
        blocks = [i for i in blocks if i in args.blocks]
    for layer in blocks:
        path = args.out / f"{module}_b{layer:02d}_{args.bits:g}bit.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["report"]
            if (saved["modules"], saved["bits"], saved["block_index"]) != (module, args.bits, layer):
                raise ValueError(f"different calibration block at {path}")
            check_block(saved, args.obs, args.obs if module == "L" else args.obs * runtime.DENOISE_STEPS, path)
            log("skip-existing-kv", module=module, block=layer, bits=args.bits)
            continue
        block = model.get_submodule(f"{fc.SCOPES[module][0]}{layer}")
        prepared = time.monotonic()
        calls, teachers = fc.block_calls(module, layer, args.obs, model)
        if module == "L":
            for call, kv in zip(calls, teacher_kv(block.cuda(), calls, layer)):
                call["teacher_kv"] = kv
            block.cpu()
            torch.cuda.empty_cache()
        else:
            captured = torch.load(args.out / f"prefix_{args.bits:g}bit" / f"L_b{layer:02d}.pt",
                                  map_location="cpu", weights_only=True)
            assert captured["protocol"] == PROTOCOL and captured["bits"] == args.bits
            assert len(captured["kv"]) == captured["observations"] == args.obs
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
        finish_stage2(quantizer, path, report)
        del quantizer, work, calls, teachers, stats
        torch.cuda.empty_cache()


def capture_prefix(args):
    policy = runtime.load_policy()
    model = policy._model
    for layer in range(18):
        path = args.out / f"L_b{layer:02d}_{args.bits:g}bit.pt"
        artifact = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        report = artifact["report"]
        if (report["modules"], report["bits"], report["block_index"]) != ("L", args.bits, layer):
            raise ValueError(f"unexpected language block: {path}")
        check_block(report, args.obs, args.obs, path)
        with torch.no_grad():
            for name, entry in artifact["packed"].items():
                model.get_submodule(f"{runtime.L_PREFIX}{layer}.{name}").weight.copy_(decode_packed(entry))
    caches = [[] for _ in range(18)]
    original = model.denoise_step
    counter = 0

    def denoise(state, mask, cache, x_t, timestep):
        nonlocal counter
        if counter == 0:
            for i in range(18):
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
    for i, kv in enumerate(caches):
        torch.save({"protocol": PROTOCOL, "observations": args.obs, "bits": args.bits, "kv": kv},
                   dest / f"L_b{i:02d}.pt")
    log("kv-prefix-capture-done", observations=args.obs, bits=args.bits)
