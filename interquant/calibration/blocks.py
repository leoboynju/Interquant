"""Calibration observations, teacher replay, activation statistics and dense decoding."""

import json
import time

import numpy as np
import torch
from torch import nn
from trans_utils import HalfSVDDecomposeTransMatrix

from interquant import runtime
from interquant.calibration import liftquant as la

CALIB = runtime.CALIB


def log(msg, **kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), "msg": msg, **kw}), flush=True)


def calib_observations(limit):
    # npz members decompress on every [] access; materialise each array exactly once.
    with np.load(CALIB) as data:
        images = np.ascontiguousarray(data["image"][:limit])
        wrists = np.ascontiguousarray(data["wrist_image"][:limit])
        states = np.ascontiguousarray(data["state"][:limit], dtype=np.float32)
        metas = [json.loads(m) for m in data["meta"][:limit]]
    return [{"observation/image": images[i], "observation/wrist_image": wrists[i],
             "observation/state": states[i].astype(np.float64), "prompt": metas[i]["task"]}
            for i in range(limit)], metas


def replay_kw(call, dev):
    kw = {}
    for key, val in call["kw"].items():
        if isinstance(val, tuple):
            val = tuple(t.to(dev) for t in val)
        elif torch.is_tensor(val):
            val = val.to(dev)
        kw[key] = val
    if call.get("gemma"):
        kw["use_cache"] = False
    if "cache" in call:
        kw["past_key_value"] = la.SlotCache(call["cache_layer"], call["cache"][0].to(dev), call["cache"][1].to(dev))
    return kw


@torch.no_grad()
def input_stats(block, calls, device="cuda"):
    """Accumulate channel and global standard deviations with PyTorch's correction=1."""
    acc = {}

    def hook(name):
        def fn(module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).double()
            a = acc.setdefault(name, [torch.zeros(x.shape[1], dtype=torch.float64, device=device),
                                      torch.zeros(x.shape[1], dtype=torch.float64, device=device),
                                      torch.zeros((), dtype=torch.float64, device=device),
                                      torch.zeros((), dtype=torch.float64, device=device), 0])
            a[0] += x.sum(0)
            a[1] += (x * x).sum(0)
            a[2] += x.sum()
            a[3] += (x * x).sum()
            a[4] += x.shape[0]
        return fn

    handles = [m.register_forward_pre_hook(hook(n)) for n, m in block.named_modules() if isinstance(m, nn.Linear)]
    for call in calls:
        block(call["x"].to(device), **replay_kw(call, device))
    for h in handles:
        h.remove()
    out = {}
    for name, (s1, sq, st, sqt, n) in acc.items():
        n_el = n * s1.shape[0]
        per_channel = ((sq - s1.pow(2) / n) / (n - 1)).clamp_min(0).sqrt().float().cpu()
        global_std = float(((sqt - st.pow(2) / n_el) / (n_el - 1)).clamp_min(0).sqrt())
        out[name] = (per_channel, global_std)
    return out


@torch.no_grad()
def rebuild_fwt(entry):
    """Restore FWTLinear from the bundle without the original checkpoint."""
    m = la.FWTLinearChunked()
    m.oc, m.ic = entry["shape"]
    m.expic = entry["expic"]
    m.transdim1 = entry["transdim1"]
    m.transdim2 = entry["transdim2"]
    m.root2 = entry["root2"]
    m.root = 1
    m.maxq = 1
    m.training_trans = True
    m.groupsize = -1
    m.bias = entry.get("bias")
    m.register_parameter("scale", torch.nn.Parameter(entry["scale"].float()))
    m.register_parameter("a1", torch.nn.Parameter(entry["a1"].float()))
    m.register_parameter("a2", torch.nn.Parameter(entry["a2"].float()))
    m.register_buffer("packed_weight", entry["packed"])
    m.packed_flag = True
    trans = HalfSVDDecomposeTransMatrix(m.transdim1, m.transdim2)
    trans._eval_mode = True
    for name in ("linear_u_left", "linear_v_left", "linear_u_right", "linear_v_right"):
        delattr(trans, name)
    del trans.linear_diag_left, trans.linear_diag_right
    trans.register_parameter("linear_left", torch.nn.Parameter(entry["trans_left"].float()))
    trans.register_parameter("linear_right", torch.nn.Parameter(entry["trans_right"].float()))
    m.Trans = trans
    return m


@torch.no_grad()
def decode_packed(entry):
    """Undo the learned scales and transform, then trim padded columns."""
    m = rebuild_fwt(entry)
    return m.get_weight()[:, : m.ic]
