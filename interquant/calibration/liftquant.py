"""InterQuant adapter for Heliulu/LiftQuant (72b3875).

We calibrate π₀.₅ blocks with separate per-projection scale parameters and
search the full sign codebook in chunks to bound GPU memory.
"""

import math
import os

import torch
import torch.nn.functional as F
from quantize.tmplinear import FWTLinear, TmpLinear
from torch import nn

from interquant import runtime

LIFTQ = runtime.ROOT / "third_party/LiftQuant"
EXPCS = {"2": "16to8", "2.5": "20to8", "3": "24to8", "4": "16to4"}
LIFTED_DIM = {"16to8": 16, "20to8": 20, "24to8": 24, "16to4": 16}
PROXY_WBITS = 2


def bits_key(bits):
    """Canonical nominal-bit label used by EXPCS and artifact names."""
    k = f"{float(bits):g}"
    assert k in EXPCS, k
    return k


def lattice(expc, device="cuda"):
    M = torch.load(LIFTQ / "lattice" / f"{expc}.pt", map_location="cpu", weights_only=True)
    assert tuple(M.shape) == (int(expc.split("to")[1]), LIFTED_DIM[expc]), M.shape
    return M.float().to(device)


def codes_chunk(lo, hi, D, device="cuda"):
    """Upstream code table rows [lo, hi): row i -> 2*bit_j(i) - 1."""
    i = torch.arange(lo, hi, device=device, dtype=torch.int64)[:, None]
    bits = (i >> torch.arange(D, device=device, dtype=torch.int64)[None, :]) & 1
    return bits.to(torch.float32) * 2 - 1


@torch.no_grad()
def exact_nearest(A, T, memory_bytes=1536 << 20, code_chunk=None, vec_batch=None, half=False):
    """Exact nearest codebook row for every row of A, in bounded memory.

    Same argmin as upstream find_nearest_in_batches over the full 2**D point set.

    `half=True` pairs opposite points in the 24to8 CUDA search. Both signed distances
    compete by (rounded distance, global index), including ties across chunks.
    """
    D = T.shape[1]
    if (half and A.is_cuda and A.dtype == T.dtype == torch.float32 and T.shape == (8, 24)
            and code_chunk is None and vec_batch is None and memory_bytes == 1536 << 20):
        return _nearest_half(A, T)
    total = 1 << D
    code_chunk = code_chunk or min(total, 1 << 18)
    vec_batch = vec_batch or max(1, memory_bytes // (4 * code_chunk))
    N = A.shape[0]
    best = torch.full((N,), float("inf"), device=A.device, dtype=torch.float32)
    best_i = torch.zeros(N, dtype=torch.int64, device=A.device)
    for lo in range(0, total, code_chunk):
        hi = min(total, lo + code_chunk)
        pts = codes_chunk(lo, hi, D, A.device) @ T.t()
        p2 = pts.pow(2).sum(1)
        for s in range(0, N, vec_batch):
            z = A[s : s + vec_batch]
            d = z.pow(2).sum(1, keepdim=True) + p2[None] - 2 * z @ pts.t()
            m, idx = d.min(1)
            cur = best[s : s + z.shape[0]]
            upd = m < cur
            best[s : s + z.shape[0]] = torch.where(upd, m, cur)
            best_i[s : s + z.shape[0]] = torch.where(upd, lo + idx, best_i[s : s + z.shape[0]])
    return codes_chunk_from_index(best_i, D), best


@torch.no_grad()
def _nearest_half(A, T):
    from .search import pair_min_24

    code_chunk, vec_batch = 1 << 17, 1536
    N = A.shape[0]
    best = torch.full((N,), float("inf"), device=A.device, dtype=torch.float32)
    best_i = torch.full((N,), 1 << 24, dtype=torch.int64, device=A.device)
    z2 = A.pow(2).sum(1)
    for lo in range(0, 1 << 23, code_chunk):
        pts = codes_chunk(lo, lo + code_chunk, 24, A.device) @ T.t()
        p2 = pts.pow(2).sum(1)
        for s in range(0, N, vec_batch):
            rows = slice(s, s + vec_batch)
            m, idx = pair_min_24(A[rows] @ pts.t(), p2, z2[rows], lo)
            upd = (m < best[rows]) | ((m == best[rows]) & (idx < best_i[rows]))
            best[rows] = torch.where(upd, m, best[rows])
            best_i[rows] = torch.where(upd, idx, best_i[rows])
    return codes_chunk_from_index(best_i, 24), best


def codes_chunk_from_index(idx, D):
    bits = (idx[:, None] >> torch.arange(D, device=idx.device, dtype=torch.int64)[None, :]) & 1
    return bits.to(torch.float32) * 2 - 1


class FWTLinearChunked(FWTLinear):
    """FWTLinear whose bit_channel_convert searches the codebook in chunks."""

    @torch.no_grad()
    def bit_channel_convert(self):
        basis = lattice(self.expc, self.weight.device)
        dimension, lifted = basis.shape
        rms = self.weight.square().mean(1, keepdim=True).sqrt().clamp(1e-7, 1e7)
        vectors = (self.weight / rms).reshape(-1, dimension)
        paired = self.expc == "24to8" and vectors.is_cuda and os.getenv("PI05_FUSED_24TO8") == "1"
        signs, _ = exact_nearest(vectors, basis, half=paired)
        self.search_stats = {"backend": "paired-24to8" if paired else "full", "vectors": len(vectors)}

        # Fold the lattice projection into each group of the right transform.
        projection = torch.block_diag(*([basis.T] * (self.transdim2 // dimension)))
        # LiftQuant constructs its transform on CPU even when the source linear is on CUDA.
        self.Trans.linear_right = nn.Parameter(projection @ self.Trans.linear_right.to(projection))
        self.a2 = nn.Parameter(self.a2.repeat_interleave(lifted, dim=-1))
        self.weight = nn.Parameter(signs.reshape(self.oc, -1) * rms)
        self.scale = nn.Parameter(2 * rms)
        self.maxq = 1
        self.root = 1


A1_SOURCE = {"k_proj": "q_proj", "v_proj": "q_proj", "gate_proj": "up_proj"}


def _split(path):
    parts = path.split(".")
    return parts[:-1], parts[-1]


class BlockQuantizer:
    """Two-stage optimization of a block's quantized projections."""

    def __init__(self, block, calls, teachers, expc, device="cuda", log=print, orig_dtypes=None):
        self.expc = expc
        self.device = device
        self.log = log
        self.block = block.float().to(device)
        self.calls = calls
        self.teachers = teachers
        self.tmps = []
        self.fwts = []
        self.orig_dtypes = orig_dtypes or {n: m.weight.dtype for n, m in block.named_modules()
                                           if isinstance(m, nn.Linear)}

    @torch.no_grad()
    def install_tmp(self, input_stats):
        """input_stats: {relative linears path: (per_channel_std, global_std)}"""
        self.block.train()
        for m in self.block.modules():
            if isinstance(m, nn.Linear):
                m.weight.requires_grad_(False)
        paths = [n for n, m in self.block.named_modules() if isinstance(m, nn.Linear)]
        self.a1_paths = {}
        for path in paths:
            parent, leaf = _split(path)
            src_leaf = A1_SOURCE.get(leaf, leaf)
            src = ".".join(parent + [src_leaf])
            self.a1_paths[path] = src
            mod = self.block.get_submodule(path)
            setattr(self.block.get_submodule(".".join(parent) or ""),
                    leaf, TmpLinear(mod, PROXY_WBITS, expc=self.expc,
                                    training_trans=True, groupsize=-1, fast_nearest=False))
        for path, src in self.a1_paths.items():
            tmp = self.block.get_submodule(path)
            per_channel, global_std = input_stats[src]
            a1 = torch.clamp(per_channel.to(self.device) / float(global_std), 1.0, 16.0)
            tmp.a1.data = F.pad(a1, (0, tmp.expic - tmp.ic), value=1.0).reshape(tmp.transdim1, -1)
            tmp.input_trans = True
            tmp.find_params()
            tmp.quantizer.register_parameter(
                "alpha", nn.Parameter(torch.zeros(tmp.quantizer.scale.shape, device=self.device,
                                                  dtype=tmp.quantizer.scale.dtype)))
            tmp.showflag = False
        self.tmps = [m for m in self.block.modules() if isinstance(m, TmpLinear)]
        self.log(f"installed {len(self.tmps)} TmpLinear for {self.expc}")

    def replay(self, call):
        kw = {}
        for key, val in call["kw"].items():
            if isinstance(val, tuple):
                val = tuple(t.to(self.device) if torch.is_tensor(t) else t for t in val)
            elif torch.is_tensor(val):
                val = val.to(self.device)
            kw[key] = val
        if call.get("gemma"):
            kw["use_cache"] = False
        if "cache" in call:
            kw["past_key_value"] = SlotCache(call["cache_layer"],
                                             *(t.to(self.device) for t in call["cache"]))
        return self.block(call["x"].to(self.device), **kw)

    def loss(self, index, output):
        return F.mse_loss(output.float(), self.teachers[index].to(self.device).float())

    def _train(self, groups, epochs):
        opt = torch.optim.AdamW(groups, weight_decay=0.0)
        steps = epochs * len(self.calls)
        # CosineAnnealingLR recurrence with a separate minimum for each parameter group.
        floors = [g["lr"] / 20 for g in groups]
        previous = 2.0
        before = [[p.detach().clone() for p in g["params"]] for g in groups]
        grads, curve = None, []
        for epoch in range(epochs):
            for k, call in enumerate(self.calls):
                for m in self.tmps:
                    m.quant_tmpweight()
                out = self.replay(call)[0]
                loss = self.loss(k, out)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite block loss epoch {epoch} call {k}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if grads is None:
                    grads = [float(torch.sqrt(sum((p.grad.detach().pow(2).sum() for p in g["params"]
                                                   if p.grad is not None), torch.zeros((), device=self.device))))
                             for g in groups]
                opt.step()
                curve.append(float(loss.detach()))
                current = 1 + math.cos(math.pi * len(curve) / steps)
                for group, floor in zip(groups, floors, strict=True):
                    group["lr"] = current / previous * (group["lr"] - floor) + floor
                previous = current
        moved = [max((float((p.detach() - b).abs().max()) for p, b in zip(g["params"], bb)), default=0.0)
                 for g, bb in zip(groups, before)]
        active = [path for path in self.a1_paths
                  if any(p in opt.state for p in self.block.get_submodule(path).parameters())]
        return {"loss_start": curve[0], "loss_end": curve[-1], "min": min(curve),
                "updates": len(curve), "epochs": epochs, "grad_norm_first": grads,
                "param_absmax_delta": moved, "linears_with_gradient": active}

    def _groups(self, specs):
        groups = []
        for key, lr in specs:
            params = [p for n, p in self.block.named_parameters() if key(n) and p.requires_grad]
            if params:
                groups.append({"params": params, "lr": lr})
        return groups

    def stage1(self, epochs, lr_alpha=1e-2, lr_trans=5e-3, lr_a2=5e-3, lr_a1=1e-2):
        if epochs == 0:
            return {"epochs": 0, "updates": 0}
        groups = self._groups([
            (lambda n: "quantizer.alpha" in n, lr_alpha),
            (lambda n: "Trans.linear" in n, lr_trans),
            (lambda n: n.endswith(".a2"), lr_a2),
            (lambda n: n.endswith(".a1"), lr_a1),
        ])
        s = self._train(groups, epochs)
        s["lr"] = {"alpha": lr_alpha, "Trans": lr_trans, "a2": lr_a2, "a1": lr_a1, "weight": 0.0}
        return s

    @torch.no_grad()
    def to_fwt(self):
        search = {}
        for path in list(self.a1_paths):
            tmp = self.block.get_submodule(path)
            parent, leaf = _split(path)
            fwt = FWTLinearChunked()
            fwt.convert_form_tmplinear(tmp, bits=PROXY_WBITS, expc=self.expc,
                                       training_trans=True, groupsize=-1, fast_nearest=False)
            fwt.bit_channel_convert()
            setattr(self.block.get_submodule(".".join(parent) or ""), leaf, fwt)
            search[path] = fwt.search_stats
        self.tmps = []
        self.fwts = [m for m in self.block.modules() if isinstance(m, FWTLinearChunked)]
        return search

    def stage2(self, epochs, lw=2e-5, lt=2e-4, la=2e-3):
        if epochs == 0:
            return {"epochs": 0, "updates": 0}
        groups = self._groups([
            (lambda n: n.endswith(".scale"), lw / 5),
            (lambda n: "Trans.linear" in n, lt),
            (lambda n: n.endswith((".a1", ".a2")), la),
        ])
        per_layer = {}
        for m in self.fwts:
            g = {"params": [m.weight], "lr": min(lw, float(m.weight.detach().std()) / 50)}
            per_layer[id(m)] = g["lr"]
            groups.append(g)
        s = self._train(groups, epochs)
        s["lr"] = {"weight": f"min({lw}, std/50) [{min(per_layer.values()):.2e}..{max(per_layer.values()):.2e}]",
                   "scale": lw / 5, "Trans": lt, "a1/a2": la}
        return s

    @torch.no_grad()
    def export(self, prefix):
        """Export packed tensors and their dense reference weights."""
        weights, packed, report = {}, {}, {}
        for n, m in self.block.named_modules():
            if isinstance(m, FWTLinearChunked):
                path = prefix + "." + n if prefix else n
                m.pack_to_int8()
                # Decode in FP32 to keep the reference independent of TF32 settings.
                tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                w = m.get_weight()[:, : m.ic].to(torch.float32).cpu()
                torch.backends.cuda.matmul.allow_tf32 = tf32
                weights[path] = w
                pbytes = int(m.packed_weight.numel())
                extras = int(m.scale.numel() + m.a1.numel() + m.a2.numel())
                nbias = 0 if m.bias is None else int(m.bias.numel() * m.bias.element_size())
                report[path] = {
                    "shape": list(w.shape), "params": int(w.numel()),
                    "orig_dtype": str(self.orig_dtypes[n]),
                    "has_bias": m.bias is not None,
                    "packed_bytes": pbytes, "packed_bits_per_weight": 8.0 * pbytes / w.numel(),
                    "scale_bytes_fp32": 4 * int(m.scale.numel()),
                    "a1_bytes_fp32": 4 * int(m.a1.numel()),
                    "a2_bytes_fp32": 4 * int(m.a2.numel()),
                    "trans_bytes_fp32": 4 * int(m.Trans.linear_left.numel() + m.Trans.linear_right.numel()),
                    "bias_bytes": nbias,
                    "total_bytes": int(pbytes + 4 * extras + nbias + 4 * int(
                        m.Trans.linear_left.numel() + m.Trans.linear_right.numel())),
                    "scale_shape": list(m.scale.shape), "a1_shape": list(m.a1.shape),
                    "a2_shape": list(m.a2.shape),
                }
                packed[path] = {"shape": list(w.shape), "packed": m.packed_weight.cpu(), "scale": m.scale.detach().cpu().float(),
                                "a1": m.a1.detach().cpu().float(), "a2": m.a2.detach().cpu().float(),
                                "trans_left": m.Trans.linear_left.detach().cpu().float(),
                                "trans_right": m.Trans.linear_right.detach().cpu().float(),
                                "bias": None if m.bias is None else m.bias.detach().cpu(),
                                "orig_dtype": str(self.orig_dtypes[n]),
                                "root2": int(m.root2), "expic": int(m.expic),
                                "transdim1": int(m.transdim1), "transdim2": int(m.transdim2),
                                "orig_ic": int(m.ic)}
        return weights, packed, report

    @torch.no_grad()
    def block_error(self):
        errs = []
        for k, call in enumerate(self.calls):
            out = self.replay(call)[0]
            t = self.teachers[k].to(self.device)
            errs.append(float((out.float() - t.float()).norm() / t.float().norm()))
        return {"rel_out_mean": sum(errs) / len(errs), "rel_out_max": max(errs), "calls": len(errs)}


def cast_calls(calls, dtype=torch.float32):
    """Replay dtype must match the model dtype used for the block copy."""
    def cv(t):
        return t.to(dtype) if torch.is_tensor(t) and t.is_floating_point() else t
    out = []
    for call in calls:
        c = dict(call)
        c["x"] = cv(c["x"])
        c["kw"] = {k: (tuple(cv(t) for t in v) if isinstance(v, (tuple, list)) else cv(v))
                   for k, v in call["kw"].items()}
        if "cache" in c:
            c["cache"] = tuple(cv(t) for t in c["cache"])
        out.append(c)
    return out


class SlotCache:
    """Read-only stand-in for the prefix KV a cached attention layer sees."""

    def __init__(self, layer_idx, key, value):
        self.layer_idx = layer_idx
        self.key = key
        self.value = value

    def __getitem__(self, idx):
        if idx != self.layer_idx:
            raise KeyError(idx)
        return self.key, self.value

    def __len__(self):
        return self.layer_idx + 1

    def get_seq_length(self, *args, **kwargs):
        return self.key.shape[2]
