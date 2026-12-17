"""Group parallel π0.5 Expert projections without sharing learned transforms or changing split-K."""

import types

import torch
import triton
import triton.language as tl
from transformers.activations import PytorchGELUTanh
from transformers.models.gemma import modeling_gemma as gemma
from triton.language.extra.cuda import libdevice

from interquant.inference.packed_linear import _map_tokens, _packed_reduce

from .pair_mma import PairLinear, pair_gate
from .sign_mma import SignLinear, sign_mm


@triton.jit
def _group_map(X, Y, A0, B0, L0, R0, A1, B1, L1, R1, A2, B2, L2, R2,
               M: tl.constexpr, D3: tl.constexpr, BD3: tl.constexpr):
    A, B = (A0, A1, A2), (B0, B1, B2)
    L, R = (L0, L1, L2), (R0, R1, R2)
    for g in tl.static_range(2 if A2 is None else 3):
        if tl.program_id(1) == g:
            _map_tokens(X, A[g], B[g], L[g], R[g], Y + g * M * 16 * D3,
                        1024, 16, 64, D3, 16, BD3, False)


@triton.jit
def _group_reduce(P0, A0, Y0, P1, A1, Y1, P2, A2, Y2,
                  N0: tl.constexpr, N1: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
                  M: tl.constexpr):
    P, S, Y = (P0, P1, P2), (A0, A1, A2), (Y0, Y1, Y2)
    WIDTHS: tl.constexpr = (N0, N1, N1)
    SPLITS: tl.constexpr = (S0, S1, S1)
    STARTS: tl.constexpr = (0, N0, N0 + N1)
    index = tl.program_id(0) * 256
    for g in tl.static_range(2 if P2 is None else 3):
        if (index >= M * STARTS[g]) & (index < M * (STARTS[g] + WIDTHS[g])):
            _packed_reduce(P[g], S[g], None, Y[g], M, WIDTHS[g], SPLITS[g], False, STARTS[g])


@triton.jit
def _gate_up_reduce(PG, SG, PU, SU, Y, N: tl.constexpr, SPLIT: tl.constexpr, M: tl.constexpr):
    index = tl.program_id(0) * 256 + tl.arange(0, 256)
    offsets = tl.arange(0, SPLIT)[:, None] * M * N + index[None, :]
    gate = tl.sum(tl.load(PG + offsets), axis=0) * (tl.load(SG + index % N) / 2)
    up = tl.sum(tl.load(PU + offsets), axis=0) * (tl.load(SU + index % N) / 2)
    gate = gate.to(tl.bfloat16).to(tl.float32)
    up = up.to(tl.bfloat16).to(tl.float32)
    z = 0.7978845608028654 * (gate + gate * gate * gate * 0.044715)
    tl.store(Y + index, (0.5 * gate) * (1.0 + libdevice.tanh(z)) * up)


def grouped(x, *layers, fuse_gelu=False):
    """Q/K/V (K and V have equal geometry) or gate/up, with one grid per stage."""
    widths = tuple(l.out_features for l in layers)
    splits = tuple(l.split for l in layers)
    m = x.shape[-2]
    k = layers[0].lifted_k
    d3 = k // 16
    mapped = x.new_empty((len(layers), m, k), dtype=torch.float16)
    transforms = [t for l in layers for t in (l.a1, l.a2, l.trans_left, l.trans_right)]
    # Dynamo needs a flat, fully specified kernel signature, including absent V pointers.
    if len(layers) == 2:
        transforms.extend([None] * 4)
    layout = widths[:2] + splits[:2]
    _group_map[(m, len(layers))](x.contiguous(), mapped, *transforms, m, d3, triton.next_power_of_2(d3))
    partial = sign_mm(mapped, [l.packed for l in layers], list(splits))
    if fuse_gelu:
        y = x.new_empty((1, m, widths[0]))
        _gate_up_reduce[(m * widths[0] // 256,)](partial[0], layers[0].scale, partial[1], layers[1].scale,
                                                y, widths[0], splits[0], m)
        return y
    out = tuple(x.new_empty((1, m, w)) for w in widths)
    outputs = [t for l, p, y in zip(layers, partial, out) for t in (p, l.scale, y)]
    if len(layers) == 2:
        outputs.extend([None] * 3)
    _group_reduce[(m * sum(widths) // 256,)](*outputs, *layout, m)
    return out


def _attention(self, hidden_states, position_embeddings, attention_mask, past_key_value=None,
               cache_position=None, use_cache=False, **kwargs):
    if not torch.compiler.is_compiling() or use_cache or hidden_states.shape not in ((1, 10, 1024), (1, 16, 1024)):
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask,
                                  past_key_value, cache_position, use_cache, **kwargs)
    m = hidden_states.size(1)
    layers = self.q_proj, self.k_proj, self.v_proj
    projections = grouped(hidden_states, *layers)
    q, k, v = (t.view(1, m, -1, self.head_dim).transpose(1, 2) for t in projections)
    q, k = gemma.apply_rotary_pos_emb(q, k, *position_embeddings)
    if past_key_value is not None:
        pk, pv = past_key_value[self.layer_idx]
        k, v = torch.cat((pk, k), dim=2), torch.cat((pv, v), dim=2)
    y, weights = gemma.eager_attention_forward(self, q, k, v, attention_mask, scaling=self.scaling)
    return self.o_proj(y.reshape(1, m, -1)), weights


def _mlp(self, x):
    if not torch.compiler.is_compiling() or x.shape not in ((1, 10, 1024), (1, 16, 1024)):
        return type(self).forward(self, x)
    return self.down_proj(grouped(x, self.gate_proj, self.up_proj, fuse_gelu=True))


def _prefix_mlp(self, x):
    if not torch.compiler.is_compiling() or x.shape != (1, 968, 2048):
        return type(self).forward(self, x)
    gate = self.gate_proj
    up = self.up_proj(x).flatten(0, 1)
    hidden = pair_gate(gate.mapped_input(x, pair=True), gate.packed, gate.scale, up)
    return self.down_proj(hidden.unsqueeze(0))


def fuse_prefix(language):
    for layer in language.layers:
        mlp = layer.mlp
        if (isinstance(mlp.act_fn, PytorchGELUTanh) and isinstance(mlp.gate_proj, PairLinear)
                and mlp.gate_proj.bias is None and mlp.up_proj.bias is None):
            mlp.forward = types.MethodType(_prefix_mlp, mlp)


def _group_compatible(projections, widths):
    if not all(isinstance(proj, SignLinear) for proj in projections):
        return False
    k = projections[0].lifted_k
    for proj, width in zip(projections, widths, strict=True):
        if (proj.in_features != 1024 or proj.out_features != width or proj.prefix or proj.lifted_k != k
                or proj.trans_left.shape != (16, 16) or proj.trans_right.shape != (k // 16, 64)):
            raise ValueError('Incompatible π0.5 Expert group layout')
    return True


def install(expert):
    for layer in expert.layers:
        attn, mlp = layer.self_attn, layer.mlp
        if _group_compatible((attn.q_proj, attn.k_proj, attn.v_proj), (2048, 256, 256)):
            attn.forward = types.MethodType(_attention, attn)
        if isinstance(mlp.act_fn, PytorchGELUTanh) and _group_compatible((mlp.gate_proj, mlp.up_proj), (4096, 4096)):
            mlp.forward = types.MethodType(_mlp, mlp)
