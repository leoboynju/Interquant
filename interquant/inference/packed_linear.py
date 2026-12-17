"""Triton inference on bit-packed weights, including single-row FP32 projections."""

import torch
import triton
import triton.language as tl

# RTX 4090, M=10: (output width, lifted width) -> (BN, BK, split-K).
SMALL_GEMM_CONFIGS = {
    (2048, 2048): (64, 128, 8),
    (256, 2048): (32, 256, 8),
    (1024, 4096): (64, 128, 16),
    (4096, 2048): (128, 128, 8),
    (1024, 8192): (64, 256, 16),
}


@triton.jit
def _map_single(X, A1, A2, Left, Right, Y, D1: tl.constexpr, D2: tl.constexpr,
                D3: tl.constexpr):
    i = tl.arange(0, D1)
    j = tl.arange(0, D2)
    k = tl.arange(0, D3)
    x = tl.load(X + i[:, None] * D2 + j[None, :])
    a1 = tl.load(A1 + i[:, None] * D2 + j[None, :])
    right = tl.load(Right + k[None, :] * D2 + j[:, None])
    left = tl.load(Left + i[:, None] * D1 + i[None, :])
    y = tl.dot(x / a1, right, input_precision="tf32x3")
    y = tl.dot(left, y, input_precision="tf32x3")
    a2 = tl.load(A2 + i[:, None] * D3 + k[None, :])
    tl.store(Y + i[:, None] * D3 + k[None, :], y * a2)


@triton.jit
def _packed_gemv(X, W, Scale, Bias, Y, N: tl.constexpr, K: tl.constexpr,
                 HAS_BIAS: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, K)
    x = tl.load(X + k)
    byte = tl.load(W + rows[:, None] * (K // 8) + k[None, :] // 8,
                   rows[:, None] < N, other=0)
    signed = tl.where(((byte >> (k[None, :] % 8)) & 1) != 0, x[None, :], -x[None, :])
    y = tl.sum(signed, axis=1) * (tl.load(Scale + rows, rows < N, other=0) / 2)
    if HAS_BIAS:
        y += tl.load(Bias + rows, rows < N, other=0)
    tl.store(Y + rows, y, rows < N)


@triton.jit
def _pair_transform(y, H: tl.constexpr, W: tl.constexpr):
    a, b = tl.split(y.to(tl.float16).reshape(H, W // 2, 2))
    # PairLinear has already put the right transform and scales in MMA lane order.
    return tl.join(a + b, a - b).reshape(H, W)


@triton.jit
def _map_pair_down(X, A1, A2, Left, Right, Y, D3: tl.constexpr):
    # Keep half of the 128x128 left transform on chip for all right tiles.
    row = tl.program_id(0)
    i = tl.program_id(1) * 64 + tl.arange(0, 64)
    h = tl.arange(0, 128)
    acc = tl.full((64, 128), 0., tl.float32)
    for start in range(0, 128, 32):
        j = start + tl.arange(0, 32)
        offset = j[:, None] * 128 + h[None, :]
        x = tl.load(X + row * 16384 + offset).to(tl.float32)
        left = tl.load(Left + i[:, None] * 128 + j[None, :])
        acc = tl.dot(left, (x / tl.load(A1 + offset)).to(tl.float16), acc)
    u = acc.to(tl.float16)
    for start in range(0, D3, 64):
        j = start + tl.arange(0, 64)
        right = tl.load(Right + j[None, :] * 128 + h[:, None])
        offset = i[:, None] * D3 + j[None, :]
        y = tl.dot(u, right).to(tl.float16).to(tl.float32) * tl.load(A2 + offset)
        tl.store(Y + row * 128 * D3 + offset, _pair_transform(y, 64, 64))


@triton.jit
def _map_tokens(X, A1, A2, Left, Right, Y, IC: tl.constexpr, D1: tl.constexpr,
                D2: tl.constexpr, D3: tl.constexpr, BD1: tl.constexpr, BD3: tl.constexpr,
                PAIR: tl.constexpr = False):
    row = tl.program_id(0)
    i = tl.arange(0, BD1)
    j = tl.arange(0, D2)
    offset = i[:, None] * D2 + j[None, :]
    x = tl.load(X + row * IC + offset, (i[:, None] < D1) & (offset < IC), other=0).to(tl.float32)
    a1 = tl.load(A1 + offset, i[:, None] < D1, other=1)
    left = tl.load(Left + i[:, None] * D1 + i[None, :],
                   (i[:, None] < D1) & (i[None, :] < D1), other=0)
    if Y.dtype.element_ty == tl.float16:
        u = tl.dot(left.to(tl.float16), (x / a1).to(tl.float16)).to(tl.float16)
    for start in tl.static_range(0, D3, BD3):
        k = start + tl.arange(0, BD3)
        right = tl.load(Right + k[None, :] * D2 + j[:, None], k[None, :] < D3, other=0)
        if Y.dtype.element_ty == tl.float16:
            y = tl.dot(u, right.to(tl.float16))
        else:
            y = tl.dot(x / a1, right, input_precision="tf32x3")
            y = tl.dot(left, y, input_precision="tf32x3")
        offset = i[:, None] * D3 + k[None, :]
        valid = (i[:, None] < D1) & (k[None, :] < D3)
        scaled = y * tl.load(A2 + offset, valid, other=0)
        if PAIR:
            scaled = _pair_transform(scaled, BD1, BD3)
        tl.store(Y + row * D1 * D3 + offset, scaled, valid)


@triton.jit
def _map_right(X, A1, Right, Temp, IC: tl.constexpr, D1: tl.constexpr,
                D2: tl.constexpr, D3: tl.constexpr, BD3: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    j = tl.arange(0, D2)
    k = tl.program_id(2) * BD3 + tl.arange(0, BD3)
    offset = i[:, None] * D2 + j[None, :]
    x = tl.load(X + row * IC + offset, (i[:, None] < D1) & (offset < IC), other=0).to(tl.float32)
    a1 = tl.load(A1 + offset, i[:, None] < D1, other=1)
    right = tl.load(Right + k[None, :] * D2 + j[:, None], k[None, :] < D3, other=0)
    y = tl.dot((x / a1).to(tl.float16), right.to(tl.float16))
    tl.store(Temp + row * D1 * D3 + i[:, None] * D3 + k[None, :], y,
              (i[:, None] < D1) & (k[None, :] < D3))


@triton.jit
def _map_left(Temp, Left, A2, Y, D1: tl.constexpr, D3: tl.constexpr,
               BD1: tl.constexpr, BD3: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * 16 + tl.arange(0, 16)
    j = tl.arange(0, BD1)
    k = tl.program_id(2) * BD3 + tl.arange(0, BD3)
    left = tl.load(Left + i[:, None] * D1 + j[None, :],
                   (i[:, None] < D1) & (j[None, :] < D1), other=0).to(tl.float16)
    right = tl.load(Temp + row * D1 * D3 + j[:, None] * D3 + k[None, :],
                    (j[:, None] < D1) & (k[None, :] < D3), other=0)
    y = tl.dot(left, right)
    offset = i[:, None] * D3 + k[None, :]
    valid = (i[:, None] < D1) & (k[None, :] < D3)
    a2 = tl.load(A2 + offset, valid, other=0)
    tl.store(Y + row * D1 * D3 + offset, y * a2, valid)


@triton.jit
def _packed_gemm(A, B, Scale, Bias, C, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, HAS_BIAS: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
                 STRIDE_N: tl.constexpr, STRIDE_K: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK * SPLIT)):
        k = (start * SPLIT + tl.program_id(2)) * BK + ks
        a = tl.load(A + rows[:, None] * K + k[None, :],
                    (rows[:, None] < M) & (k[None, :] < K), other=0)
        kb = (start * SPLIT + tl.program_id(2)) * (BK // 8) + tl.arange(0, BK // 8)
        byte = tl.load(B + cols[None, :] * STRIDE_N + kb[:, None] * STRIDE_K,
                       (cols[None, :] < N) & (kb[:, None] < K // 8), other=0)
        bit = tl.arange(0, 8)
        negative = (((byte[:, None, :] >> bit[None, :, None]) & 1) ^ 1).reshape(BK, BN)
        if a.dtype == tl.float16:
            sign = ((negative.to(tl.uint16) << 15) | 0x3c00).to(tl.float16, bitcast=True)
        else:
            sign = ((negative.to(tl.uint32) << 31) | 0x3f800000).to(tl.float32, bitcast=True)
        acc = tl.dot(a, sign, acc, input_precision="tf32x3")
    if SPLIT == 1:
        scale = tl.load(Scale + cols, cols < N, other=0)
        acc = acc * (scale[None, :] / 2)
        if HAS_BIAS:
            acc += tl.load(Bias + cols, cols < N, other=0)[None, :]
    tl.store(C + tl.program_id(2) * M * N + rows[:, None] * N + cols[None, :], acc,
              (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _map_batched_left(X, A1, Left, Y, M: tl.constexpr, IC: tl.constexpr,
                       D1: tl.constexpr, D2: tl.constexpr, BI: tl.constexpr, BK: tl.constexpr):
    i = tl.program_id(0) * BI + tl.arange(0, BI)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    row, col = c // D2, c % D2
    y = tl.full((BI, 128), 0., tl.float32)
    for start in range(0, D1, BK):
        j = start + tl.arange(0, BK)
        left = tl.load(Left + i[:, None] * D1 + j[None, :],
                       (i[:, None] < D1) & (j[None, :] < D1), other=0)
        offset = j[:, None] * D2 + col[None, :]
        x = tl.load(X + row[None, :] * IC + offset,
                    (row[None, :] < M) & (j[:, None] < D1) & (offset < IC), other=0).to(tl.float32)
        a1 = tl.load(A1 + offset, j[:, None] < D1, other=1)
        y = tl.dot(left, (x / a1).to(tl.float16), y)
    tl.store(Y + row[None, :] * D1 * D2 + i[:, None] * D2 + col[None, :], y,
              (row[None, :] < M) & (i[:, None] < D1))


@triton.jit
def _map_batched_pair(Left, Right, A2, Y, ROWS: tl.constexpr, D1: tl.constexpr,
                      D2: tl.constexpr, D3: tl.constexpr):
    # This path is used by padded SigLIP fc2 (D1=68, D2=64).
    rows = tl.program_id(0) * 128 + tl.arange(0, 128)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, D2)
    x = tl.load(Left + rows[:, None] * D2 + k[None, :], rows[:, None] < ROWS, other=0)
    r = tl.load(Right + cols[None, :] * D2 + k[:, None], cols[None, :] < D3, other=0)
    scale = tl.load(A2 + (rows[:, None] % D1) * D3 + cols[None, :], cols[None, :] < D3, other=0)
    # Preserve the half-precision rounding before scaling.
    y = tl.dot(x, r).to(tl.float16).to(tl.float32) * scale
    tl.store(Y + rows[:, None] * D3 + cols[None, :], _pair_transform(y, 128, 64),
             (rows[:, None] < ROWS) & (cols[None, :] < D3))


@triton.jit
def _packed_reduce(P, Scale, Bias, Y, M: tl.constexpr, N: tl.constexpr,
                    SPLIT: tl.constexpr, HAS_BIAS: tl.constexpr, COL_BASE: tl.constexpr):
    index = tl.program_id(0) * 256 - M * COL_BASE + tl.arange(0, 256)
    part = tl.arange(0, SPLIT)
    values = tl.load(P + part[:, None] * M * N + index[None, :], index[None, :] < M * N, other=0)
    y = tl.sum(values, axis=0) * (tl.load(Scale + index % N, index < M * N, other=0) / 2)
    if HAS_BIAS:
        y += tl.load(Bias + index % N, index < M * N, other=0)
    tl.store(Y + index, y, index < M * N)


class PackedLinear(torch.nn.Module):
    def __init__(self, entry, *, prepacked=False):
        super().__init__()
        self.out_features, self.in_features = entry["shape"]
        self.d1, self.d2 = entry["transdim1"], entry["transdim2"]
        self.lifted_k = entry["a2"].numel()
        # The kernels use raw pointer offsets computed from the transform dimensions.
        if (self.d1 < 1 or self.d2 not in (64, 128) or self.d1 * self.d2 < self.in_features
                or not self.lifted_k or self.lifted_k % (8 * self.d1)
                or entry["a1"].numel() != self.d1 * self.d2
                or entry["trans_left"].shape != (self.d1, self.d1)
                or entry["trans_right"].shape != (self.lifted_k // self.d1, self.d2)
                or entry["scale"].numel() != self.out_features
                or (not prepacked and (entry["packed"].dtype != torch.uint8
                    or entry["packed"].numel() * 8 != self.out_features * self.lifted_k))
                or (entry["bias"] is not None and entry["bias"].numel() != self.out_features)):
            raise ValueError("Packed projection tensor sizes do not match the transform geometry")
        self.transposed_packing = entry["orig_dtype"] == "torch.bfloat16"
        # OpenPI reads q_proj.weight.dtype to select activation dtype.
        self.register_buffer("weight", torch.empty(0, dtype=getattr(torch, entry["orig_dtype"].split(".")[-1])), persistent=False)
        for name in ["packed", "scale", "a1", "a2", "trans_left", "trans_right", "bias"]:
            value = entry[name]
            if name == "packed" and not prepacked:
                value = value.reshape(self.out_features, -1)
                if self.transposed_packing:
                    value = value.T
            self.register_buffer(name, None if value is None else value.detach().clone().contiguous())
        self.packed_stride_n = 1 if self.transposed_packing else self.lifted_k // 8
        self.packed_stride_k = self.out_features if self.transposed_packing else 1
        if self.transposed_packing:
            self.trans_left = self.trans_left.half()
            self.trans_right = self.trans_right.half()

    def mapped_input(self, x, pair=False):
        m = x.numel() // self.in_features
        d3 = self.lifted_k // self.d1
        if pair and self.in_features == 16384:
            mapped = x.new_empty((m, self.lifted_k), dtype=torch.float16)
            _map_pair_down[(m, 2)](x.contiguous(), self.a1, self.a2, self.trans_left, self.trans_right,
                                   mapped, d3, num_stages=1, num_warps=4)
            return mapped
        if m > 16 and x.dtype == torch.bfloat16 and self.d1 >= 64:
            left = torch.empty((m, self.d1, self.d2), device=x.device, dtype=torch.float16)
            bi, bk = (64, 32) if pair else (32, triton.next_power_of_2(self.d1))
            _map_batched_left[(triton.cdiv(self.d1, bi), triton.cdiv(m * self.d2, 128))](
                x.contiguous(), self.a1, self.trans_left, left, m, self.in_features,
                self.d1, self.d2, bi, bk, num_stages=1)
            if pair:
                mapped = x.new_empty((m, self.lifted_k), dtype=torch.float16)
                _map_batched_pair[(triton.cdiv(m * self.d1, 128), triton.cdiv(d3, 64))](
                    left, self.trans_right, self.a2, mapped, m * self.d1, self.d1, self.d2, d3,
                    num_stages=2, num_warps=8)
                return mapped
            right = left.reshape(-1, self.d2) @ self.trans_right.T
            return (right.reshape(m, self.lifted_k).float() * self.a2).half()
        mapped = torch.empty((m, self.lifted_k), device=x.device,
                             dtype=torch.float16 if x.dtype == torch.bfloat16 else torch.float32)
        if x.dtype == torch.bfloat16 and self.d1 >= 64:
            temp = torch.empty_like(mapped)
            bd3 = 64 if self.d1 > 64 or self.d2 > 64 else 128
            _map_right[(m, triton.cdiv(self.d1, 16), triton.cdiv(d3, bd3))](
                x.contiguous(), self.a1, self.trans_right, temp, self.in_features,
                self.d1, self.d2, d3, bd3)
            _map_left[(m, triton.cdiv(self.d1, 16), triton.cdiv(d3, bd3))](
                temp, self.trans_left, self.a2, mapped, self.d1, d3,
                triton.next_power_of_2(self.d1), bd3)
        else:
            _map_tokens[(m,)](x.contiguous(), self.a1, self.a2, self.trans_left, self.trans_right, mapped,
                              self.in_features, self.d1, self.d2, d3,
                              max(16, triton.next_power_of_2(self.d1)), 32 if pair else triton.next_power_of_2(d3),
                              pair, num_warps=2 if pair else 4)
        return mapped

    def forward(self, x):
        if (x.numel() == self.in_features and x.dtype == torch.float32 and x.is_contiguous() and not self.transposed_packing
                and (self.in_features, self.d1, self.d2, self.lifted_k) == (1024, 16, 64, 2048)):
            mapped = torch.empty(self.lifted_k, device=x.device, dtype=torch.float32)
            _map_single[(1,)](x, self.a1, self.a2, self.trans_left, self.trans_right, mapped,
                              self.d1, self.d2, self.lifted_k // self.d1)
            out = torch.empty(self.out_features, device=x.device, dtype=x.dtype)
            rows = 2 if self.out_features == 3072 else 4
            _packed_gemv[(triton.cdiv(self.out_features, rows),)](
                mapped, self.packed, self.scale, self.bias if self.bias is not None else self.scale,
                out, self.out_features, self.lifted_k, self.bias is not None, rows)
            return out.reshape(*x.shape[:-1], self.out_features)
        m = x.numel() // self.in_features
        mapped = self.mapped_input(x)
        out = torch.empty((m, self.out_features), device=x.device, dtype=x.dtype)
        bm = 16 if m <= 16 else 32
        split = max(1, min(16, triton.next_power_of_2(128 // triton.cdiv(self.out_features, 64)))) if m <= 16 else 1
        bn, bk = 64, 128
        if m <= 16 and x.dtype == torch.bfloat16:
            bn, bk, split = SMALL_GEMM_CONFIGS.get((self.out_features, self.lifted_k), (bn, bk, split))
        elif m > 256 and self.out_features >= 1024:
            bm, bn, bk = 128, 64, 64
        split = min(split, triton.next_power_of_2(triton.cdiv(self.lifted_k, bk)))
        partial = torch.empty((split, m, self.out_features), device=x.device, dtype=torch.float32) if split > 1 else out
        _packed_gemm[(triton.cdiv(m, bm), triton.cdiv(self.out_features, bn), split)](
            mapped, self.packed, self.scale, self.bias if self.bias is not None else self.scale,
            partial, m, self.out_features, self.lifted_k, self.bias is not None, bm, bn, bk, split,
            self.packed_stride_n, self.packed_stride_k, num_stages=2)
        if split > 1:
            _packed_reduce[(triton.cdiv(m * self.out_features, 256),)](
                partial, self.scale, self.bias if self.bias is not None else self.scale,
                out, m, self.out_features, split, self.bias is not None, 0)
        return out.reshape(*x.shape[:-1], self.out_features)
