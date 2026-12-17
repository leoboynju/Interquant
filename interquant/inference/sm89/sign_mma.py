"""SM89 packed K/V and Expert projections, with the original FP32 reduction order."""

import functools

import torch
import triton
import triton.language as tl

from interquant.inference.packed_linear import PackedLinear, _packed_reduce

from .pair_mma import compile_cuda


def sign_codes(raw):
    """Arrange K64 x N16 bits as 32 lane words. Each bit is a negative sign."""
    n, byte_k = raw.shape
    words = raw.contiguous().view(torch.int32).view(n // 16, 2, 8, byte_k // 8, 2)
    words = words.permute(3, 0, 2, 4, 1).reshape(-1, 2, 2)
    shift = torch.arange(4, dtype=torch.int32, device=raw.device) * 4
    packed = torch.zeros((len(words), 4), dtype=torch.int32, device=raw.device)
    for step in range(2):
        for channel in range(2):
            w = ~words[:, step, channel, None] >> shift
            # Each lane takes two consecutive half pairs at K offsets 4*lane and 4*lane+16.
            for pair in range(2):
                p = w >> (2 * pair)
                signs = (p & 1) | ((p & 2) << 15) | ((p >> 14) & 4) | ((p << 1) & 0x40000)
                packed |= signs << (8 * step + 4 * pair + channel)
    return packed.view(byte_k // 4, n)


_LIFTED_WIDTHS = (128, 160, 192, 256)


@functools.lru_cache
def _kernel(device, m, k, widths, splits, cols, warps):
    defines = (f'#define GROUPS {len(widths)}\n#define UNROLL {8 if k == 10240 else 4}\n'
               f'constexpr int M={m}, K={k}, N0={widths[0]}, S0={splits[0]}, COLS={cols}, WARPS={warps};\n')
    return compile_cuda(device, 'sign_mma.cu', 'sign_mm', defines)


def _outputs(x, weights, splits):
    m = x.size(-2)
    return [x.new_empty((m, w.size(1)), dtype=torch.bfloat16) if s == 1 else
            x.new_empty((s, m, w.size(1)), dtype=torch.float32) for w, s in zip(weights, splits, strict=True)]


@torch.library.custom_op('interquant::sign_mm', mutates_args=(), device_types='cuda')
def sign_mm(x: torch.Tensor, weights: list[torch.Tensor], splits: list[int],
            scale: torch.Tensor | None = None) -> list[torch.Tensor]:
    m, k = x.shape[-2:]
    widths = tuple(w.size(1) for w in weights)
    splits = tuple(splits)
    if scale is not None:
        valid = (k // 32 in _LIFTED_WIDTHS and k % 32 == 0 and widths == (256,) and splits == (1,)
                 and m > 0 and m % 8 == 0
                 and scale.dtype == torch.float32 and scale.device == x.device and scale.numel() == 256
                 and scale.is_contiguous())
    else:
        valid = m in (10, 16) and (
            (k // 16 in _LIFTED_WIDTHS and k % 16 == 0 and (widths, splits) in (
                ((2048, 256, 256), (8, 16, 16)), ((4096, 4096), (4, 4)),
                ((2048,), (8,)), ((256,), (16,)), ((4096,), (4,))))
            or (widths == (1024,) and splits == (16,)
                and any(k in (32 * d, 64 * d) for d in _LIFTED_WIDTHS)))
    if (not valid or x.dtype != torch.float16 or not x.is_contiguous() or x.data_ptr() % 4
            or x.numel() != len(weights) * m * k or not all(
                w.dtype == torch.int32 and w.device == x.device and w.is_contiguous() and w.shape == (k // 32, n)
                for w, n in zip(weights, widths))):
        raise ValueError('Invalid π0.5 sign MMA layout')
    out = _outputs(x, weights, splits)
    cols = 64 if widths[0] == 4096 else 32
    warps = 2 if widths[0] in (256, 2048) else 4
    tiles = sum(n * s for n, s in zip(widths, splits)) // (cols * warps * splits[0])
    args = [t for pair in zip(weights, out) for t in pair] + [x] * (6 - 2 * len(weights))
    _kernel(x.device, m, k, widths, splits, cols, warps)(
        grid=(tiles, triton.cdiv(m, 8), splits[0]), block=(32 * warps, 1, 1),
        args=[x, *args, x if scale is None else scale])
    return out


@sign_mm.register_fake
def _fake(x, weights, splits, scale=None):
    return _outputs(x, weights, splits)


@triton.jit
def _expert_down(X, A1, A2, Left, Right, Y, D3: tl.constexpr):
    # Right then left, retaining the intermediate FP16 rounding without a global temporary.
    row = tl.program_id(0)
    i = tl.arange(0, 64)
    j = tl.program_id(1) * 32 + tl.arange(0, 32)
    src = i[:, None] * 64 + i[None, :]
    x = tl.load(X + row * 4096 + src).to(tl.float32) / tl.load(A1 + src)
    right = tl.load(Right + j[None, :] * 64 + i[:, None])
    left = tl.load(Left + src)
    tmp = tl.dot(x.to(tl.float16), right).to(tl.float16)
    dst = i[:, None] * D3 + j[None, :]
    tl.store(Y + row * 64 * D3 + dst, tl.dot(left, tmp) * tl.load(A2 + dst))


class SignLinear(PackedLinear):
    def __init__(self, entry, *, prefix):
        prepacked = entry['prepacked']
        super().__init__(entry, prepacked=prepacked)
        self.prefix = prefix
        self.d3 = self.lifted_k // self.d1
        geometry = (self.out_features, self.d1)
        expected = ((256, 32),) if prefix else ((2048, 16), (256, 16), (4096, 16), (1024, 32), (1024, 64))
        if (self.bias is not None or not self.transposed_packing or self.d2 != 64
                or geometry not in expected or self.d1 * 64 != self.in_features or self.d3 not in _LIFTED_WIDTHS):
            raise ValueError('Expected a bias-free π0.5 BF16 sign projection')
        self.split = 1 if prefix else {2048: 8, 256: 16, 4096: 4, 1024: 16}[self.out_features]
        if prepacked:
            if self.packed.dtype != torch.int32 or self.packed.shape != (self.lifted_k // 32, self.out_features):
                raise ValueError('Invalid prepacked sign layout')
        else:
            self.packed = sign_codes(entry['packed'].reshape(self.out_features, -1))

    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.size(-1) != self.in_features:
            raise ValueError('Expected a BF16 input matching the sign projection')
        m = x.numel() // self.in_features
        if self.in_features == 4096:
            mapped = x.new_empty((m, self.lifted_k), dtype=torch.float16)
            _expert_down[(m, self.d3 // 32)](x.contiguous(), self.a1, self.a2, self.trans_left,
                                              self.trans_right, mapped, self.d3, num_warps=4)
        else:
            mapped = self.mapped_input(x)
        if self.prefix:
            y, = sign_mm(mapped, [self.packed], [1], self.scale)
        else:
            partial, = sign_mm(mapped, [self.packed], [self.split])
            y = x.new_empty((m, self.out_features))
            _packed_reduce[(m * self.out_features // 256,)](partial, self.scale, self.scale, y,
                                                            m, self.out_features, self.split, False, 0)
        return y.reshape(*x.shape[:-1], self.out_features)
