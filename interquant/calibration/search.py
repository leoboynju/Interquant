"""Exact 24-to-8 codebook search over both signs of each lattice point."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pair_min(dot, p2, z2, distances, indices, start, C: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(dot + row * C + cols)
    base = tl.load(z2 + row) + tl.load(p2 + cols)
    pos = base - 2.0 * value
    neg = base + 2.0 * value
    distance = tl.minimum(tl.min(pos, 0), tl.min(neg, 0))
    # Opposite signs may tie after fp32 rounding. Match the first index of the full table.
    code = start + cols
    pos_code = tl.where(pos == distance, code, 1 << 24)
    neg_code = tl.where(neg == distance, (1 << 24) - 1 - code, 1 << 24)
    offset = row * (C // BLOCK) + tile
    tl.store(distances + offset, distance)
    tl.store(indices + offset, tl.minimum(tl.min(pos_code, 0), tl.min(neg_code, 0)))


def pair_min_24(dot, p2, z2, start):
    rows, cols = dot.shape
    block = 1024
    grid = (rows, cols // block)
    distances = dot.new_empty(grid)
    indices = torch.empty(grid, dtype=torch.int64, device=dot.device)
    _pair_min[grid](dot, p2, z2, distances, indices, start, cols, block, num_warps=4, enable_fp_fusion=False)
    best = distances.min(1).values
    return best, torch.where(distances == best[:, None], indices, 1 << 24).min(1).values
