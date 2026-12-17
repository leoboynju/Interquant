"""Packed prefix: one bit per lifted sign, two nonzeros per four inputs."""

import ctypes
import functools
from pathlib import Path

import torch
import triton

from interquant.inference.packed_linear import PackedLinear

_PAIR_EXPANSIONS = (4, 5, 6, 8)  # Twice the lifted/input ratio.
# SM89: (output channels, lifted K) -> (rows/warp, columns/warp, warps, K unroll, CTA group).
_ACC16_TILES = {
    (n, k * expansion // 2): tile
    for (n, k), tile in {
        (16384, 2048): (32, 64, 4, 8, 64),
        (2048, 16384): (32, 64, 4, 8, 1),
        (2048, 2048): (32, 64, 4, 8, 8),
        (2048, 1152): (24, 64, 4, 4, 8),
        (1152, 4352): (32, 32, 4, 8, 9),
        (4304, 1152): (16, 64, 4, 4, 17),
        (1152, 1152): (16, 32, 4, 8, 9),
    }.items()
    for expansion in _PAIR_EXPANSIONS
}

@functools.lru_cache
def _kernel(device, bias, m, n, k, rows, cols, warps, unroll, gate):
    chains = 2 if k in (40960, 5120, 2880) else 1
    # On 4090 D the long Down reduction and fused Gate benefit from lower register pressure.
    if (m == 968 and (n == 16384 or (n == 2048 and k >= 32768))
            and torch.cuda.get_device_name(device).endswith('4090 D')):
        chains, unroll = (2, 8) if n == 16384 and not gate else (1, 4)
    source = (f'#define HAS_BIAS {int(bias)}\n#define ROWS {rows}\n#define COLS {cols}\n'
              f'#define WARPS {warps}\n#define UNROLL {unroll}\n#define CHAINS {chains}\n'
              f'constexpr int M={m}, N={n}, K={k};\n')
    if gate:
        return compile_cuda(device, 'pair_mma.cu', 'spmm_gate', source + '#define FUSE_GATE 1\n#define spmm spmm_gate\n')
    return compile_cuda(device, 'pair_mma.cu', 'spmm', source)


def compile_cuda(device, filename, name, defines):
    # The PyTorch wheel has the versioned NVRTC library, without the SDK's libnvrtc.so link.
    from torch.cuda._utils import _cuda_load_module

    lib = ctypes.CDLL('libnvrtc.so.12')
    program = ctypes.c_void_p()
    path = Path(__file__).with_name(filename)
    source = defines.encode() + path.read_bytes()
    if lib.nvrtcCreateProgram(ctypes.byref(program), source, path.name.encode(), 0, None, None):
        raise RuntimeError(f'Failed to create {filename} program')
    try:
        options = (ctypes.c_char_p * 1)(b'--gpu-architecture=compute_89')
        size = ctypes.c_size_t()
        if lib.nvrtcCompileProgram(program, 1, options):
            lib.nvrtcGetProgramLogSize(program, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(program, log)
            raise RuntimeError(log.value.decode())
        if lib.nvrtcGetPTXSize(program, ctypes.byref(size)):
            raise RuntimeError('NVRTC did not produce PTX')
        ptx = ctypes.create_string_buffer(size.value)
        if lib.nvrtcGetPTX(program, ptx):
            raise RuntimeError(f'Failed to read PTX for {filename}')
        with torch.cuda.device(device):
            return _cuda_load_module(ptx.value, [name])[name]
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(program))


def _check_layout(x, bits, scale, bias):
    m, k = x.shape
    n = scale.numel()
    if (m <= 0 or k <= 0 or n <= 0 or k % 64 or n % (16 if bias is not None else 128)
            or bits.shape != (k // 32, (n + 127) // 128 * 128) or x.dtype != torch.float16
            or bits.dtype != torch.int32 or scale.dtype != torch.float32
            or x.data_ptr() % 16 or bits.data_ptr() % 8
            or not all(t.device == x.device and t.is_contiguous() for t in (x, bits, scale))):
        raise ValueError('Invalid paired projection layout')
    if bias is not None and (bias.dtype != torch.bfloat16 or bias.numel() != n
                             or bias.device != x.device or not bias.is_contiguous()):
        raise ValueError('Invalid vision bias')
    return m, n, k


def _project(x, bits, scale, bias, up=None):
    if x.shape[1] % 64 == 32:
        x = torch.nn.functional.pad(x, (0, 32))
    m, n, k = _check_layout(x, bits, scale, bias)
    rows, cols, warps, unroll, group = _ACC16_TILES.get((n, k), (32, 32, 4, 4, bits.shape[1] // 128))
    if up is not None:
        group = 1
    out = x.new_empty((m, n), dtype=torch.bfloat16)
    tiles = bits.shape[1] // (warps * cols)
    aux = up if up is not None else bias
    _kernel(x.device, bias is not None, m, n, k, rows, cols, warps, unroll, up is not None)(
        grid=(group, (m + rows - 1) // rows, tiles // group), block=(32 * warps, 1, 1),
        args=[x, bits, scale, out, aux if aux is not None else x])
    return out


@torch.library.custom_op('interquant::pair_acc16', mutates_args=(), device_types='cuda')
def pair_acc16(x: torch.Tensor, bits: torch.Tensor, scale: torch.Tensor,
               bias: torch.Tensor | None = None) -> torch.Tensor:
    return _project(x, bits, scale, bias)


@torch.library.custom_op('interquant::pair_gate', mutates_args=(), device_types='cuda')
def pair_gate(x: torch.Tensor, bits: torch.Tensor, scale: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if (up.shape != (x.size(0), scale.numel()) or up.dtype != torch.bfloat16
            or up.device != x.device or not up.is_contiguous()):
        raise ValueError('Expected a matching contiguous BF16 Up projection')
    return _project(x, bits, scale, None, up)


@pair_gate.register_fake
def _fake_gate(x, bits, scale, up):
    return torch.empty_like(up)


@pair_acc16.register_fake
def _fake(x, bits, scale, bias=None):
    return x.new_empty((x.shape[0], scale.numel()), dtype=torch.bfloat16)


def pair_codes(bits):
    """Even bits select sum/difference; odd bits carry both K32 steps' FP16 signs."""
    if bits.shape[0] % 2:
        bits = torch.nn.functional.pad(bits, (0, 0, 0, 1))
    k, n = bits.shape
    words = bits.view(k // 2, 2, n // 16, 2, 8).permute(0, 2, 4, 1, 3).reshape(-1, 2, 2)
    selectors = (words ^ (words >> 1)) & 0x55555555
    # The two contributing lanes supply 16 selectors each, spanning channels j and j+8.
    halves = selectors.contiguous().view(torch.int16).view(-1, 2, 2, 2)
    packed = halves.transpose(2, 3).contiguous().view(torch.int32).reshape(-1, 4)
    shift = torch.arange(4, device=bits.device, dtype=torch.int32) * 4
    for step in range(2):
        for channel in range(2):
            w = ~words[:, step, channel, None] >> shift
            signs = (w & 1) | ((w & 4) << 14) | ((w >> 12) & 0x10) | ((w << 2) & 0x100000)
            packed |= signs << (8 * step + 2 * channel + 1)
    return packed.view_as(bits)


class PairLinear(PackedLinear):
    def __init__(self, entry):
        prepacked = entry['prepacked']
        super().__init__(entry, prepacked=prepacked)
        k = self.d1 * self.d2
        if (not self.transposed_packing or (self.in_features, self.d1, self.d2) not in (
                (1152, 18, 64), (4304, 68, 64), (2048, 32, 64), (16384, 128, 128))
                or 2 * self.lifted_k not in tuple(k * expansion for expansion in _PAIR_EXPANSIONS)):
            raise ValueError('Unsupported PairLinear prefix projection geometry')
        if prepacked:
            if self.packed.dtype != torch.int32 or self.packed.shape != (
                    triton.cdiv(self.lifted_k, 64) * 2, triton.cdiv(self.out_features, 128) * 128):
                raise ValueError('Invalid prepacked pair layout')
            return
        bits = entry['packed'].reshape(self.out_features, -1).view(torch.int32).T.contiguous()
        # SigLIP fc1 has 4304 outputs. Pad codes once instead of branching in every MMA iteration.
        if self.out_features % 128:
            bits = torch.nn.functional.pad(bits, (0, -self.out_features % 128))
        self.packed = pair_codes(bits)
        # The learned transform emits pairs in K32 lane order.
        d3 = self.lifted_k // self.d1
        order = torch.arange(d3, device=bits.device).view(-1, 4, 4, 2).transpose(1, 2).reshape(-1)
        self.trans_right = self.trans_right.index_select(0, order)
        self.a2 = self.a2.view(self.d1, d3).index_select(1, order).flatten()

    def forward(self, x):
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.in_features or x.numel() <= 16 * self.in_features:
            raise ValueError('PairLinear expects a BF16 prefix with more than 16 rows')
        mapped = self.mapped_input(x, pair=True)
        return pair_acc16(mapped, self.packed, self.scale, self.bias).reshape(*x.shape[:-1], self.out_features)
