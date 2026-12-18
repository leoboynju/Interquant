"""Native SM89 inference for canonical and prepacked InterQuant weights."""

from interquant.inference.packed_linear import PackedLinear
from interquant.runtime import L_PREFIX, PACKED_FIELDS, V_PREFIX

from .pair_mma import PairLinear
from .sign_mma import SignLinear


def fused_linear(name, entry):
    if entry['orig_dtype'] != 'torch.bfloat16':
        return PackedLinear(entry)
    prefix = name.startswith((V_PREFIX, L_PREFIX))
    if prefix and entry['shape'][0] != 256:
        return PairLinear(entry)
    return SignLinear(entry, prefix=prefix)


def repack_weights(blob, geometry):
    """Convert canonical CPU tensors in place using bundle.json's quantized geometry."""
    converted = {}
    for name, projection in geometry.items():
        if projection['orig_dtype'] != 'torch.bfloat16':
            continue
        key = f'quant.{name}.'
        entry = {**projection, **{field: blob[key + field] for field in PACKED_FIELDS},
                 'bias': blob.get(f'{name}.bias'), 'prepacked': False}
        layer = fused_linear(name, entry)
        for field in ('packed', 'trans_left', 'trans_right', 'a2'):
            converted[key + field] = getattr(layer, field)
    blob.pop('paligemma_with_expert.gemma_expert.lm_head.weight', None)
    blob.update(converted)
