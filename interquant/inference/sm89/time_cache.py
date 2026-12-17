"""Precompute π₀.₅ LIBERO's fixed Euler-time conditioning."""

import types

import torch
from torch import nn


class _CachedModulation(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, modulation):
        return modulation[:, self.layer]


@torch.no_grad()
def install(model, steps):
    if steps != 10 or not model.pi05 or getattr(model.config, 'rtc_max_delay', 0):
        raise ValueError('Time cache requires π0.5 LIBERO and ten denoising steps')

    expert = model.paligemma_with_expert.gemma_expert.model
    norms = [module for module in expert.modules()
             if getattr(module, "dense", None) is not None]
    if len(norms) != 37:
        raise ValueError("time cache requires 37 adaptive Expert norms")

    original_sample_actions = type(model).sample_actions
    device = model.time_mlp_in.weight.device
    dummy = torch.zeros(1, model.config.action_horizon, model.action_in_proj.in_features, device=device)
    time = torch.tensor(1.0, device=device, dtype=torch.float32)
    dt = torch.tensor(-1.0 / steps, device=device, dtype=torch.float32)
    # Use the original M=1 projections and the sampler's FP32 recurrence, not a batched GEMM.
    tables = []
    schedule = []
    for _ in range(steps):
        schedule.append(time)
        _, pad, attn, cond = model.embed_suffix(None, dummy, time[None])
        tables.append(torch.cat([norm.dense(cond) for norm in norms]))
        time = time + dt
    model.register_buffer('_time_schedule', torch.stack(schedule), persistent=False)
    model.register_buffer('_time_table', torch.stack(tables), persistent=False)
    model.register_buffer('_suffix_pad', pad, persistent=False)
    model.register_buffer('_suffix_attn', attn, persistent=False)
    for i, norm in enumerate(norms):
        norm.cond_dim = model._time_table.shape[-1]
        norm.dense = _CachedModulation(i)
    del model.time_mlp_in
    del model.time_mlp_out

    def embed_suffix(self, state, noisy_actions, timestep):
        batch = noisy_actions.shape[0]
        index = ((1.0 - timestep) * steps).round().long()
        cond = self._time_table.index_select(0, index)
        return (self.action_in_proj(noisy_actions), self._suffix_pad.expand(batch, -1),
                self._suffix_attn.expand(batch, -1), cond)

    def sample_actions(self, device, observation, noise=None, num_steps=steps):
        if num_steps != steps:
            raise ValueError('Time cache supports only ten denoising steps')
        return original_sample_actions(self, device, observation, noise=noise, num_steps=steps)

    model.embed_suffix = types.MethodType(embed_suffix, model)
    model.sample_actions = types.MethodType(sample_actions, model)
    return model
