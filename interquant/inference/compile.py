"""Optional PyTorch compilation and the SM89 fixed sampling schedule."""

import copy

import torch

from interquant import runtime


def optimize(policy, target="sample", mode="reduce-overhead"):
    """Share weights with the eager policy and keep noise generation outside the graph."""
    fast = copy.copy(policy)
    if target == "fused":
        if getattr(policy, "_quant_report", {}).get("backend") != runtime.FUSED:
            raise ValueError("The fused schedule requires the packed-fused weight backend")
        from .sm89 import sampler, time_cache

        model = policy._model
        fast._execution_backend = runtime.FUSED_COMPILED
        if not hasattr(model, "_time_table"):
            # The split sampler bypasses attention selection in OpenPI.sample_actions.
            model.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
            model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
            sampler.configure_cameras(model)
            time_cache.install(model, runtime.DENOISE_STEPS)
            policy._sample_actions = model.sample_actions
        fast._sample_actions = sampler.compile_sampler(model, runtime.DENOISE_STEPS)
        return fast
    if target == "sample":
        model = policy._model
        compiled = torch.compile(model.sample_actions, mode=mode)

        def sample_actions(device, observation, noise=None, num_steps=10):
            if noise is None:
                noise = model.sample_noise(
                    (observation.state.shape[0], model.config.action_horizon, model.config.action_dim), device
                )
            return compiled(device, observation, noise=noise, num_steps=num_steps)

        fast._sample_actions = sample_actions
    else:
        model = copy.copy(policy._model)
        model.denoise_step = torch.compile(policy._model.denoise_step, mode=mode)
        fast._model = model
        fast._sample_actions = model.sample_actions
    fast._execution_backend = f"torch.compile:{target}:{mode}"
    return fast
