"""Capture the fixed π₀.₅ LIBERO prefix and denoising schedule."""

import math
import threading
import types

import torch


def configure_cameras(model):
    """Build the attention mask on device for CUDA graph capture."""
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        batch = lang_tokens.shape[0]
        features = self.paligemma_with_expert.embed_image(torch.stack(images, dim=1).flatten(0, 1))
        visual = features.reshape(batch, -1, features.shape[-1])
        visual_pad = torch.stack(img_masks, dim=1).repeat_interleave(visual.shape[1] // len(images), dim=1)
        text = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        embs = torch.cat((visual, text * math.sqrt(text.shape[-1])), dim=1)
        pad = torch.cat((visual_pad, lang_masks), dim=1)
        return embs, pad, torch.zeros_like(pad)

    model.embed_prefix = types.MethodType(embed_prefix, model)


def _capture_schedule(run):
    from jax import tree_util

    graph = owner = signature = inputs = result = None
    lock = threading.Lock()

    def replay(observation, noise):
        nonlocal graph, owner, signature, inputs, result
        flat, structure = tree_util.tree_flatten((observation, noise))
        stream = torch.cuda.current_stream(noise.device)
        with lock:
            if graph is None:
                owner, signature = stream, structure
                capture = torch.cuda.CUDAGraph()
                side = torch.cuda.Stream(device=noise.device)
                side.wait_stream(stream)
                with torch.cuda.stream(side):
                    inputs = [x.clone() for x in flat]
                    args = tree_util.tree_unflatten(structure, inputs)
                    for _ in range(3):
                        run(*args)
                    with torch.cuda.graph(capture, stream=side):
                        result = run(*args)
                stream.wait_stream(side)
                graph = capture
            elif (owner != stream or structure != signature or
                  any(x.shape != buf.shape or x.dtype != buf.dtype or x.device != buf.device
                      for x, buf in zip(flat, inputs, strict=True))):
                return run(observation, noise)
            else:
                for buf, x in zip(inputs, flat, strict=True):
                    buf.copy_(x)
            graph.replay()
            # A subsequent replay overwrites the graph-owned output.
            return result.clone()

    return replay


def compile_sampler(model, steps):
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

    def prefix(observation):
        images, masks, tokens, text_mask, state = model._preprocess_observation(observation, train=False)
        embeddings, pad, attn = model.embed_prefix(images, masks, tokens, text_mask)
        mask = model._prepare_attention_masks_4d(make_att_2d_masks(pad, attn))
        _, cache = model.paligemma_with_expert.forward(
            attention_mask=mask, position_ids=pad.long().cumsum(-1) - 1, past_key_values=None,
            inputs_embeds=[embeddings, None], use_cache=True)
        return state, pad, cache

    def step(x, t, state, pad, cache):
        velocity = model.denoise_step(state, pad, cache, x, t.expand(x.shape[0]))
        return x + (-1.0 / steps) * velocity

    run_prefix = torch.compile(prefix, mode='default', dynamic=False)
    compiled_step = torch.compile(step, mode='default', dynamic=False)

    def run(observation, noise):
        context = run_prefix(observation)
        x = noise
        for t in model._time_schedule.unbind():
            x = compiled_step(x, t, *context)
        return x

    schedule = _capture_schedule(run)

    @torch.no_grad()
    def sample(device, observation, noise=None, num_steps=steps):
        if num_steps != steps:
            raise ValueError('Fused schedule supports only ten denoising steps')
        if noise is None:
            shape = (observation.state.shape[0], model.config.action_horizon, model.config.action_dim)
            noise = model.sample_noise(shape, device)
        return schedule(observation, noise)

    return sample
