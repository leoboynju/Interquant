"""OpenPI π₀.₅ LIBERO policy, rollout protocol and projection names."""

import dataclasses
import os
import pathlib
import subprocess

ROOT = pathlib.Path(__file__).resolve().parents[1]
OPENPI = pathlib.Path(os.environ.get("OPENPI_SRC", str(ROOT / "third_party/openpi")))
MODEL_STORE = pathlib.Path(os.environ.get("PI05_MODEL_ROOT", ROOT / "work")).expanduser().resolve()
CALIB = MODEL_STORE / "calibration/calib_320.npz"
ARTIFACTS = CALIB.parent / "blocks"
KV_ARTIFACTS = CALIB.parent / "kv_aware"
CHECKPOINT = MODEL_STORE / "original"
ASSETS = CHECKPOINT / "assets"
ASSET_ID = "physical-intelligence/libero"
DENOISE_STEPS = 10
ACTION_HORIZON = 10
ROOT_BATCH_ROWS = 256
SUITE_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
REPLAN_STEPS = 5
WAIT_STEPS = 10
SEED = 7


def load_policy(*, device="cuda:0"):
    from openpi.training import config

    cfg = config.get_config("pi05_libero")
    assert cfg.model.pi05 and cfg.model.action_horizon == ACTION_HORIZON
    cfg = dataclasses.replace(
        cfg, assets_base_dir=str(ASSETS), model=dataclasses.replace(cfg.model, pytorch_compile_mode=None)
    )
    model = cfg.model.load_pytorch(cfg, str(CHECKPOINT / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    return make_policy(model, cfg, ASSETS, device)


def make_policy(model, cfg, assets, device):
    """Use the same OpenPI transforms and quantile statistics for FP and quantized models."""
    from openpi import transforms
    from openpi.policies.policy import Policy

    data = cfg.data.create(assets, cfg.model)
    if data.norm_stats is None:
        raise FileNotFoundError(assets / ASSET_ID / "norm_stats.json")
    return Policy(
        model,
        transforms=[transforms.InjectDefaultPrompt(None), *data.data_transforms.inputs,
                    transforms.Normalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                    *data.model_transforms.inputs],
        output_transforms=[*data.model_transforms.outputs,
                           transforms.Unnormalize(data.norm_stats, use_quantiles=data.use_quantile_norm),
                           *data.data_transforms.outputs],
        sample_kwargs={"num_steps": DENOISE_STEPS}, metadata=cfg.policy_metadata,
        is_pytorch=True, pytorch_device=device,
    )


def openpi_commit():
    return subprocess.check_output(["git", "-C", str(OPENPI), "rev-parse", "HEAD"], text=True).strip()


def identity(model_dir=None):
    import importlib.metadata

    checkpoint = pathlib.Path(model_dir) if model_dir is not None else CHECKPOINT
    return {
        "baseline_commit": openpi_commit(),
        "weights_bytes": (checkpoint / "model.safetensors").stat().st_size,
        "denoising_steps": DENOISE_STEPS,
        "action_horizon": ACTION_HORIZON,
        "replan_steps": REPLAN_STEPS,
        "wait_steps": WAIT_STEPS,
        "seed": SEED,
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "mujoco_egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID"),
        "versions": {p: importlib.metadata.version(p)
                     for p in ("torch", "numpy", "robosuite", "mujoco", "bddl", "gym", "transformers")},
    }


def device_report():
    import torch

    return {"torch_device_count": torch.cuda.device_count(),
            "torch_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "cuda_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None}


V_PREFIX = "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers."
L_PREFIX = "paligemma_with_expert.paligemma.model.language_model.layers."
E_PREFIX = "paligemma_with_expert.gemma_expert.model.layers."
V_LEAVES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2")
GEMMA_LEAVES = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
MODEL_ROOT = ("action_in_proj", "action_out_proj", "time_mlp_in", "time_mlp_out")
EXPERT_EXTRA_LINEARS = MODEL_ROOT + ("paligemma_with_expert.gemma_expert.model.norm.dense",)
SCOPES = {"V": (V_PREFIX, 27), "L": (L_PREFIX, 18), "E": (E_PREFIX, 18)}
MODULES = ("V", "L", "E", "VL", "VE", "LE", "VLE")
PACKED_FIELDS = ("packed", "scale", "a1", "a2", "trans_left", "trans_right")
DENSE = "float reconstruction (decoded nn.Linear)"
PACKED = "packed_all"
FUSED = "packed-fused"
FUSED_FORMAT = "pi05-liftquant-sm89-v1"
FUSED_COMPILED = "torch.compile:prefix+step:full-cudagraph"


def projection_names(modules):
    leaves = {"V": V_LEAVES, "L": GEMMA_LEAVES,
              "E": GEMMA_LEAVES + ("input_layernorm.dense", "post_attention_layernorm.dense")}
    names = set(EXPERT_EXTRA_LINEARS) if "E" in modules else set()
    for module in modules:
        prefix, count = SCOPES[module]
        names.update(f"{prefix}{i}.{leaf}" for i in range(count) for leaf in leaves[module])
    return names
