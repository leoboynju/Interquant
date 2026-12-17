# Evaluate on LIBERO

From the repository root, activate the environment created by `setup.sh` and source `env.sh` in Bash:

```bash
source .venv/bin/activate
source ./env.sh
```

Rollouts use CUDA and EGL by default. They require OpenPI and its Python client, and the pinned LIBERO checkout with its official initial states and BDDL files. Use only trusted LIBERO assets and bundles: the initial-state files contain pickled NumPy arrays. The finalizer needs only Python and NumPy.

For a slow CPU check with system OSMesa installed, set `MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa CUDA_VISIBLE_DEVICES=''` in the command environment and add `--device cpu`. CPU supports eager FP and dense bundles. On multi-GPU systems, set `MUJOCO_EGL_DEVICE_ID` to the EGL device assigned to the run; EGL enumeration can differ from CUDA numbering.

Omit `--bundle` to evaluate the original, unquantized OpenPI π₀.₅ LIBERO checkpoint (FP). `--bundle` loads a standalone InterQuant bundle, including its normalization statistics and tokenizer. The default bundle path reconstructs the quantized weights into dense linear layers for execution. Set `BUNDLE` below to the directory produced by the bundle builder.

## Run one episode first

```bash
BUNDLE="$PI05_MODEL_ROOT/bundles/VLE_2bit"

python -m interquant evaluate --suite libero_spatial --tasks 1 --trials 1 \
  --out work/results/fp-smoke
python -m interquant evaluate --bundle "$BUNDLE" --suite libero_spatial --tasks 1 --trials 1 \
  --out work/results/interquant-smoke
```

Each command runs task 0 from official initial state 0. A smoke episode can end in failure; check that it produced one valid trial record and a matching summary. `--calib-check` also sends the first observation from `calibration/calib_320.npz` under the configured model store through `policy.infer` before the rollout.

`--compile` enables PyTorch compilation for FP or dense execution. It compiles action sampling by default, or only denoising with `--compile-target denoise`. It requires the calibration file and compares eager and compiled actions on observations 0 and 41 with fixed policy noise (`atol=rtol=0.02`). Both comparisons must pass before rollouts begin. `readiness.json` records the maximum absolute error and the largest elementwise ratio `abs(compiled - eager) / (0.02 + 0.02 * abs(eager))`. A ratio above one fails validation.

`--packed` selects the eager Triton packed backend for a supported bundle; it requires `--bundle` and cannot be combined with `--compile`. Smoke-test the backend you will use for the full run, and use a fresh `--out` for each method and backend. Interrupted runs leave partial logs in their output directory; a new invocation requires a new directory.

## Packed-fused inference

Use `--packed-fused` on an NVIDIA GPU with compute capability 8.9. Set `BUNDLE` to the [downloaded model](../README.md#run-a-released-policy) or the `-sm89` directory written by `python -m interquant build` for VLE. Both store the coefficients in SM89 lane order. The loader can also reorder a canonical VLE bundle in memory. The flags `--packed` and `--packed-fused` select different weight layouts and are mutually exclusive.

For an application, load the local directory once and reuse the policy:

```python
from interquant import bundle

policy = bundle.load_policy(bundle_directory, device="cuda:0", fused=True)
actions = policy.infer(observation)["actions"]  # (10, 7)
```

`observation` contains `observation/image` and `observation/wrist_image` (224 × 224 RGB uint8), `observation/state` (8 values) and `prompt` (the task instruction). See [`interquant.evaluation.libero.observation`](../interquant/evaluation/libero.py) for the simulator conversion. The loader reads the tokenizer and normalization statistics from the bundle.

For `--compile`, first [prepare the calibration observations](INSTALL.md#prepare-the-calibration-data) for the two fixed-input checks. Leave `--compile-target` unset. All fused models batch the camera views, cache timestep conditioning, compile the prefix and denoising step, and capture the full sampling loop in a CUDA graph. The evaluator records `torch.compile:prefix+step:full-cudagraph` in `execution_backend`.

```bash
python -m interquant evaluate --bundle "$BUNDLE" --packed-fused --compile --calib-check \
  --tasks 10 --trials 50 --out "$PI05_MODEL_ROOT/results/fused-full"
python -m interquant finalize "$PI05_MODEL_ROOT/results/fused-full"
```

For a short compiled check, use `--suite libero_spatial --tasks 1 --trials 1` with a separate output directory. Only the complete run qualifies for finalization.

## Run and validate all 2,000 episodes

```bash
python -m interquant evaluate --tasks 10 --trials 50 --out work/results/fp
python -m interquant evaluate --bundle "$BUNDLE" --tasks 10 --trials 50 --out work/results/interquant

python -m interquant finalize work/results/fp
python -m interquant finalize work/results/interquant
```

Leave `--suite` and `--suites` unset for a formal run. The evaluator writes `run_config.json` at the run root and `trials.jsonl` and `summary.json` under each suite. The finalizer takes one full run directory and checks the run configuration, all 2,000 unique episode identities, each noise seed, the step and planning counts, the eager denoising counts, and the suite summaries. A partial run, duplicate identity, or truncated JSONL record fails validation. A valid run produces `final_result.json`, with per-suite and overall success rates and the confidence interval. Use `--out` on the finalizer to choose a different result file; it will not replace an existing file.

```bash
python -m interquant finalize --self-check
python -m interquant finalize --reference
```

## Rollout protocol

| Setting | Value |
| --- | --- |
| Suite order | `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` |
| Episodes | 10 tasks × 50 official initial states × 4 suites |
| Simulation and policy seeds | Environment seed 7; policy noise seed `7 + 50 * task_id + trial_id` with zero-based IDs |
| Observation | Agent and wrist cameras rendered at 256 × 256, rotated 180°, padded/resized to 224 × 224; end-effector pose and gripper position; task instruction |
| Actions | 10-step settling period with the LIBERO dummy action, then 10 denoising steps per policy call; predict 10 actions and execute up to 5 before replanning |
| Rollout limits after settling | 220, 280, 300 and 520 steps, respectively; stop early on success or when the environment is done |
| Success | LIBERO's `env.check_success()` reports completion |

The 95% confidence interval is a stratified task-cluster bootstrap: sample 10 tasks with replacement within each suite and keep all 50 outcomes for each sampled task. Average the resampled suite rates, then take the 2.5th and 97.5th percentiles across 10,000 replicates (NumPy RNG seed `20261201`).
