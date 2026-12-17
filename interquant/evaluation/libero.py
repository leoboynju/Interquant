"""Evaluate FP or a standalone InterQuant bundle on LIBERO.

Adapted from Physical Intelligence's OpenPI examples/libero/main.py at 215abfb
(Apache-2.0). Uses local policies, fixed per-episode noise seeds and JSONL records.
"""

import collections
import json
import pathlib
import time

import numpy as np

from interquant import runtime
from interquant.evaluation import results as fr

MAX_STEPS = runtime.SUITE_MAX_STEPS
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def observation(obs, prompt):
    from openpi_client import image_tools

    images = [
        image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs[key][::-1, ::-1]), 224, 224))
        for key in ("agentview_image", "robot0_eye_in_hand_image")
    ]
    state = np.concatenate((obs["robot0_eef_pos"], _quat2axisangle(obs["robot0_eef_quat"].copy()),
                            obs["robot0_gripper_qpos"]))
    return {
        "observation/image": images[0], "observation/wrist_image": images[1],
        "observation/state": state, "prompt": prompt,
    }


def _quat2axisangle(quat):
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    w = quat[3]
    den = np.sqrt(1.0 - w * w)
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * np.arccos(w)) / den


class DenoiseCounter:
    """Count calls to the eager model's denoising step."""

    def __init__(self, model):
        self.calls = 0
        self._inner = model.denoise_step
        model.denoise_step = self._wrapped

    def _wrapped(self, *args, **kwargs):
        self.calls += 1
        return self._inner(*args, **kwargs)

    def take(self):
        n, self.calls = self.calls, 0
        return n


def _checked_actions(result):
    actions = np.asarray(result["actions"])
    if actions.shape != (fr.ACTION_HORIZON, 7) or not np.isfinite(actions).all():
        raise ValueError(f"expected a finite {fr.ACTION_HORIZON}x7 action chunk, got shape {actions.shape}")
    return actions


def rollout(env, policy, obs, prompt, max_steps):
    plan = collections.deque()
    calls = []
    steps = 0
    done = success = False
    for _ in range(max_steps):
        if not plan:
            start = time.monotonic()
            result = policy.infer(observation(obs, prompt))
            calls.append(time.monotonic() - start)
            plan.extend(_checked_actions(result)[:runtime.REPLAN_STEPS])
        obs, _, done, _ = env.step(plan.popleft().tolist())
        steps += 1
        success = bool(env.check_success())
        if done or success:
            break
    return {
        "success": success, "steps": steps, "policy_calls": len(calls),
        "mean_infer_ms": float(np.mean(calls) * 1000) if calls else None,
        "termination": "success" if success else ("environment_done" if done else "time_limit"),
    }


def _get_libero_env(task, resolution, seed):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=resolution, camera_widths=resolution)
    env.seed(seed)
    return env, task.language


def _calib_observations(indices):
    with np.load(runtime.CALIB) as data:
        images, wrists, states, metas = (data[key][indices] for key in ("image", "wrist_image", "state", "meta"))
    observations = []
    for image, wrist, state, item in zip(images, wrists, states, metas):
        meta = json.loads(item)
        observations.append((meta, {
            "observation/image": image, "observation/wrist_image": wrist,
            "observation/state": state.astype(np.float64), "prompt": meta["task"],
        }))
    return observations


def calib_check(policy, counter, out):
    """Exercise policy.infer on the first calibration observation."""
    import torch

    (meta, obs), = _calib_observations([0])
    torch.manual_seed(runtime.SEED)
    if counter is not None:
        counter.take()
    with torch.inference_mode():
        result = policy.infer(obs)
    actions = _checked_actions(result)
    denoise_calls = counter.take() if counter is not None else None
    if counter is not None and denoise_calls != runtime.DENOISE_STEPS:
        raise ValueError(f"expected {runtime.DENOISE_STEPS} denoising steps, got {denoise_calls}")
    record = {
        "calib_observation": meta, "denoise_calls": denoise_calls, "action_shape": list(actions.shape),
        "actions_finite": True, "infer_ms": result["policy_timing"]["infer_ms"],
    }
    (out / "calib_smoke.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record), flush=True)
    return record


def _compile_policy(policy, target, out):
    import torch

    from interquant.inference.compile import optimize

    fixed = _calib_observations(list(fr.COMPILE_OBSERVATIONS))
    shape = (1, fr.ACTION_HORIZON, policy._model.config.action_dim)
    noises = [np.random.RandomState(1000 + index).standard_normal(shape).astype(np.float32)
              for index in fr.COMPILE_OBSERVATIONS]
    counter = DenoiseCounter(policy._model)
    eager_actions = []
    try:
        with torch.inference_mode():
            for (_, obs), noise in zip(fixed, noises):
                eager_actions.append(_checked_actions(policy.infer(obs, noise=noise)))
                count = counter.take()
                if count != runtime.DENOISE_STEPS:
                    raise ValueError(f"expected {runtime.DENOISE_STEPS} eager denoising steps, got {count}")
    finally:
        policy._model.denoise_step = counter._inner

    compiled = optimize(policy, target=target)
    checks = []
    with torch.inference_mode():
        for index, (_, obs), noise, eager in zip(fr.COMPILE_OBSERVATIONS, fixed, noises, eager_actions):
            actions = _checked_actions(compiled.infer(obs, noise=noise))
            np.testing.assert_allclose(actions, eager, atol=fr.COMPILE_TOLERANCE, rtol=fr.COMPILE_TOLERANCE,
                                       err_msg=f"compiled {target} differs on observation {index}")
            error = np.abs(actions - eager)
            limit = fr.COMPILE_TOLERANCE + fr.COMPILE_TOLERANCE * np.abs(eager)
            checks.append({"observation": index, "maxabs": float(error.max()),
                           "max_error_ratio": float((error / limit).max()),
                           "eager_denoise_calls": runtime.DENOISE_STEPS})
    record = {"execution_backend": compiled._execution_backend, "atol": fr.COMPILE_TOLERANCE,
              "rtol": fr.COMPILE_TOLERANCE, "checks": checks}
    (out / "readiness.json").write_text(json.dumps(record, indent=1) + "\n")
    return compiled


def add_arguments(parser):
    parser.add_argument("--suite", choices=fr.SUITES, help="single suite (overrides --suites)")
    parser.add_argument("--suites", default=",".join(fr.SUITES), help="comma-separated suite names")
    parser.add_argument("--tasks", type=int, default=1, help="number of tasks per suite (formal: 10)")
    parser.add_argument("--trials", type=int, default=1, help="number of initial states per task (formal: 50)")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="new output directory")
    parser.add_argument("--bundle", type=pathlib.Path, help="standalone InterQuant bundle; omit for FP")
    parser.add_argument("--device", choices=("cuda:0", "cpu"), default="cuda:0", help="CPU supports eager dense inference only")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--packed", action="store_true", help="use eager Triton packed execution (requires --bundle)")
    weights.add_argument("--packed-fused", action="store_true", help="use SM89 fused projections for a VLE bundle")
    parser.add_argument("--calib-check", action="store_true", help="also run one calibration observation before rollouts")
    parser.add_argument("--compile", action="store_true", help="compile inference while preserving eager noise sampling")
    parser.add_argument("--compile-target", choices=("sample", "denoise"), help="dense compilation target (default: sample)")


def run(args, parser):
    suites = [args.suite] if args.suite else args.suites.split(",")
    if set(suites) - MAX_STEPS.keys() or len(suites) != len(set(suites)):
        parser.error("--suites must contain unique, supported suite names")
    if not 1 <= args.tasks <= fr.TASKS or not 1 <= args.trials <= fr.TRIALS:
        parser.error(f"--tasks must be in 1..{fr.TASKS} and --trials in 1..{fr.TRIALS}")
    packed = args.packed or args.packed_fused
    if packed and args.bundle is None:
        parser.error("packed execution requires --bundle")
    if args.packed and args.compile:
        parser.error("--packed is eager only")
    if args.compile_target and (not args.compile or packed):
        parser.error("--compile-target requires --compile with FP or dense reconstruction")
    if args.device == "cpu" and (packed or args.compile):
        parser.error("packed execution and --compile require CUDA")
    if args.out.exists():
        parser.error(f"output directory already exists: {args.out}")
    if args.bundle is not None and not args.bundle.is_dir():
        parser.error(f"bundle is not a directory: {args.bundle}")
    if (args.calib_check or args.compile) and not runtime.CALIB.is_file():
        parser.error(f"calibration file not found: {runtime.CALIB}")
    args.out.mkdir(parents=True, exist_ok=False)

    import torch
    from libero.libero import benchmark, get_libero_path

    np.random.seed(runtime.SEED)
    torch.manual_seed(runtime.SEED)

    started_load = time.monotonic()
    method = "InterQuant" if args.bundle is not None else "FP"
    quant_report, applied = [], []
    if args.bundle is None:
        policy = runtime.load_policy(device=args.device)
    else:
        from interquant import bundle

        args.bundle = args.bundle.resolve()
        policy = bundle.load_policy(args.bundle, device=args.device, packed=args.packed, fused=args.packed_fused)
        applied = list(policy._quantization["quantized"])
        quant_report.append(policy._quant_report)

    load_seconds = getattr(policy, "_load_seconds", time.monotonic() - started_load)
    if args.compile:
        target = "fused" if args.packed_fused else args.compile_target or "sample"
        policy = _compile_policy(policy, target, args.out)
    backend = policy._execution_backend if args.compile else "eager"
    counter = DenoiseCounter(policy._model) if backend == "eager" else None
    identity = runtime.identity(args.bundle)
    identity.update({
        "method": method, "packed": packed, "suites": suites, "tasks": args.tasks, "trials": args.trials,
        "quant_report": quant_report, "applied_layers": applied,
        "device": args.device, "devices": runtime.device_report(), "load_seconds": load_seconds, "execution_backend": backend,
    })
    (args.out / "run_config.json").write_text(json.dumps(identity, indent=1) + "\n")
    if args.calib_check:
        calib_check(policy, counter, args.out)

    for suite_name in suites:
        out = args.out / suite_name
        out.mkdir()
        suite = benchmark.get_benchmark_dict()[suite_name]()
        successes = 0
        for task_id in range(args.tasks):
            task = suite.get_task(task_id)
            init_file = pathlib.Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
            # The official LIBERO files contain pickled NumPy arrays. Use only the trusted benchmark assets.
            initial_states = torch.load(init_file, weights_only=False)
            if len(initial_states) < args.trials:
                raise ValueError(f"{init_file}: expected at least {args.trials} initial states, got {len(initial_states)}")
            env, prompt = _get_libero_env(task, 256, runtime.SEED)
            try:
                with (out / "trials.jsonl").open("a", buffering=1) as trials_file:
                    for trial_id in range(args.trials):
                        env.reset()
                        noise_seed = runtime.SEED + fr.TRIALS * task_id + trial_id
                        torch.manual_seed(noise_seed)
                        obs = env.set_init_state(initial_states[trial_id])
                        for _ in range(runtime.WAIT_STEPS):
                            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                        started = time.monotonic()
                        with torch.inference_mode():
                            result = rollout(env, policy, obs, prompt, MAX_STEPS[suite_name])
                        record = {
                            "suite": suite_name, "task_id": task_id, "task_name": task.name, "instruction": prompt,
                            "trial_id": trial_id, "noise_seed": noise_seed, "method": method, "packed": packed,
                            "execution_backend": backend, "quant_report": quant_report, **result,
                            "denoise_calls": counter.take() if counter is not None else None,
                            "elapsed_seconds": time.monotonic() - started,
                        }
                        problems, _ = fr.check_record(record, f"{suite_name}/{task_id}/{trial_id}", counter is not None)
                        if problems:
                            raise ValueError("; ".join(problems))
                        successes += result["success"]
                        line = json.dumps(record)
                        trials_file.write(line + "\n")
                        print(line, flush=True)
            finally:
                env.close()
        completed = args.tasks * args.trials
        summary = {"suite": suite_name, "completed": completed, "successes": successes,
                   "success_rate": successes / completed}
        (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        print(json.dumps(summary), flush=True)
