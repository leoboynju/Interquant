"""Validate a complete 2,000-episode LIBERO run and report its success rate."""

import csv
import json
import math
import os
import pathlib
import tempfile

import numpy as np

from interquant import runtime
from interquant.calibration.recipe import (
    RELEASE_VISION,
    check_block,
    check_expert_source,
    check_recipe,
    check_root_values,
    language_digests,
    root_batches,
    select_blocks,
)

SUITES = tuple(runtime.SUITE_MAX_STEPS)
TASKS, TRIALS, ACTION_HORIZON = 10, 50, runtime.ACTION_HORIZON
TARGET = len(SUITES) * TASKS * TRIALS
BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES = 20261201, 10_000
COMPILE_OBSERVATIONS = (0, 41)
COMPILE_TOLERANCE = .02


def complete_lines(path):
    """A truncated tail is reported separately and never counted."""
    with path.open("rb") as stream:
        lines = stream.readlines()
    return [json.loads(line) for line in lines if line.endswith(b"\n")], sum(
        not line.endswith(b"\n") for line in lines
    )


def check_record(record, where, strict_denoise=True):
    """Return protocol violations and the episode identity, if valid."""
    if not isinstance(record, dict):
        return [f"{where}: expected a JSON object"], None
    suite, task, trial = (record.get(key) for key in ("suite", "task_id", "trial_id"))
    if suite not in SUITES:
        return [f"{where}: unknown suite {suite!r}"], None
    if not (type(task) is int and 0 <= task < TASKS and type(trial) is int and 0 <= trial < TRIALS):
        return [f"{where}: invalid task/trial {task!r}/{trial!r}"], None

    bad = []
    seed, success = record.get("noise_seed"), record.get("success")
    if type(seed) is not int or seed != runtime.SEED + TRIALS * task + trial:
        bad.append(f"{where}: invalid noise seed {seed!r}")
    if type(success) is not bool:
        bad.append(f"{where}: success must be boolean")
    steps, calls, denoise = (record.get(key) for key in ("steps", "policy_calls", "denoise_calls"))
    termination = record.get("termination")
    limit = runtime.SUITE_MAX_STEPS[suite]
    if type(steps) is not int or not 1 <= steps <= limit:
        bad.append(f"{where}: invalid step count {steps!r}")
    elif type(calls) is not int or calls != (steps + runtime.REPLAN_STEPS - 1) // runtime.REPLAN_STEPS:
        bad.append(f"{where}: invalid planning call count {calls!r} for {steps} steps")
    elif (strict_denoise or denoise is not None) and (type(denoise) is not int or denoise != runtime.DENOISE_STEPS * calls):
        bad.append(f"{where}: expected {runtime.DENOISE_STEPS * calls} denoise calls, got {denoise!r}")
    if (termination not in ("success", "environment_done", "time_limit")
            or (termination == "success") != success
            or (termination == "time_limit" and steps != limit)):
        bad.append(f"{where}: inconsistent termination {termination!r}")
    return bad, (suite, task, trial)


def bootstrap(records):
    task_rates = np.array([
        [np.mean([records[suite, task, trial]["success"] for trial in range(TRIALS)]) for task in range(TASKS)]
        for suite in SUITES
    ])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.stack([
        rates[rng.integers(0, TASKS, (BOOTSTRAP_REPLICATES, TASKS))].mean(1)
        for rates in task_rates
    ]).mean(0) * 100
    return np.percentile(draws, [2.5, 97.5]).tolist()


def _check_config(config):
    expected = {
        "suites": list(SUITES), "tasks": TASKS, "trials": TRIALS,
        "seed": runtime.SEED, "denoising_steps": runtime.DENOISE_STEPS, "action_horizon": ACTION_HORIZON,
        "replan_steps": runtime.REPLAN_STEPS, "wait_steps": runtime.WAIT_STEPS,
    }
    problems = [f"run_config.json: {key} must be {value!r}" for key, value in expected.items()
                if config.get(key) != value]
    method, packed, backend = (config.get(key) for key in ("method", "packed", "execution_backend"))
    report = config.get("quant_report")
    if method not in ("FP", "InterQuant") or type(packed) is not bool:
        problems.append("run_config.json: invalid method or packed flag")
    fused = backend == runtime.FUSED_COMPILED
    if not fused and backend not in ("eager", "torch.compile:sample:reduce-overhead", "torch.compile:denoise:reduce-overhead"):
        problems.append("run_config.json: unrecognized execution backend")
    if (packed or fused) and method != "InterQuant":
        problems.append("run_config.json: packed execution requires InterQuant")
    if method == "FP" and report != []:
        problems.append("run_config.json: FP must not have a quantization report")
    if method == "FP" and config.get("applied_layers"):
        problems.append("run_config.json: FP must not contain quantized projections")
    if method == "InterQuant" and not (
        isinstance(report, list) and len(report) == 1 and isinstance(report[0], dict)
        and all(report[0].get(key) for key in ("modules", "bits", "observations", "calibration_protocol", "backend"))
        and config.get("applied_layers")
    ):
        problems.append("run_config.json: incomplete InterQuant quantization metadata")
    if method == "InterQuant" and not problems:
        recipe = report[0]
        modules = recipe["modules"]
        layers = config["applied_layers"]
        check_recipe(recipe)
        if len(layers) != len(set(layers)) or set(layers) != runtime.projection_names(modules):
            problems.append("run_config.json: applied projections do not match the module scope")
        if recipe["backend"] == runtime.FUSED:
            valid = packed and modules == "VLE" and (backend == "eager" or fused)
        elif packed:
            valid = recipe["backend"] == runtime.PACKED and backend == "eager"
        else:
            valid = recipe["backend"] == runtime.DENSE and not fused
        if not valid:
            problems.append("run_config.json: inconsistent weight backend")
    return problems


def valid_comparison(check):
    if not isinstance(check, dict):
        return False
    errors = check.get("maxabs"), check.get("max_error_ratio")
    return (all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in errors)
            and check["max_error_ratio"] <= 1)


def _read_object(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _validate(root):
    config = _read_object(root / "run_config.json")
    problems = _check_config(config)
    records, suites = {}, {}
    summaries = 0
    eager = config.get("execution_backend") == "eager"
    if not eager and not problems:
        readiness = _read_object(root / "readiness.json")
        checks = readiness.get("checks")
        expected = [(index, runtime.DENOISE_STEPS) for index in COMPILE_OBSERVATIONS]
        if (readiness.get("execution_backend") != config.get("execution_backend")
                or readiness.get("atol") != COMPILE_TOLERANCE or readiness.get("rtol") != COMPILE_TOLERANCE
                or not isinstance(checks, list) or not all(valid_comparison(check) for check in checks)
                or [(check.get("observation"), check.get("eager_denoise_calls")) for check in checks] != expected):
            problems.append("readiness.json: expected both fixed-input comparisons at the recorded compile backend")
    for suite in SUITES:
        trials_file = root / suite / "trials.jsonl"
        summary_file = trials_file.with_name("summary.json")
        if trials_file.is_file():
            parsed, tail = complete_lines(trials_file)
            if tail:
                problems.append(f"{trials_file}: truncated final record")
        else:
            problems.append(f"{trials_file}: missing")
            parsed = []
        wins = 0
        for index, record in enumerate(parsed, 1):
            where = f"{trials_file}:{index}"
            bad, identity = check_record(record, where, strict_denoise=eager)
            problems.extend(bad)
            if identity is None:
                continue
            wins += record.get("success") is True
            if identity[0] != suite:
                problems.append(f"{where}: suite does not match its directory")
                continue
            if (record.get("method") != config.get("method") or record.get("packed") is not config.get("packed")
                    or record.get("execution_backend") != config.get("execution_backend")):
                problems.append(f"{where}: method or backend does not match run_config.json")
            if record.get("quant_report") != config.get("quant_report"):
                problems.append(f"{where}: quantization does not match run_config.json")
            if identity in records:
                problems.append(f"{where}: duplicate episode {identity}")
            else:
                records[identity] = record

        suites[suite] = {"completed": len(parsed), "successes": wins,
                         "percent": round(100 * wins / len(parsed), 1) if parsed else None}
        if summary_file.is_file():
            summary = _read_object(summary_file)
            summaries += 1
            expected = (suite, len(parsed), wins, wins / len(parsed) if parsed else None)
            if tuple(summary.get(key) for key in ("suite", "completed", "successes", "success_rate")) != expected:
                problems.append(f"{summary_file}: summary does not match trial records")
        else:
            problems.append(f"{summary_file}: missing")

    if len(records) != TARGET:
        problems.append(f"expected {TARGET} unique episodes, found {len(records)}")
    complete = not problems
    wins = sum(record.get("success") is True for record in records.values())
    return {
        "method": config.get("method"), "packed": config.get("packed"),
        "execution_backend": config.get("execution_backend"), "quant_report": config.get("quant_report"),
        "status": "complete" if complete else "incomplete", "target_episodes": TARGET,
        "episodes": len(records), "successes": wins,
        "success_percent": round(100 * wins / len(records), 2) if records else None,
        "suites": suites, "stratified_task_bootstrap_95_percent": bootstrap(records) if complete else None,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "denoising_steps": runtime.DENOISE_STEPS,
        "validation": {
            "full_episode_identity_coverage": len(records) == TARGET, "summary_files": summaries,
            "denoise_calls_verified": sum(r.get("denoise_calls") is not None for r in records.values()) if complete else None,
            "problems": problems,
        },
    }


def _write_result(out, result):
    """Publish a complete file atomically without replacing an existing result."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        temporary = pathlib.Path(staging) / out.name
        temporary.write_text(json.dumps(result, indent=1) + "\n")
        os.link(temporary, out)


def check_reference():
    """Recompute the archived counts without a checkpoint or simulator."""
    root = runtime.ROOT / "reference"
    with (root / "libero.csv").open() as f:
        table = list(csv.DictReader(f))
    policies = [row["policy"] for row in table]
    expected = {f"{scope}_{bits}bit" for scope in runtime.MODULES for bits in (2, 2.5, 3, 4)}
    if len(policies) != 29 or set(policies) != expected | {"FP"}:
        raise ValueError("Expected FP and 28 module/bit-width combinations")
    with (root / "outcomes.csv").open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["suite", "task_id", "trial_id", "noise_seed", *policies]:
            raise ValueError("Outcome columns do not match the summary")
        rows = list(reader)
    keys = [(r["suite"], int(r["task_id"]), int(r["trial_id"]), int(r["noise_seed"])) for r in rows]
    if keys != [(s, t, i, runtime.SEED + TRIALS*t + i) for s in SUITES for t in range(TASKS) for i in range(TRIALS)]:
        raise ValueError("Unexpected episode order, coverage or seed")
    for row, policy in zip(table, policies, strict=True):
        scope, bits = ("none", "BF16/FP32") if policy == "FP" else policy.removesuffix("bit").split("_")
        vision = RELEASE_VISION if "V" in scope else "n/a"
        if (row["modules"], row["bits"], row["vision_calibration"]) != (scope, bits, vision):
            raise ValueError(f"Reference protocol label mismatch for {policy}")
        outcomes = [int(r[policy]) for r in rows]
        if not set(outcomes) <= {0, 1}:
            raise ValueError(f"Invalid episode outcome for {policy}")
        counts = np.reshape(outcomes, (len(SUITES), -1)).sum(axis=1)
        np.testing.assert_equal(counts, [int(row[s + "_successes"]) for s in SUITES])
        np.testing.assert_equal([int(row["successes"]), int(row["episodes"]), float(row["success_percent"])],
                                [sum(outcomes), TARGET, 100 * sum(outcomes) / TARGET])
        print(f"{policy:12} {sum(outcomes):4}/{TARGET}  {row['success_percent']}%")


def self_check():
    """Check that the bootstrap and representative invalid episodes are handled."""
    for module in runtime.SCOPES:
        assert select_blocks(module, [1, 3, 5, 7], "0/2") == [1, 5]
        assert select_blocks(module, [1, 3, 5, 7], "1/2") == [3, 7]
        for blocks, shard in (([99], None), ([-1], None), (None, "2/2"), ([1], "0/2")):
            with np.testing.assert_raises(ValueError):
                select_blocks(module, blocks, shard)
    assert [root_batches(name, 320) for name in runtime.EXPERT_EXTRA_LINEARS] == [125, 125, 13, 13, 13]
    weight = np.zeros((32, 1024), dtype=np.float32)
    entry = dict.fromkeys((*runtime.PACKED_FIELDS, "bias"), np.ones(1, dtype=np.float32))
    check_root_values("action_out_proj", [32, 1024], weight, entry)
    for w, data in ((weight.T, entry), (weight, {**entry, "scale": np.array([np.nan])})):
        with np.testing.assert_raises(ValueError):
            check_root_values("action_out_proj", [32, 1024], w, data)
    for success, percent in ((True, 100.0), (False, 0.0)):
        records = {(suite, task, trial): {"success": success}
                   for suite in SUITES for task in range(TASKS) for trial in range(TRIALS)}
        np.testing.assert_equal(bootstrap(records), [percent, percent])
    good = {"suite": "libero_10", "task_id": 0, "trial_id": 0, "noise_seed": 7,
            "success": True, "steps": 8, "policy_calls": 2, "denoise_calls": 20, "termination": "success"}
    np.testing.assert_equal(check_record(good, "self-check"), ([], ("libero_10", 0, 0)))
    np.testing.assert_equal(check_record({**good, "denoise_calls": None}, "self-check", False)[0], [])
    for invalid in ({"noise_seed": 8}, {"trial_id": 50}, {"denoise_calls": None}, {"denoise_calls": 10},
                    {"policy_calls": 1}, {"termination": "time_limit"}, {"success": 1}):
        np.testing.assert_equal(bool(check_record({**good, **invalid}, "self-check")[0]), True)
    comparison = {"maxabs": 0.03, "max_error_ratio": 0.75}
    assert valid_comparison(comparison)
    for bad in ({"maxabs": None}, {"maxabs": float("nan")}, {"max_error_ratio": 1.01}):
        assert not valid_comparison({**comparison, **bad})
    vision = {"modules": "V", "bits": 2, "observations": 320, "calibration_protocol": "block-output-only",
              "vision_calibration": RELEASE_VISION}
    check_recipe(vision)
    stage = {"epochs": 2, "updates": 640}
    block = {**vision, "loss": "MSE", "views_per_observation": 1, "calls": 320, "stage1": stage, "stage2": stage}
    check_block(block, 320, 320, "V:0")
    for skipped in (None, {"epochs": 0, "updates": 0}):
        trial = {**block, "stage2": skipped}
        check_block(trial, 320, 320, "V:0", epochs=(2, 0))
        with np.testing.assert_raises(ValueError):
            check_block(trial, 320, 320, "V:0")
    layers = [{"k_proj": {"scale": np.ones(1, dtype=np.float32)}} for _ in range(3)]
    original = language_digests(layers)
    layers[1]["k_proj"]["scale"] *= 2
    changed = language_digests(layers)
    assert original[1] != changed[1] and original[2] != changed[2]
    check_expert_source({"language_sha256": original[0]}, changed[0], "E:0")
    for report in ({}, {"language_sha256": original[2]}):
        with np.testing.assert_raises(ValueError):
            check_expert_source(report, changed[2], "E:2")
    for bad in ({"views_per_observation": 2}, {"loss": "NMSE"}, {"vision_calibration": None}):
        with np.testing.assert_raises(ValueError):
            check_block({**block, **bad}, 320, 320, "V:0")
    released = {"modules": "VLE", "bits": 2, "observations": 320, "calibration_protocol": "kv-interaction-v1",
                "name": "InterQuant-Pi05-LIBERO-2bit-Packed-Fused",
                "format": runtime.FUSED_FORMAT, "backend": runtime.FUSED, "vision_calibration": RELEASE_VISION}
    check_recipe(released)
    local = {**vision, "modules": "VLE", "calibration_protocol": "kv-interaction-v1", "backend": runtime.FUSED}
    check_recipe(local)
    check_recipe({**local, "format": runtime.FUSED_FORMAT})
    with np.testing.assert_raises(ValueError):
        check_recipe({**local, "vision_calibration": "valid-camera-views-v1"})
    for bad in ({"calibration_protocol": "block-output-only"}, {"views_per_observation": 2},
                {"format": "pi05-liftquant-v1"}, {"backend": runtime.PACKED},
                {"vision_calibration": None}, {"observations": 80}, {"modules": "V"}, {"bits": 3}):
        with np.testing.assert_raises(ValueError):
            check_recipe({**released, **bad})
    print("self-check passed")


def add_arguments(parser):
    parser.add_argument("root", type=pathlib.Path, nargs="?", help="one LIBERO evaluation directory")
    parser.add_argument("--out", type=pathlib.Path, help="default: ROOT/final_result.json")
    parser.add_argument("--self-check", action="store_true", help="run the built-in CPU checks")
    parser.add_argument("--reference", action="store_true", help="verify the archived LIBERO matrix")


def run(args, parser):
    if args.self_check:
        self_check()
        return 0
    if args.reference:
        check_reference()
        return 0
    if args.root is None:
        parser.error("a run directory is required")
    out = args.out or args.root / "final_result.json"
    try:
        result = _validate(args.root)
        complete = result["status"] == "complete"
        if complete:
            _write_result(out, result)
    except (OSError, ValueError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({
        "out": str(out) if complete else None, "status": result["status"],
        "episodes": result["episodes"], "successes": result["successes"],
        "bootstrap_95_percent": result["stratified_task_bootstrap_95_percent"],
        "problems": result["validation"]["problems"][:20],
    }, indent=1))
    return 0 if complete else 1
