"""Command-line interface for InterQuant on π₀.₅ LIBERO."""

import argparse
import subprocess
import sys
from pathlib import Path

from interquant import runtime
from interquant.calibration import recipe
from interquant.evaluation import libero, results

BITS = (2, 2.5, 3, 4)
CHECK_BLOCKS = ["V:0", "V:13", "V:26", "L:0", "L:9", "L:17", "E:0", "E:9", "E:17"]
CHECK_OBS = 4


def calibration_arguments(parser):
    parser.add_argument("--bits", dest="pipeline_bits", type=float, choices=BITS, help="run all calibration stages")
    stages = parser.add_subparsers(dest="stage", title="individual stages", help="run a single stage instead")
    stages.add_parser("capture").add_argument("--obs", type=int, default=recipe.OBSERVATIONS)
    root = stages.add_parser("capture-root")
    root.add_argument("--obs", type=int, default=recipe.OBSERVATIONS)
    check = stages.add_parser("check")
    check.add_argument("--blocks", nargs="+", default=CHECK_BLOCKS)
    check.add_argument("--obs", type=int, default=CHECK_OBS)
    vision = stages.add_parser("vision")
    vision.set_defaults(module="V")
    vision.add_argument("--out", type=Path, default=runtime.ARTIFACTS)
    vision.add_argument("--blocks", type=int, nargs="+")
    vision.add_argument("--shard")
    for name, module in (("language", "L"), ("prefix", None), ("expert", "E")):
        stage = stages.add_parser(name)
        stage.set_defaults(module=module)
        stage.add_argument("--bits", type=float, choices=BITS, required=True)
        stage.add_argument("--obs", type=int, default=recipe.OBSERVATIONS)
        stage.add_argument("--out", type=Path, default=runtime.KV_ARTIFACTS)
        if module:
            stage.add_argument("--blocks", type=int, nargs="+")
            stage.add_argument("--shard")
    projections = stages.add_parser("projections")
    for stage in (root, projections):
        stage.add_argument("--linears", nargs="+", choices=runtime.EXPERT_EXTRA_LINEARS, default=runtime.EXPERT_EXTRA_LINEARS)
    for stage in (vision, projections):
        stage.add_argument("--bits", type=float, choices=BITS, required=True)
        stage.add_argument("--obs", type=int, default=0)
        stage.add_argument("--epochs1", type=int, default=2)
        stage.add_argument("--epochs2", type=int, default=2)
        stage.add_argument("--force", action="store_true")


def calibrate(args, parser):
    if (args.stage is None) == (args.pipeline_bits is None):
        parser.error("use --bits for the full run, or specify a stage followed by its options")
    if args.stage in ("vision", "projections") and min(args.epochs1, args.epochs2) < 0:
        parser.error("--epochs1 and --epochs2 must be non-negative")
    if args.stage in ("vision", "language", "expert"):
        try:
            args.blocks = recipe.select_blocks(args.module, args.blocks, args.shard)
        except ValueError as error:
            parser.error(str(error))
    if args.stage == "check":
        for spec in args.blocks:
            module, _, index = spec.partition(":")
            if module not in runtime.SCOPES or not index.isdecimal() or int(index) >= runtime.SCOPES[module][1]:
                parser.error(f"invalid replay block: {spec}")
    if args.stage in ("capture-root", "projections") and len(set(args.linears)) != len(args.linears):
        parser.error("--linears must be distinct")
    from interquant.calibration import capture, interaction

    if args.stage:
        run = {"capture": capture.cmd_capture, "capture-root": capture.cmd_capture_root,
               "check": capture.cmd_check, "vision": capture.cmd_calibrate, "language": interaction.run,
               "prefix": interaction.capture_prefix, "expert": interaction.run, "projections": capture.cmd_run_root}
        return run[args.stage](args)

    # Separate processes release each stage's GPU model and hooks before loading the next.
    command = [sys.executable, "-m", "interquant", "calibrate"]
    if not (capture.CAP / "manifest.json").exists():
        subprocess.run([*command, "capture"], check=True)
    capture.vision_info(recipe.OBSERVATIONS)
    if not all(capture.root_complete(capture.read_root(j)) for j in range(recipe.OBSERVATIONS)):
        subprocess.run([*command, "capture-root"], check=True)
    if not capture.replay_check_complete(CHECK_BLOCKS, CHECK_OBS):
        subprocess.run([*command, "check"], check=True)
    for stage in ("vision", "language", "prefix", "expert", "projections"):
        if stage == "prefix" and not interaction.missing_prefixes(
                runtime.KV_ARTIFACTS, args.pipeline_bits, recipe.OBSERVATIONS):
            continue
        subprocess.run([*command, stage, "--bits", f"{args.pipeline_bits:g}"], check=True)


def main():
    parser = argparse.ArgumentParser(prog="python -m interquant", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="sample the 320 LIBERO calibration observations")
    prepare.add_argument("--out", type=Path, default=runtime.CALIB)
    train = commands.add_parser("calibrate", help="fit InterQuant weights, reusing completed blocks")
    calibration_arguments(train)
    export = commands.add_parser("build", help="export a standalone policy and the SM89 layout for VLE")
    export.add_argument("--modules", choices=runtime.MODULES, default="VLE")
    export.add_argument("--bits", type=float, required=True, choices=BITS)
    export.add_argument("--artifacts", type=Path, default=runtime.ARTIFACTS)
    export.add_argument("--kv-artifacts", type=Path, default=runtime.KV_ARTIFACTS)
    export.add_argument("--out", type=Path, required=True, help="VLE also writes <out>-sm89")
    evaluation = commands.add_parser("evaluate", help="run closed-loop LIBERO episodes")
    libero.add_arguments(evaluation)
    finalize = commands.add_parser("finalize", help="validate a full run or check reference results")
    results.add_arguments(finalize)
    args = parser.parse_args()
    if args.command == "prepare":
        recipe.prepare(args.out)
    elif args.command == "calibrate":
        calibrate(args, train)
    elif args.command == "build":
        import torch

        from interquant import bundle

        torch.set_num_threads(8)
        bundle.build(args.modules, args.bits, args.out, args.artifacts, args.kv_artifacts)
    elif args.command == "evaluate":
        libero.run(args, evaluation)
    else:
        return results.run(args, finalize)


if __name__ == "__main__":
    raise SystemExit(main())
