"""Prepare, check, train or evaluate a bounded SignToCap adapter experiment."""
import argparse
import math
from pathlib import Path

from phase6_data import check_plan, extract, prepare


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    extract_cli = commands.add_parser("extract", help="Extract aligned fresh poses from authorized original videos")
    for field in ("annotations", "videos", "ids", "upstream", "output"):
        extract_cli.add_argument(field, type=Path)
    extract_cli.add_argument("--dataset", choices=("train", "test"), required=True)
    extract_cli.add_argument("--fps", type=int, choices=(6, 12, 24), default=24)

    plan_cli = commands.add_parser("prepare", help="Build an immutable, portable data plan")
    for field in ("train", "train_csv", "diagnostic", "final", "test_csv", "output"):
        plan_cli.add_argument(field, type=Path)
    plan_cli.add_argument("--seen", type=Path, nargs="+", required=True)
    plan_cli.add_argument("--signers", type=Path)
    plan_cli.add_argument("--origin", choices=("fresh", "publisher"), default="fresh")
    plan_cli.add_argument("--train-limit", type=int, default=128)
    plan_cli.add_argument("--validation-limit", type=int, default=16)
    plan_cli.add_argument("--per-source", type=int, default=8)
    plan_cli.add_argument("--seed", type=int, default=42)

    check_cli = commands.add_parser("check")
    check_cli.add_argument("plan", type=Path)
    train_cli = commands.add_parser("train")
    eval_cli = commands.add_parser("evaluate")
    for cmd in (train_cli, eval_cli):
        for field in ("work", "plan", "state"):
            cmd.add_argument(field, type=Path)
    train_cli.add_argument("--method", choices=("projection", "lora"), default="lora")
    train_cli.add_argument("--steps", type=int, default=32)
    train_cli.add_argument("--accumulation", type=int, default=4)
    train_cli.add_argument("--validate-every", type=int, default=4)
    train_cli.add_argument("--patience", type=int, default=3)
    train_cli.add_argument("--seconds", type=int, default=420)
    train_cli.add_argument("--lr", type=float, default=1e-4)
    train_cli.add_argument("--noise", type=float, default=0.)
    train_cli.add_argument("--missing", type=float, default=0.)
    train_cli.add_argument("--seed", type=int, default=42)
    train_cli.add_argument("--resume", action="store_true")
    eval_cli.add_argument("output", type=Path)
    eval_cli.add_argument("--split", choices=("diagnostic", "final"), required=True)
    eval_cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")

    args = cli.parse_args()
    if args.command == "extract":
        extract(args)
    elif args.command == "prepare":
        if min(args.train_limit, args.validation_limit, args.per_source) < 1:
            cli.error("Subset limits must be positive")
        prepare(args)
    elif args.command == "check":
        print({name: len(clips) for name, clips in check_plan(args.plan, timings=True).items()})
    elif args.command == "train":
        if (min(args.steps, args.accumulation, args.validate_every, args.patience, args.seconds) < 1
                or args.seconds > 450 or not math.isfinite(args.lr) or not 0 < args.lr <= .01
                or not 0 <= args.noise <= .05 or not 0 <= args.missing <= .3 or args.seed < 0):
            cli.error("Invalid training schedule, augmentation or session budget")
        from phase6_train import train

        train(args)
    else:
        from phase6_train import evaluate

        evaluate(args)


if __name__ == "__main__":
    main()
