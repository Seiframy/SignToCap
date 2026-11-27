"""Prepare, check, train or evaluate a bounded SignToCap adapter experiment."""
import argparse
import json
import math
from pathlib import Path

from phase6_data import check_plan, extract, prepare
from phase6_storage import reserve


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    extract_cli = commands.add_parser("extract", help="Extract aligned fresh poses from authorized original videos")
    for field in ("annotations", "videos", "ids", "upstream", "output"):
        extract_cli.add_argument(field, type=Path)
    extract_cli.add_argument("--dataset", choices=("train", "test"), required=True)
    extract_cli.add_argument("--fps", type=int, choices=(6, 12, 24), default=24)
    extract_cli.add_argument("--archive-url", help="Authorized remote ZIP URL on a separately approved Pod")
    extract_cli.add_argument("--official-archive", action="store_true", help="Use the pinned official How2Sign ranges")
    extract_cli.add_argument("--archive-bytes", type=int)
    extract_cli.add_argument("--transfer-mib", type=int, default=512)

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
    plan_cli.add_argument("--extra-train", type=Path, action="append", default=[])
    plan_cli.add_argument("--extra-final", type=Path, action="append", default=[])

    storage_cli = commands.add_parser("storage", help="Check free bytes and the aggregate 2 GB workspace cap")
    storage_cli.add_argument("output", type=Path)
    storage_cli.add_argument("--reserve-bytes", type=int, default=0)
    for cmd in (extract_cli, plan_cli, storage_cli):
        cmd.add_argument("--storage-root", type=Path)

    check_cli = commands.add_parser("check")
    check_cli.add_argument("plan", type=Path)
    train_cli = commands.add_parser("train")
    eval_cli = commands.add_parser("evaluate")
    export_cli = commands.add_parser("export", help="Write only the best adapter weights and their identity")
    gpu_cli = commands.add_parser("gpu-check", help="Measure visible GPU VRAM and select a BF16 plan")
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
    for cmd in (train_cli, gpu_cli):
        cmd.add_argument("--batch-size", type=int, default=1)
        cmd.add_argument("--physical-batch-size", type=int)
        cmd.add_argument("--activation-checkpointing", choices=("auto", "on", "off"), default="auto")
    eval_cli.add_argument("output", type=Path)
    eval_cli.add_argument("--split", choices=("diagnostic", "final"), required=True)
    eval_cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for field in ("state", "output"):
        export_cli.add_argument(field, type=Path)
    for cmd in (train_cli, eval_cli, export_cli):
        cmd.add_argument("--storage-root", type=Path)

    args = cli.parse_args()
    if args.command == "extract":
        if bool(args.archive_url or args.official_archive) != (args.videos == Path("-")) or (
                args.archive_url and args.official_archive):
            cli.error("Use '-' as the video directory with exactly one archive option")
        extract(args)
    elif args.command == "storage":
        print(reserve(args.output, args.reserve_bytes, args.storage_root))
    elif args.command == "prepare":
        if min(args.train_limit, args.validation_limit, args.per_source) < 1:
            cli.error("Subset limits must be positive")
        prepare(args)
    elif args.command == "check":
        print({name: len(clips) for name, clips in check_plan(args.plan, timings=True).items()})
    elif args.command == "gpu-check":
        from phase6_gpu import preflight

        print(json.dumps(preflight(args.batch_size, args.physical_batch_size, args.activation_checkpointing)))
    elif args.command == "train":
        if (min(args.steps, args.accumulation, args.validate_every, args.patience, args.seconds) < 1
                or args.seconds > 450 or not math.isfinite(args.lr) or not 0 < args.lr <= .01
                or not 0 <= args.noise <= .05 or not 0 <= args.missing <= .3 or args.seed < 0):
            cli.error("Invalid training schedule, augmentation or session budget")
        from phase6_train import train

        import torch

        try:
            train(args)
        except torch.cuda.OutOfMemoryError:
            status = "The last completed checkpoint can be resumed." if args.state.is_file() else "No update was saved."
            cli.exit(3, "CUDA ran out of memory. " + status +
                     " Try --physical-batch-size 1 --activation-checkpointing on, or more free VRAM.\n")
    elif args.command == "evaluate":
        from phase6_train import evaluate

        import torch

        try:
            evaluate(args)
        except torch.cuda.OutOfMemoryError:
            cli.exit(3, "CUDA ran out of memory during evaluation. Use a device with more free VRAM or --device cpu.\n")
    else:
        from phase6_train import export_adapter

        export_adapter(args)


if __name__ == "__main__":
    main()
