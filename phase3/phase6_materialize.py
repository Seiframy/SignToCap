"""Resume the staged Phase 6 recording batches and verify the locked selection."""
import argparse
import json
from pathlib import Path
import signal
from types import SimpleNamespace

from phase6_data import check_plan, extract, prepare, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("upstream", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    inputs = root / "inputs"
    selection = json.loads((inputs / "selection.json").read_text(encoding="utf-8"))
    manifests = {"train": [], "test": []}
    for batch in selection:
        dataset, name = batch["dataset"], batch["name"]
        ids = inputs / f"{name}.txt"
        output = root / "batches" / name
        manifest = output / "clips.jsonl"
        if not output.exists():
            print(f"Extracting {name} ({len(batch['ids'])} clips)", flush=True)
            extract(SimpleNamespace(annotations=inputs / f"how2sign_realigned_{dataset}.csv",
                                    ids=ids, output=output, dataset=dataset, videos=Path("-"),
                                    archive_url=None, official_archive=True, fps=24, transfer_mib=128,
                                    upstream=args.upstream, storage_root=root))
        if {row["id"] for row in rows(manifest)} != set(batch["ids"]):
            raise ValueError(f"Completed batch {name} does not match the staged selection")
        manifests[dataset].append(manifest)
    plan = root / "plan-v1"
    if not plan.exists():
        prepare(SimpleNamespace(train=manifests["train"][0], extra_train=manifests["train"][1:],
                                final=manifests["test"][0], extra_final=manifests["test"][1:],
                                train_csv=inputs / "how2sign_realigned_train.csv",
                                test_csv=inputs / "how2sign_realigned_test.csv", output=plan,
                                diagnostic=inputs / "audit" / "fresh.jsonl", seen=[inputs / "seen.jsonl"],
                                signers=None, seed=42, train_limit=128, validation_limit=16,
                                per_source=8, origin="fresh", storage_root=root))
    result = check_plan(plan, timings=True)
    for name in ("train", "validation", "final"):
        expected = set((inputs / f"{name}-ids.txt").read_text(encoding="ascii").split())
        if expected != {row["id"] for row in result[name]}:
            raise ValueError(f"Portable plan does not match the locked {name} IDs")
    print("Verified plan", {name: len(items) for name, items in result.items()}, flush=True)


if __name__ == "__main__":
    # Unwind temporary raw files when the guarded command reaches its deadline.
    def stop(_signal, _frame):
        raise SystemExit("Preparation deadline reached. Rerun the command to resume completed batches.")

    signal.signal(signal.SIGTERM, stop)
    main()
