"""Resume the staged Phase 6 recording batches and verify the locked selection."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from phase6_data import PoseExtractor, annotations, check_plan, extract, prepare, rows, validate_track
from phase6_storage import BUFFER, reserve


def cached_extractor(upstream, device, profile):
    if device == "cpu":
        print(json.dumps(dict(pose_provider="CPUExecutionProvider")), flush=True)
        return PoseExtractor(upstream, ort_threads=2, cache_only=True)
    import torch  # Load the same CUDA libraries used by the live worker before ORT.

    target = upstream.parent / "cache/ort-cuda-1.20.2-py312"
    if torch.cuda.device_count() != 1 or not (target / ".verified-1.20.2").is_file():
        raise RuntimeError("CUDA pose needs one GPU and the existing verified ORT 1.20.2 cache. Check guarded attachment.")
    sys.path.insert(0, str(target))
    import onnxruntime as ort

    if (ort.__version__ != "1.20.2" or not Path(ort.__file__).resolve().is_relative_to(target.resolve())
            or "CUDAExecutionProvider" not in ort.get_available_providers()):
        raise RuntimeError("The verified ORT cache did not provide CUDAExecutionProvider")
    return PoseExtractor(upstream, device="cuda", profile_prefix=profile, cache_only=True)


def verify_batch(output, expected, dataset, labels):
    records = rows(output / "clips.jsonl")
    if len(records) != len(expected) or {row["id"] for row in records} != set(expected):
        raise ValueError(f"Completed batch {output.name} does not match the staged selection")
    for row in records:
        clip = row["id"]
        label = labels[clip]
        if (row["pose"] != f"{clip}.npz" or row["dataset_split"] != dataset or row["origin"] != "fresh"
                or (row["start"], row["end"], row["reference"]) != (label["start"], label["end"], label["reference"])):
            raise ValueError(f"Completed clip {clip} disagrees with its official annotation")
        sampling = row.get("sampling")
        if sampling is not None:
            fps = sampling["source_fps"]
            if (sampling["source_first_frame"], sampling["source_end_frame"]) != (
                    math.floor(label["start"] * 1000 * fps / 1000),
                    math.ceil(label["end"] * 1000 * fps / 1000)):
                raise ValueError(f"Completed clip {clip} disagrees with its official source frame bounds")
        validate_track(output / row["pose"], label["end"] - label["start"], "fresh", sampling)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--pose-device", choices=("cuda", "cpu"), default="cuda",
                        help="CUDA requires the existing verified worker cache; CPU is explicit")
    args = parser.parse_args()
    root = args.root.resolve()
    reserve(root / "profile", BUFFER, root)
    with TemporaryDirectory(prefix="pose-profile-", dir=root) as temp:
        materialize(root, args.upstream.resolve(), args.pose_device, Path(temp) / "ort")


def materialize(root, upstream, device, profile):
    inputs = root / "inputs"
    selection = json.loads((inputs / "selection.json").read_text(encoding="utf-8"))
    manifests = {"train": [], "test": []}
    labels = {dataset: annotations(inputs / f"how2sign_realigned_{dataset}.csv", dataset)
              for dataset in manifests}
    extractor = None
    for batch in selection:
        dataset, name = batch["dataset"], batch["name"]
        ids = inputs / f"{name}.txt"
        output = root / "batches" / name
        manifest = output / "clips.jsonl"
        if not output.exists():
            print(f"Extracting {name} ({len(batch['ids'])} clips)", flush=True)
            warm_cuda = device == "cuda" and extractor is None
            if extractor is None:
                extractor = cached_extractor(upstream, device, profile)
            extract(SimpleNamespace(annotations=inputs / f"how2sign_realigned_{dataset}.csv",
                                    ids=ids, output=output, dataset=dataset, videos=Path("-"),
                                    archive_url=None, official_archive=True, fps=24, transfer_mib=128,
                                    upstream=upstream, storage_root=root),
                    extractor=extractor, warm_cuda=warm_cuda)
        else:
            print(f"Checking existing batch {name}", flush=True)
        verify_batch(output, batch["ids"], dataset, labels[dataset])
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
