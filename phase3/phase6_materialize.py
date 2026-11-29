"""Resume the staged Phase 6 recording batches and verify the locked selection."""
import argparse
import json
import math
from pathlib import Path
import signal
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import BadZipFile

from phase6_data import (PoseExtractor, annotations, check_plan, clip_video, digest, extract_clip,
                         locked_ids, prepare, rows, validate_track, write_rows)
from phase6_storage import BUFFER, TRACK_RESERVE, archive_reader, fetch_member, members_for, reserve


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
        verify_clip(output, row, dataset, labels[row["id"]])


def verify_clip(output, row, dataset, label):
    clip = row["id"]
    checkpoint = f"verified/{clip}/{clip}.npz"
    if (row["pose"] not in {f"{clip}.npz", checkpoint} or row["dataset_split"] != dataset or row["origin"] != "fresh"
            or (row["start"], row["end"], row["reference"]) != (label["start"], label["end"], label["reference"])):
        raise ValueError(f"Completed clip {clip} disagrees with its official annotation")
    sampling = row.get("sampling")
    path = output / row["pose"]
    if row["pose"] == checkpoint and (sampling is None or digest(path) != row.get("sha256")):
        raise ValueError(f"Completed clip {clip} is missing or fails its checkpoint proof")
    if sampling is not None:
        fps = sampling["source_fps"]
        if (sampling["source_first_frame"], sampling["source_end_frame"]) != (
                math.floor(label["start"] * 1000 * fps / 1000),
                math.ceil(label["end"] * 1000 * fps / 1000)):
            raise ValueError(f"Completed clip {clip} disagrees with its official source frame bounds")
    validate_track(path, label["end"] - label["start"], "fresh", sampling)


def resume_batch(output, ids, dataset, labels, extract_one, report, unavailable=()):
    records = []
    for clip in ids:
        if clip in unavailable:
            continue
        target = output / "verified" / clip
        if target.exists():
            try:
                row = json.loads((target / "record.json").read_text(encoding="utf-8"))
                if row["id"] != clip or row["pose"] != f"verified/{clip}/{clip}.npz":
                    raise ValueError(f"Unexpected clip identity in checkpoint {target.name}")
                verify_clip(output, row, dataset, labels[clip])
            except (OSError, BadZipFile, ValueError, KeyError) as error:
                report(clip, error)
                continue
            records.append(row)
            continue
        with TemporaryDirectory(prefix="pending-", dir=output) as directory:
            staged = Path(directory) / "clip"
            staged.mkdir()
            pose = staged / f"{clip}.npz"
            try:
                row = extract_one(clip, pose)
            except (OSError, ValueError) as error:
                report(clip, error)
                continue
            row.update(pose=f"verified/{clip}/{pose.name}", sha256=digest(pose))
            (staged / "record.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            staged.rename(target)
            records.append(row)
    if len(records) == len(ids):
        pending = output / "clips.jsonl.partial"
        write_rows(pending, records)
        pending.replace(output / "clips.jsonl")
    return len(records)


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
    bounds_manifest = inputs / "archive-bounds.json"
    archive_bounds = json.loads(bounds_manifest.read_text(encoding="utf-8")) if bounds_manifest.exists() else {}
    extractor = None
    verified_cuda = False
    errors = []
    failure_log = root / "materialization-failures.jsonl"
    reserve(failure_log, BUFFER, root)

    def report(clip, error):
        row = dict(id=clip, error=str(error)[:1000])
        errors.append(row)
        with failure_log.open("a", encoding="utf-8") as log:
            log.write(json.dumps(row) + "\n")
        print(json.dumps(row), file=sys.stderr, flush=True)

    def warm(frame):
        nonlocal verified_cuda
        if device == "cuda" and not verified_cuda:
            extractor.extract(frame)
            print(json.dumps(dict(pose_provider="CUDAExecutionProvider", operators=extractor.cuda_operators())), flush=True)
            verified_cuda = True

    for batch in selection:
        dataset, name = batch["dataset"], batch["name"]
        ids = (inputs / f"{name}.txt").read_text(encoding="ascii").split()
        if ids != batch["ids"] or len(ids) != len(set(ids)):
            raise ValueError(f"Selection changed for {name}")
        output = root / "batches" / name
        manifest = output / "clips.jsonl"
        unavailable = set()
        for clip in ids:
            bounds = archive_bounds.get(clip)
            label = labels[dataset][clip]
            if bounds and (bounds["video"] == clip_video(clip, label)
                           and label["end"] > bounds["frames"] / bounds["fps"] + 1 / bounds["fps"]):
                unavailable.add(clip)
                report(clip, f"Official crop ends at {label['end']:.2f}s, beyond the archive's "
                             f"{bounds['frames'] / bounds['fps']:.3f}s video stream")
        if manifest.is_file():
            print(f"Checking existing batch {name}", flush=True)
        else:
            (output / "verified").mkdir(parents=True, exist_ok=True)
            missing = [clip for clip in ids if clip not in unavailable and not (output / "verified" / clip).exists()]
            source_names = {clip_video(clip, labels[dataset][clip]) for clip in ids}
            if len(source_names) != 1:
                raise ValueError(f"Expected one official recording for {name}")
            video_name = source_names.pop()
            print(f"{name}: {len(ids) - len(missing)} checkpointed, {len(missing)} pending", flush=True)
            with TemporaryDirectory(prefix="phase6-source-", dir=root) as temp:
                video = Path(temp) / "source.mp4"
                if missing:
                    limit = len(missing) * TRACK_RESERVE + BUFFER
                    archive_args = SimpleNamespace(output=output, storage_root=root, transfer_mib=128,
                                                   official_archive=True, dataset=dataset)
                    try:
                        with archive_reader(archive_args) as archive:
                            entry = members_for(archive, {video_name})[video_name]
                            reserve(output, limit + entry.file_size, root)
                            fetch_member(archive, entry, video)
                    except (OSError, BadZipFile, ValueError) as error:
                        for clip in missing:
                            report(clip, error)
                        continue
                    if extractor is None:
                        extractor = cached_extractor(upstream, device, profile)
                count = resume_batch(output, ids, dataset, labels[dataset],
                                     lambda clip, pose: extract_clip(video, pose, clip, labels[dataset][clip],
                                                                      dataset, 24, extractor, warm),
                                     report, unavailable)
            if count != len(ids):
                continue
        try:
            verify_batch(output, ids, dataset, labels[dataset])
        except (OSError, BadZipFile, ValueError, KeyError) as error:
            report(name, error)
            continue
        manifests[dataset].append(manifest)
    if errors:
        raise SystemExit(f"{len(errors)} unresolved clips. See {failure_log}. The locked plan was not published.")
    plan = root / "plan-v1"
    if not plan.exists():
        prepare(SimpleNamespace(train=manifests["train"][0], extra_train=manifests["train"][1:],
                                final=manifests["test"][0], extra_final=manifests["test"][1:],
                                train_csv=inputs / "how2sign_realigned_train.csv",
                                test_csv=inputs / "how2sign_realigned_test.csv", output=plan,
                                diagnostic=inputs / "audit" / "fresh.jsonl", seen=[inputs / "seen.jsonl"],
                                signers=None, seed=42, train_limit=128, validation_limit=16,
                                per_source=8, origin="fresh", storage_root=root), expected=locked_ids(inputs))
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
