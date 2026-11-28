"""Prepare portable, source-disjoint manifests from authorized How2Sign assets."""
import csv
from collections import Counter
from contextlib import nullcontext
from hashlib import file_digest, md5, sha256
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from phase5_compare import indexed, rows, source, load_track
from phase6_storage import BUFFER, TRACK_RESERVE, archive_reader, fetch_member, members_for, reserve
from pose_data import extract_video, PoseExtractor, sample_indices
from prepare_continuous import ANNOTATION_MD5

SPLITS = ("train", "validation", "diagnostic", "final")


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def annotations(path, split):
    if path.name != f"how2sign_realigned_{split}.csv":
        raise ValueError(f"Expected official realigned {split} annotations")
    if split == "test" and md5(path.read_bytes(), usedforsecurity=False).hexdigest() != ANNOTATION_MD5:
        raise ValueError("Unexpected official test annotation checksum")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        records = indexed([dict(id=row["SENTENCE_NAME"].removesuffix(".mp4"), reference=row["SENTENCE"],
                                start=float(row["START_REALIGNED"]), end=float(row["END_REALIGNED"]),
                                video=row["VIDEO_NAME"])
                           for row in csv.DictReader(handle, delimiter="\t")
                           if row["START_REALIGNED"] and row["END_REALIGNED"] and row["SENTENCE"].strip()])
    if any(not (0 <= row["start"] < row["end"] < math.inf) for row in records.values()):
        raise ValueError("Invalid annotation times")
    return records


def text_key(text):
    return " ".join(text.split())


def validate_track(path, duration, origin, sampling=None):
    points, scores, fps = load_track(path)
    if fps is None or not 6 <= fps <= 60 or not max(2, round(.5 * fps)) <= len(points) <= 256:
        raise ValueError(f"Ineligible cadence or sequence length for {path.name}")
    if abs(len(points) / fps - duration) > max(.1, 2 / fps):
        raise ValueError(f"Pose length disagrees with official sentence duration for {path.name}")
    if sampling is not None:
        source_fps, first, end = (sampling[key] for key in ("source_fps", "source_first_frame", "source_end_frame"))
        if not 0 < fps <= source_fps <= 240 or not 0 <= first < end or (
                len(sample_indices(end - first, source_fps, fps)) != len(points)):
            raise ValueError(f"Pose count disagrees with the verified source frame grid for {path.name}")
    if origin == "fresh" and not (scores > 0).any(axis=(1, 2)).all():
        raise ValueError(f"Fresh track contains missing signer frames for {path.name}")
    return sha256(points.tobytes() + scores.tobytes()).hexdigest()


def warm_verified_pose(extractor, video, start):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        first = math.floor(start * capture.get(cv2.CAP_PROP_FPS))
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Cannot seek to CUDA pose warm-up frame")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Cannot decode CUDA pose warm-up frame")
        extractor.extract(frame)
        print(json.dumps(dict(pose_provider="CUDAExecutionProvider", operators=extractor.cuda_operators())), flush=True)
    finally:
        capture.release()


def extract(args, *, extractor=None, warm_cuda=False):
    labels = annotations(args.annotations, args.dataset)
    selected = args.ids.read_text(encoding="utf-8-sig").split()
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Supply unique official sentence IDs")
    if args.output.exists():
        raise FileExistsError(args.output)
    groups = {}
    for clip in selected:
        label = labels[clip]
        name = label["video"].removesuffix(".mp4")
        if (Path(name).name != name or not name.startswith(source(clip) + "-")
                or not name.endswith("-rgb_front") or not clip.endswith("-rgb_front")):
            raise ValueError("Use the matching front-view original source video")
        groups.setdefault(name + ".mp4", []).append(clip)

    pose_bytes = len(selected) * TRACK_RESERVE + BUFFER
    reserve(args.output, pose_bytes, args.storage_root)
    if extractor is None:
        extractor = PoseExtractor(args.upstream, ort_threads=2, cache_only=True)
    context = archive_reader(args) if args.archive_url or args.official_archive else nullcontext()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with context as archive, TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        entries = members_for(archive, set(groups)) if archive else {}
        largest = max((entry.file_size for entry in entries.values()), default=0)
        reserve(args.output, pose_bytes + largest, args.storage_root)
        output = []
        for name, clips in groups.items():
            if archive:
                video = Path(temp) / "source.mp4"
                fetch_member(archive, entries[name], video)
            else:
                video = args.videos / name
            if warm_cuda:
                warm_verified_pose(extractor, video, labels[clips[0]]["start"])
                warm_cuda = False
            for clip in clips:
                label = labels[clip]
                pose = stage / f"{clip}.npz"
                extractor.previous_center = None
                metrics = extract_video(SimpleNamespace(video=video, output=pose, upstream=args.upstream, verify_cadence=True,
                                                        start_ms=label["start"] * 1000, end_ms=label["end"] * 1000,
                                                        sample_fps=args.fps, max_frames=256), extractor=extractor)
                sampling = {key: metrics[key] for key in ("source_fps", "source_first_frame", "source_end_frame")}
                validate_track(pose, label["end"] - label["start"], "fresh", sampling)
                output.append(dict(id=clip, reference=label["reference"], dataset_split=args.dataset,
                                   origin="fresh", pose=pose.name, start=label["start"], end=label["end"],
                                   sampling=sampling))
            if archive:
                video.unlink()  # Only the temporary copy created by this run.
        write_rows(stage / "clips.jsonl", output)
        stage.rename(args.output)


def write_rows(path, records):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")


def partition(pool, train_limit, validation_limit, seed):
    groups = sorted({r["group"] for r in pool},
                    key=lambda key: sha256(f"{seed}:{key}".encode()).digest())
    if len(groups) < 2:
        raise ValueError("Training and validation need at least two independent groups")
    validation = set(groups[:max(1, len(groups) // 5)])
    return ([r for r in pool if r["group"] not in validation][:train_limit],
            [r for r in pool if r["group"] in validation][:validation_limit])


def limit_sources(records, maximum):
    counts = Counter()
    for row in records:
        recording = row["source"]
        if counts[recording] < maximum:
            counts[recording] += 1
            yield row


def prepare(args):
    train_labels = annotations(args.train_csv, "train")
    test_labels = annotations(args.test_csv, "test")
    if args.output.exists():
        raise FileExistsError(args.output)
    signers = json.loads(args.signers.read_text(encoding="utf-8")) if args.signers else None

    def group(clip):
        recording = source(clip)
        if signers is None:
            return recording
        signer = signers.get(recording)
        if not isinstance(signer, str) or not signer.strip():
            raise ValueError(f"Missing signer metadata for {recording}")
        return signer.strip()

    used = [r["id"] for file in args.seen for r in rows(file) if r.get("kind") in (None, "oracle")]
    seen_sources = {source(clip) for clip in used}
    seen_signers = {group(clip) for clip in used} if signers is not None else set()
    official_test = {source(clip) for clip in test_labels}
    pool, seen_clips = [], set()
    inputs = [(path, "train", train_labels) for path in (args.train, *args.extra_train)]
    inputs += [(path, "test", test_labels) for path in (args.final, *args.extra_final)]
    inputs.append((args.diagnostic, "diagnostic", None))
    for manifest, split, labels in inputs:
        records = indexed(rows(manifest))
        for clip, row in sorted(records.items()):
            recording = source(clip)
            if split == "train" and recording in official_test:
                raise ValueError("Training contains an official test source")
            if split == "test" and (recording in seen_sources or group(clip) in seen_signers):
                raise ValueError("Final evaluation overlaps a previously evaluated source or signer")
            duration = None
            if labels is not None:
                label = labels[clip]
                if row.get("dataset_split") != split or text_key(row["reference"]) != text_key(label["reference"]):
                    raise ValueError(f"Official annotation mismatch for {clip}")
                duration = label["end"] - label["start"]
            elif row.get("split") != "diagnostic":
                continue
            if clip in seen_clips:
                raise ValueError(f"Duplicate clip ID across input manifests: {clip}")
            seen_clips.add(clip)
            origin = row.get("origin", "publisher" if row.get("publisher_member") else None)
            if split == "diagnostic":
                origin = "fresh"
            if origin != "fresh" and (origin != "publisher" or split != "train"):
                raise ValueError("Use fresh test poses and declare provenance for every training track")
            if origin == "fresh" and labels is not None and (row.get("start"), row.get("end")) != (label["start"], label["end"]):
                raise ValueError(f"Fresh pose window does not match official timestamps for {clip}")
            pose = (manifest.parent / row["pose"]).resolve(strict=True)
            if duration is None:
                points, _, fps = load_track(pose)
                if fps is None:
                    raise ValueError("Missing diagnostic FPS")
                # Diagnostic audit includes longer cases. Keep only complete deployment-sized clips.
                if len(points) > 256:
                    continue
                duration = len(points) / fps
            pool.append(dict(id=clip, source=recording, group=group(clip), origin=origin,
                             reference=row["reference"], input_split=split, path=pose, duration=duration,
                             sampling=row.get("sampling")))
    candidates = [r for r in pool if r["input_split"] == "train" and r["origin"] == args.origin]
    candidates.sort(key=lambda row: sha256(f"{args.seed}:{row['id']}".encode()).digest())
    train, validation = partition(list(limit_sources(candidates, args.per_source)),
                                  args.train_limit, args.validation_limit, args.seed)
    assigned = dict(train=train, validation=validation,
                    diagnostic=[r for r in pool if r["input_split"] == "diagnostic"],
                    final=[r for r in pool if r["input_split"] == "test"])
    reserve(args.output, BUFFER + sum(row["path"].stat().st_size for records in assigned.values() for row in records),
            args.storage_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "plan"
        (stage / "poses").mkdir(parents=True)
        for split, records in assigned.items():
            packed = []
            for row in records:
                path = row["path"]
                content = validate_track(path, row["duration"], row["origin"], row.get("sampling"))
                relative = f"poses/{row['id']}.npz"
                target = stage / relative
                if target.exists():
                    raise ValueError("Duplicate clip ID across splits")
                shutil.copyfile(path, target)
                packed.append({**{k: v for k, v in row.items() if k != "path"},
                               "pose": relative, "content": content, "sha256": digest(target)})
            write_rows(stage / f"{split}.jsonl", packed)
        (stage / "plan.json").write_text(json.dumps(dict(origin=args.origin, seed=args.seed,
                    signer_disjoint=signers is not None, per_source=args.per_source,
                    train_csv_sha256=digest(args.train_csv),
                    test_csv_sha256=digest(args.test_csv),
                    manifests={split: digest(stage / f"{split}.jsonl") for split in SPLITS}), indent=2), encoding="utf-8")
        check_plan(stage)
        stage.rename(args.output)
    print({split: len(records) for split, records in assigned.items()})


def check_plan(plan, timings=False):
    metadata = json.loads((plan / "plan.json").read_text(encoding="utf-8"))
    assigned, owners = {}, {}
    for split in SPLITS:
        manifest = plan / f"{split}.jsonl"
        if digest(manifest) != metadata["manifests"][split]:
            raise ValueError(f"Plan manifest changed for {split}")
        records = list(indexed(rows(manifest)).values())
        if len(records) != len({r["content"] for r in records}):
            raise ValueError("Repeated pose content within a split")
        for row in records:
            path = (plan / row["pose"]).resolve(strict=True)
            if not path.is_relative_to(plan.resolve()) or digest(path) != row["sha256"]:
                raise ValueError("Pose outside plan or modified after preparation")
            if timings and validate_track(path, row["duration"], row["origin"], row.get("sampling")) != row["content"]:
                raise ValueError("Pose content mismatch")
            for key in ("source", "group", "content"):
                owner = owners.setdefault((key, row[key]), split)
                if owner != split:
                    raise ValueError(f"Overlapping {key} across splits")
        assigned[split] = records
    return assigned
