"""Select Phase 6 IDs from official annotations and bounded ZIP index metadata."""
import argparse
from collections import defaultdict
from hashlib import md5, sha256
import json
from pathlib import Path
import shutil

from phase6_data import annotations, partition, rows, source, write_rows
from phase6_storage import reserve
from how2sign_ranges import official_archive

TRAIN_MD5 = "035b20770e2802712e1d20bf48d263cd"


def choose(labels, archive, excluded, group_count, clips_per_group):
    sizes = {}
    for item in archive.infolist():
        name = Path(item.filename).stem
        if not name.endswith("-rgb_front"):
            continue
        if name in sizes:
            raise ValueError(f"Duplicate official archive member: {name}")
        sizes[name] = item
    pool = defaultdict(list)
    for clip, label in labels.items():
        name = label["video"].removesuffix(".mp4")
        group = source(clip)
        if (name in sizes and clip.endswith("-rgb_front") and name.startswith(group + "-")
                and group not in excluded and label["end"] - label["start"] >= 2
                and label["end"] - label["start"] <= 6):
            pool[name].append(clip)
    batch = []
    groups = set()
    for name in sorted(pool, key=lambda name: (sizes[name].file_size, name)):
        candidates = sorted(pool[name], key=lambda clip: sha256(f"phase6-v1:{clip}".encode()).digest())
        group = source(candidates[0])
        if len(candidates) < clips_per_group or group in groups:
            continue
        groups.add(group)
        batch.append(dict(video=name, source=group, ids=candidates[:clips_per_group],
                          raw_bytes=sizes[name].file_size, compressed_bytes=sizes[name].compress_size))
        if len(batch) == group_count:
            return batch
    raise ValueError("Not enough eligible archive recordings for the requested selection")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--seen", nargs="+", type=Path, required=True)
    args = cli.parse_args()
    if md5(args.train.read_bytes(), usedforsecurity=False).hexdigest() != TRAIN_MD5:
        raise ValueError("Training annotations disagree with the official deposit")
    train, test = annotations(args.train, "train"), annotations(args.test, "test")
    prior = sorted({r["id"] for file in args.seen for r in rows(file) if r.get("kind") in (None, "oracle")})
    excluded = {source(clip) for clip in prior}
    with official_archive("train", 1_000_000, 262144) as archive:
        training = choose(train, archive, excluded | {source(clip) for clip in test}, 20, 8)
    with official_archive("test", 1_000_000, 262144) as archive:
        final = choose(test, archive, excluded | {batch["source"] for batch in training}, 6, 2)
    dev_groups = {item["source"] for item in sorted(
        training, key=lambda item: sha256(f"42:{item['source']}".encode()).digest())[:4]}
    for batch in training:
        if batch["source"] in dev_groups:
            batch["ids"] = batch["ids"][:4]
    flat = [dict(id=clip, group=batch["source"]) for batch in training for clip in batch["ids"]]
    fit, validation = partition(flat, 128, 16, 42)
    by_split = {name: {row["id"] for row in subset}
                for name, subset in (("train", fit), ("validation", validation))}
    by_split["final"] = {clip for batch in final for clip in batch["ids"]}
    batches = []
    for dataset, selection in (("train", training), ("test", final)):
        for batch in selection:
            ids = [clip for clip in batch["ids"] if any(clip in selected for selected in by_split.values())]
            if ids:
                batches.append(dict(batch, ids=ids, dataset=dataset))
    reserve(args.output, 10_000_000, args.output)
    args.output.mkdir(parents=True, exist_ok=False)
    for path in (args.train, args.test):
        shutil.copyfile(path, args.output / path.name)
    write_rows(args.output / "seen.jsonl", [dict(id=clip) for clip in prior])
    for name, ids in by_split.items():
        (args.output / f"{name}-ids.txt").write_text("".join(clip + "\n" for clip in sorted(ids)), encoding="ascii")
    for i, batch in enumerate(batches, 1):
        batch["name"] = f"{batch['dataset']}-{i:02}"
        (args.output / f"{batch['name']}.txt").write_text("\n".join(batch["ids"]) + "\n", encoding="ascii")
    (args.output / "selection.json").write_text(json.dumps(batches, indent=2) + "\n", encoding="utf-8")
    print(dict(splits={key: len(ids) for key, ids in by_split.items()},
               batches=len(batches), excluded_sources=len(excluded),
               max_source_bytes=max(batch["raw_bytes"] for batch in batches),
               total_member_bytes=sum(batch["compressed_bytes"] for batch in batches)))


if __name__ == "__main__":
    main()
