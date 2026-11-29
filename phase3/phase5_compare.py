"""Matched, offline Uni-Sign ablations on the existing source-disjoint pose audit."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys

from accuracy_plan import rows, source

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from pose_data import load_track
from prepare_weights import CHECKPOINT, CHECKPOINT_HASH
from unisign import Translator


@dataclass(frozen=True)
class Condition:
    arm: str
    fps: int
    beams: int = 1
    tokens: int = 48

    @property
    def name(self):
        name = f"{self.arm}-{self.fps}-b{self.beams}"
        return name if self.tokens == 48 else f"{name}-t{self.tokens}"


# Freeze the full comparison before decoding either split. The hand substitution is a
# diagnostic oracle: both coordinates and scores come from real, frame-matched hands.
BASE = [Condition(arm, fps) for arm in ("fresh", "publisher") for fps in (6, 24)]
BEAM = Condition("fresh", 24, 4)
ORACLE = Condition("publisher-hands", 24)
BUDGETS = (48, 64, 96, 128)


def termination(tokens, eos, budget):
    generated = tokens[1:]  # mT5 includes the decoder start token.
    ended = eos in generated
    return dict(generated_tokens=len(generated), eos_terminated=ended,
                hit_token_limit=len(generated) >= budget and not ended)


def indexed(data):
    index = {row["id"]: row for row in data}
    if not index or len(index) != len(data):
        raise ValueError("Empty or duplicate clip IDs")
    return index


def paired_records(folder, split):
    fresh, publisher = [indexed(rows(folder / f"{arm}.jsonl")) for arm in ("fresh", "publisher")]
    audit = indexed(json.loads((folder / "pose-audit.json").read_text(encoding="utf-8")))
    if fresh.keys() != publisher.keys() or fresh.keys() != audit.keys():
        raise ValueError("Unpaired audit or manifest")
    sources = {"diagnostic": set(), "heldout": set()}
    selected = []
    for key, row in fresh.items():
        other, record = publisher[key], audit[key]
        label = row["split"]
        if (label not in sources or label != other["split"] or label != record["split"]
                or not row["reference"].strip() or row["reference"] != other["reference"]):
            raise ValueError("Conflicting split or reference")
        sources[label].add(source(key))
        if label == split:
            selected.append((row, other, record))
    if not all(sources.values()) or sources["diagnostic"] & sources["heldout"]:
        raise ValueError("Expected two source-disjoint splits")
    return selected


def frame_grid(length, fps, target):
    import numpy as np

    if length < 1 or not math.isfinite(fps) or not 0 < target <= fps:
        raise ValueError("Cannot create this cadence from verified source frames")
    scheduled = np.floor(np.arange(math.ceil(length * target / fps)) * fps / target).astype(int)
    # Match the existing offline oracle's deterministic whole-sentence cap.
    keep = np.linspace(0, len(scheduled) - 1, min(256, len(scheduled)), dtype=int)
    return scheduled[keep], len(scheduled)


def tracks_for(folder, fresh, publisher, audit):
    fk, fs, fps = load_track(folder / fresh["pose"])
    pk, ps, pub_fps = load_track(folder / publisher["pose"])
    if (not audit["frame_counts_match"] or audit["publisher_offset"] != 0
            or fps is None or fps != audit["fresh_verified_fps"] or pub_fps not in (None, fps)
            or len(fk) != audit["fresh_frames"] or len(pk) != audit["publisher_frames"] or len(fk) != len(pk)
            or Path(fresh["pose"]).stem != fresh["id"] + "-fresh"
            or Path(publisher["pose"]).stem != fresh["id"] + "-publisher"):
        raise ValueError(f"Cannot establish matched frame indices for {fresh['id']}")
    return {"fresh": (fk, fs), "publisher": (pk, ps)}, fps


def hand_oracle(tracks):
    fk, fs = (arr.copy() for arr in tracks["fresh"])
    pk, ps = tracks["publisher"]
    fk[:, :, 91:133], fs[:, :, 91:133] = pk[:, :, 91:133], ps[:, :, 91:133]
    return fk, fs


def run(args):
    import torch
    import transformers

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    pairs = paired_records(args.audit, args.split)
    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = args.assets / CHECKPOINT
    with checkpoint.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != CHECKPOINT_HASH:
            raise ValueError("Expected the original pinned How2Sign checkpoint")
    torch.set_num_threads(4)
    model = Translator(args.upstream, args.assets / "mt5-base", checkpoint, device=args.device)
    configs = [*BASE, BEAM]
    if args.token_budgets:
        configs = [Condition("fresh", 24, tokens=budget) for budget in BUDGETS]
    elif args.split == "diagnostic":
        configs.append(ORACLE)
    results = {c.name: {"config": asdict(c), "clips": []} for c in configs}
    for i, (fresh, publisher, audit) in enumerate(pairs):
        tracks, fps = tracks_for(args.audit, fresh, publisher, audit)
        if ORACLE in configs:
            tracks[ORACLE.arm] = hand_oracle(tracks)
        if i == 0:
            model.translate(*(v[:8] for v in tracks["fresh"]), tokens=8)
        # Rotate condition order across clips to reduce systematic timing bias.
        for cfg in configs[i % len(configs):] + configs[:i % len(configs)]:
            points, scores = tracks[cfg.arm]
            indices, requested = frame_grid(len(points), fps, cfg.fps)
            caption, tokens, timing = model.translate(points[indices], scores[indices], beams=cfg.beams, tokens=cfg.tokens)
            eos = model.model.mt5_tokenizer.eos_token_id
            row = dict(id=fresh["id"], reference=fresh["reference"], caption=caption, source_fps=fps,
                       source_frames=len(points), scheduled=requested, retained=len(indices),
                       grid_sha256=sha256(indices.astype("<i4").tobytes()).hexdigest(),
                       **termination(tokens, eos, cfg.tokens),
                       model_ms=timing["work_ms"], **timing)
            results[cfg.name]["clips"].append(row)
        print(f"{args.split} {i+1}/{len(pairs)}", flush=True)
    report = dict(split=args.split, checkpoint_sha256=CHECKPOINT_HASH, device=args.device, dtype=str(model.dtype),
                  torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                  conditions=results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("audit", "upstream", "assets", "output"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--split", choices=("diagnostic", "heldout"), required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--token-budgets", action="store_true", help="Compare 48, 64, 96 and 128 on diagnostic fresh poses")
    args = cli.parse_args()
    if args.token_budgets and args.split != "diagnostic":
        cli.error("--token-budgets requires the diagnostic split")
    run(args)
