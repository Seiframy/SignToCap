"""Run real frozen Uni-Sign on authorized continuous poses with a capture-clock replay."""
import argparse
import json
import os
from pathlib import Path
import statistics
from time import perf_counter

from phase5_compare import CHECKPOINT, CHECKPOINT_HASH, Translator, termination
from phase6_data import digest
from continuous import Config
from replay_continuous import Simulation, development_records, replay_inputs


class RealReplay(Simulation):
    def __init__(self, config, segments, translator):
        super().__init__(config, segments, 0)
        self.translator = translator
        self.preview_work, self.final_work = [], []
        self.drafts, self.finals, self.uncertain = {}, {}, []

    def dispatch(self):
        if self.due is not None or (request := self.engine.take_request()) is None:
            return
        start = perf_counter()
        self.text, ids, _ = self.translator.translate(request.points, request.scores, beams=1,
                                                      tokens=48 if request.kind == "final" else 24)
        work = (perf_counter() - start) * 1000
        eos = self.translator.model.mt5_tokenizer.eos_token_id
        self.model_result = dict(model_ms=work, **termination(ids, eos, 48 if request.kind == "final" else 24))
        (self.final_work if request.kind == "final" else self.preview_work).append(work)
        self.due = self.now + work

    def script(self, request):
        return self.text

    def collect(self, event):
        super().collect(event)
        if event is None:
            return
        if event["kind"] == "draft":
            number = event["segment"]
            self.drafts.setdefault(number, []).append(dict(event, from_segment_start_ms=self.now - self.segments[number]["start_ms"]))
        elif event["kind"] == "final":
            self.finals[event["segment"]] = dict(event, **self.model_result)
        elif event["kind"] == "uncertain":
            evidence = event.get("evidence")
            self.uncertain.append(dict(segment=event["segment"], reason=event["reason"],
                                       retained_frames=len(evidence.timestamps) if evidence else 0))


def run(args):
    import torch

    if args.output.exists():
        raise FileExistsError(args.output)
    checkpoint = args.assets / CHECKPOINT
    if digest(checkpoint) != CHECKPOINT_HASH:
        raise ValueError("Expected the original pinned checkpoint")
    os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.set_num_threads(4)
    records = development_records(args.manifest)
    available = {clip["item"] for row in records for clip in row["segments"]}
    if set(args.clip or []) - available:
        raise ValueError("Unknown development clip")
    model = Translator(args.upstream, args.assets / "mt5-base", checkpoint, device=args.device)
    config = Config(fps=args.fps)
    conditions = {key: {"clips": []} for key in ("complete_clip", "annotated_final")}
    evidence, warmed = [], False
    for row in records:
        segments = [segment for segment in row["segments"] if not args.clip or segment["item"] in args.clip]
        if not segments:
            continue
        points, scores, fps, schedule = replay_inputs(args.manifest, row, args.fps)
        replay = RealReplay(config, segments, model)
        if not warmed:
            model.translate(points[:12], scores[:12], tokens=8)
            warmed = True
        complete = {}
        for index, clip in enumerate(segments):
            indices = [i for i in schedule if clip["start_ms"] <= i * 1000 / fps < clip["end_ms"]]
            if 0 < len(indices) <= 256:
                caption, ids, timing = model.translate(points[indices], scores[indices])
                complete[index] = dict(caption=caption, model_ms=timing["work_ms"],
                                       **termination(ids, model.model.mt5_tokenizer.eos_token_id, 48))
            for i in indices:
                replay.feed(points[i], scores[i], 1000 * i / fps)
            replay.cut(clip["end_ms"])
        replay.finish()
        for index, item in enumerate(segments):
            key = dict(id=item["item"], reference=item["reference"])
            if index in complete and index in replay.finals:
                conditions["complete_clip"]["clips"].append(dict(key, **complete[index]))
                final = replay.finals[index]
                conditions["annotated_final"]["clips"].append(dict(key, caption=final["text"],
                    **{k: final[k] for k in ("model_ms", "hit_token_limit", "eos_terminated")}))
        evidence.append(dict(counters=dict(replay.engine.stats, **replay.counts), uncertain=replay.uncertain,
                             drafts=replay.drafts, finals=replay.finals,
                             first_draft_ms=[events[0]["from_segment_start_ms"] for events in replay.drafts.values()],
                             annotated_final_latency_ms=replay.final_latency,
                             median_preview_model_ms=statistics.median(replay.preview_work) if replay.preview_work else None,
                             preview_decodes_per_second=1000 * len(replay.preview_work) / sum(replay.preview_work)
                             if replay.preview_work else None))
    report = dict(split="development", device=args.device, fps=args.fps,
                  conditions=conditions, inference="real_model_capture_clock_replay", evidence=evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(f"Saved private replay report with {len(conditions['annotated_final']['clips'])} comparable finals.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("manifest", "upstream", "assets", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fps", type=int, choices=(6, 12, 24), default=24)
    parser.add_argument("--clip", action="append")
    run(parser.parse_args())
