"""Clocked Phase 8A replay of real development poses with scripted translation."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

from continuous import Config, ContinuousEngine
from pose_data import load_track, sample_indices

# The two previously authorized continuous development recordings.
DEVELOPMENT = {"fzueHkUDyhE", "G3OMdQo1zjY"}


def development_records(path):
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if (not records or any(row["group"] not in DEVELOPMENT or not row["id"].startswith(row["group"] + "-")
                           or row["pose"] != row["id"] + ".npz" for row in records)):
        raise ValueError("Use the existing authorized continuous development recordings")
    return records


def replay_inputs(path, row, rate):
    points, scores, fps = load_track(path.parent / row["pose"])
    if fps is None or rate > fps:
        raise ValueError("Replay target exceeds the verified source cadence")
    schedule = sample_indices(len(points), fps, rate)
    segments = row["segments"]
    if (not segments or any(not 0 <= s["start_ms"] < s["end_ms"] <= len(points) * 1000 / fps
                            for s in segments)
            or any(a["end_ms"] > b["start_ms"] for a, b in zip(segments, segments[1:]))):
        raise ValueError("Expected ordered, nonoverlapping development annotations")
    return points, scores, fps, schedule


class Simulation:
    def __init__(self, config, segments, delay_ms):
        self.engine = ContinuousEngine(config)
        self.segments = segments
        self.delay_ms = delay_ms
        self.now = 0.
        self.due = None
        self.counts = Counter()
        self.draft_latency, self.final_latency = [], []
        self.frames = set()
        self.accounted_frames = set()
        self.final_segments = set()

    def collect(self, event):
        if event is None:
            return
        kind = event["kind"]
        self.counts[kind] += 1
        if kind == "draft":
            self.draft_latency.append(event["latency_ms"])
            self.counts["stable_updates"] += bool(event["stable"])
        elif kind == "final":
            self.counts["duplicate_finals"] += event["segment"] in self.final_segments
            self.final_segments.add(event["segment"])
            self.final_latency.append(self.now - self.segments[event["segment"]]["end_ms"])
        if "evidence" in event:
            self.accounted_frames.update(event["evidence"].timestamps)

    def script(self, request):
        segment = self.segments[request.segment]
        words = segment["reference"].split()
        if request.kind == "final":
            return " ".join(words)
        span = segment["end_ms"] - segment["start_ms"]
        first = int(max(0., request.timestamps[0] - segment["start_ms"]) / span * len(words))
        end = min(len(words), int((request.timestamps[-1] - segment["start_ms"]) / span * len(words)) + 2)
        suffix = " draft" if int(request.timestamps[-1] / self.engine.config.interval_ms) % 2 else ""
        return " ".join(words[first:max(first + 1, end)]) + suffix

    def dispatch(self):
        if self.due is None and self.engine.take_request() is not None:
            self.due = self.now + self.delay_ms

    def advance(self, destination):
        while self.due is not None and self.due <= destination:
            self.now = self.due
            request = self.engine.in_flight
            self.due = None
            event = self.engine.complete(request, self.script(request), self.now)
            if event and event["kind"] == "final":
                self.accounted_frames.update(request.timestamps)
            self.collect(event)
            self.dispatch()
        self.now = max(self.now, destination)

    def feed(self, points, scores, at):
        self.advance(at)
        self.frames.add(at)
        for event in self.engine.push(points, scores, at):
            self.collect(event)
        self.dispatch()

    def cut(self, at):
        self.advance(at)
        while self.engine.pending_final is not None:
            self.counts["blocked_cuts"] += 1
            self.advance(self.due)
        for event in self.engine.finalize("annotated"):
            self.collect(event)
        self.dispatch()

    def finish(self):
        for event in self.engine.finish():
            self.collect(event)
        while self.due is not None:
            self.advance(self.due)
        self.counts["unaccounted_frames"] = len(self.frames - self.accounted_frames)
        self.counts["input_frames"] = len(self.frames)
        return self


def replay(path, records, config, delay):
    totals = Counter()
    peak, request_peak = 0, 0
    drafts, finals = [], []
    for row in records:
        points, scores, fps, schedule = replay_inputs(path, row, config.fps)
        segments = row["segments"]
        simulation = Simulation(config, segments, delay)
        for segment in segments:
            for index in schedule:
                at = index * 1000 / fps
                if segment["start_ms"] <= at < segment["end_ms"]:
                    simulation.feed(points[index], scores[index], at)
            simulation.cut(segment["end_ms"])
        simulation.finish()
        totals.update(simulation.counts)
        stats = simulation.engine.stats.copy()
        peak = max(peak, stats.pop("peak_buffer_frames"))
        request_peak = max(request_peak, stats.pop("peak_request_frames", 0))
        totals.update(stats)
        drafts.extend(simulation.draft_latency)
        finals.extend(simulation.final_latency)
    return dict(totals, peak_buffer_frames=peak, peak_request_frames=request_peak,
                median_draft_latency_ms=median(drafts) if drafts else None,
                median_annotated_final_latency_ms=median(finals) if finals else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--fps", type=int, choices=(6, 12, 24), default=24)
    parser.add_argument("--context-ms", type=int, default=4000)
    parser.add_argument("--interval-ms", type=int, default=750)
    parser.add_argument("--delay-ms", type=int, nargs="+", default=[250, 1250])
    args = parser.parse_args()
    records = development_records(args.manifest)
    if any(x <= 0 for x in args.delay_ms):
        parser.error("Simulated inference delays must be positive")
    config = Config(fps=args.fps, context_ms=args.context_ms, interval_ms=args.interval_ms)
    print(json.dumps(dict(simulated=True, recordings=len(records), target_fps=config.fps,
                          conditions={delay: replay(args.manifest, records, config, delay)
                                      for delay in args.delay_ms}), indent=2))


if __name__ == "__main__":
    main()
