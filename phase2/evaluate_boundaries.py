"""Replay annotated development poses into the experimental boundary detector."""
import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter

from boundaries import BoundaryConfig, BoundaryDetector
from pose_data import load_track, sample_indices


def source_id(text):
    match = re.match(r"^([\w-]{11})(?:[-_]|$)", text, flags=re.ASCII)
    if match is None:
        raise ValueError("Expected a How2Sign source recording ID")
    return match[1]


def match_ends(ends, events, tolerance):
    """Match in time order, maximizing count and then minimizing total end error."""
    @lru_cache(None)
    def match(i, j):
        if i == len(ends) or j == len(events):
            return ()
        choices = [match(i + 1, j), match(i, j + 1)]
        if abs(ends[i] - events[j].end_ms) <= tolerance:
            choices.append(((i, j), *match(i + 1, j + 1)))
        return max(choices, key=lambda pairs: (len(pairs), -sum(abs(ends[a] - events[b].end_ms) for a, b in pairs)))

    return match(0, 0)


def uncovered_ms(start, end, windows):
    cursor = start
    covered = 0.
    for window in windows:
        left, right = max(cursor, window.start_ms), min(end, window.end_ms)
        if right > left:
            covered += right - left
            cursor = right
    return max(0., end - start - covered)


def replay(manifest, rows, rate, config, tolerance):
    from collections import Counter

    totals = Counter()
    latencies = []
    pause_latencies = []
    began = perf_counter()
    for row in rows:
        points, scores, fps = load_track(manifest.parent / row["pose"])
        if fps is None or rate > fps:
            raise ValueError("Replay rate exceeds the verified source rate")
        detector = BoundaryDetector(rate, config)
        windows, events = [], []
        schedule = sample_indices(len(points), fps, rate)
        for i in schedule:
            result = detector.push(points[i], scores[i], 1000 * i / fps)
            windows.extend(result.windows)
            if result.boundary is not None:
                events.append(result.boundary)
        windows.extend(detector.finish().windows)
        ranges = [(float(s["start_ms"]), float(s["end_ms"])) for s in row["segments"]]
        if (not ranges or any(not 0 <= start < end <= len(points) * 1000 / fps for start, end in ranges)
                or any(a[1] > b[0] for a, b in zip(ranges, ranges[1:]))):
            raise ValueError("Expected ordered, nonoverlapping annotations within the source track")
        ends = [end for _, end in ranges]
        matched = match_ends(ends, events, tolerance)
        latencies.extend(events[j].decision_ms - ends[i] for i, j in matched)
        pause_latencies.extend(event.decision_ms - event.end_ms for event in events)
        totals.update(references=len(ends), detected=len(events), matched=len(matched),
                      missed=len(ends) - len(matched), false=len(events) - len(matched),
                      frames=len(schedule), windows=len(windows))
        for reason in ("continuation", "end_of_input", "capture_gap", "tracking_lost", "too_short"):
            totals[reason] += sum(window.reason == reason for window in windows)
        totals["windows_with_tracking_gap"] += sum(window.tracking_gap for window in windows)
        for start, end in ranges:
            missing = uncovered_ms(start, end, windows)
            totals["clipped_segments"] += missing > 1000 / rate + 1e-6
            totals["uncovered_ms"] += missing
            totals["reference_ms"] += end - start
    return dict(totals, uncovered_percent=100 * totals["uncovered_ms"] / totals["reference_ms"],
                decision_latency_ms=latencies, median_decision_latency_ms=median(latencies) if latencies else None,
                median_pause_to_decision_ms=median(pause_latencies) if pause_latencies else None,
                replay_wall_ms=(perf_counter() - began) * 1000)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("development_manifest", type=Path)
    cli.add_argument("--exclude-final", type=Path, required=True, help="Locked final IDs, used for exclusion only")
    cli.add_argument("--rates", nargs="+", type=int, choices=(6, 12, 24), default=[24, 12, 6])
    cli.add_argument("--tolerance-ms", type=float, default=500)
    cli.add_argument("--pre-roll-ms", type=float, default=250)
    cli.add_argument("--min-signing-ms", type=float, default=450)
    cli.add_argument("--end-pause-ms", type=float, default=650)
    cli.add_argument("--quiet-motion", type=float, default=.40)
    cli.add_argument("--onset-motion", type=float, default=.85)
    args = cli.parse_args()
    manifest = args.development_manifest
    records = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    protected = {source_id(clip) for clip in args.exclude_final.read_text(encoding="ascii").split()}
    if (not records or not protected or not 0 < args.tolerance_ms < float("inf") or
            any(source_id(row["id"]) != row["group"] or row["group"] in protected
                or row.get("split") not in (None, "dev", "diagnostic") for row in records)):
        cli.error("Provide an authorized annotated development manifest disjoint from the locked final sources")
    config = BoundaryConfig(pre_roll_ms=args.pre_roll_ms, min_signing_ms=args.min_signing_ms,
                            end_pause_ms=args.end_pause_ms, quiet_motion=args.quiet_motion,
                            onset_motion=args.onset_motion)
    print(json.dumps(dict(development_recordings=len(records), config=asdict(config), tolerance_ms=args.tolerance_ms,
                          rates={rate: replay(manifest, records, rate, config, args.tolerance_ms)
                                 for rate in args.rates}), indent=2))


if __name__ == "__main__":
    main()
