"""Bounded re-translation of timestamped poses. The caller owns execution and event storage."""
from collections import Counter, deque
from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np

from captions import agreed_prefix, repeated_phrase, signer_positions


@dataclass(frozen=True)
class Config:
    fps: float = 24
    context_ms: int = 4000
    interval_ms: int = 750
    max_frames: int = 256
    max_preview_lag_ms: int = 1500
    agreement: int = 3


@dataclass(frozen=True)
class Request:
    kind: str
    segment: int
    timestamps: tuple
    points: np.ndarray
    scores: np.ndarray
    origin: str | None = None

    def decode(self, translator):
        text, _, _ = translator.translate(self.points, self.scores, beams=1,
                                          tokens=48 if self.kind == "final" else 24)
        return text


class ContinuousEngine:
    """Serial state machine with a caller-driven, single inference slot."""

    def __init__(self, config=Config()):
        if (not isfinite(config.fps) or not 0 < config.fps <= 60
                or not 3000 <= config.context_ms <= 6000 or not 500 <= config.interval_ms <= 1000
                or type(config.max_frames) is not int or not 2 <= config.max_frames <= 256
                or not isfinite(config.max_preview_lag_ms) or config.max_preview_lag_ms <= 0
                or type(config.agreement) is not int or not 2 <= config.agreement <= 5):
            raise ValueError("Invalid continuous engine limits")
        self.config = config
        self.period = 1000 / config.fps
        self.minimum = max(2, ceil(config.fps * .5))
        if self.minimum > config.max_frames:
            raise ValueError("Frame budget cannot retain the minimum input")
        self.frames = []
        self.history = deque(maxlen=config.agreement)
        self.stats = Counter()
        self.segment = 0
        self.latest = self.next_preview = None
        self.pending_preview = False
        self.pending_final = self.in_flight = None
        self.incomplete = False
        self.tracking = True
        self.shown = ("", "")

    def snapshot(self, kind, origin=None, frames=None, segment=None):
        frames = self.frames if frames is None else frames
        times, points, scores = zip(*frames)
        return Request(kind, self.segment if segment is None else segment, times,
                       np.stack(points), np.stack(scores), origin)

    def clear_preview(self):
        if self.pending_preview:
            self.stats["cancelled_previews"] += 1
        self.pending_preview = False
        self.next_preview = None
        self.history.clear()
        self.shown = ("", "")

    def break_span(self, reason):
        event = {"kind": "uncertain", "reason": reason, "segment": self.segment}
        if self.frames:
            event["evidence"] = self.snapshot("evidence", reason)
        self.frames.clear()
        self.clear_preview()
        self.incomplete = True
        return event

    def push(self, points, scores, at_ms, *, missing_slot=False):
        if (not isfinite(at_ms) or at_ms < 0 or
                (self.latest is not None and at_ms <= self.latest)):
            raise ValueError("Expected finite, strictly ordered capture timestamps")
        points, scores = np.asarray(points), np.asarray(scores)
        if (points.shape != (1, 133, 2) or scores.shape != (1, 133)
                or not np.isfinite(points).all() or not np.isfinite(scores).all()):
            raise ValueError("Expected one finite COCO-WholeBody pose")
        events = []
        if missing_slot or (self.frames and at_ms - self.latest > 1.75 * self.period):
            events.append(self.break_span("capture_gap"))
        self.latest = at_ms
        _, visible = signer_positions(points[None], scores[None], [9, 10, *range(91, 133)])
        valid = visible[0]
        tracking = ((valid[0] and valid[2:23].sum() >= 5) or (valid[1] and valid[23:].sum() >= 5))
        if not tracking:
            self.stats["invalid_frames"] += 1
            if self.tracking:
                events.append(self.break_span("tracking_loss"))
            self.tracking = False
            return events
        self.tracking = True
        if len(self.frames) == self.config.max_frames:
            events.append(self.break_span("frame_limit"))
        self.frames.append((at_ms, points.copy(), scores.copy()))
        self.stats["peak_buffer_frames"] = max(self.stats["peak_buffer_frames"], len(self.frames))
        if len(self.frames) >= self.minimum and (self.next_preview is None or at_ms >= self.next_preview - 1e-6):
            if self.pending_preview:
                self.stats["coalesced_previews"] += 1
            self.pending_preview = True
            self.next_preview = at_ms + self.config.interval_ms
        return events

    def hint(self, boundary):
        """Expose a Phase 7 hint without changing scheduler or caption state."""
        return {"kind": "boundary_hint", "segment": self.segment,
                "source_end_ms": boundary.end_ms, "decision_ms": boundary.decision_ms}

    def finalize(self, origin="manual"):
        if origin not in {"manual", "annotated"}:
            raise ValueError("Finalization requires a manual or annotated boundary")
        if not self.frames and not self.incomplete:
            return []
        if self.pending_final is not None:
            raise BufferError("Wait for the pending final before accepting another boundary")
        events = []
        if self.incomplete or len(self.frames) < self.minimum:
            events.append(self.break_span("incomplete_segment" if self.incomplete else "too_short"))
        else:
            self.pending_final = self.snapshot("final", origin)
            self.frames.clear()
            self.clear_preview()
        self.segment += 1
        self.incomplete = False
        return events

    def take_request(self):
        if self.in_flight is not None:
            return None
        if self.pending_final is not None:
            self.in_flight, self.pending_final = self.pending_final, None
        elif self.pending_preview:
            cutoff = self.latest - self.config.context_ms
            recent = [frame for frame in self.frames if frame[0] > cutoff + 1e-6]
            self.in_flight = self.snapshot("preview", frames=recent)
            self.pending_preview = False
        if self.in_flight is not None:
            self.stats[self.in_flight.kind + "_requests"] += 1
            self.stats["peak_request_frames"] = max(self.stats["peak_request_frames"], len(self.in_flight.timestamps))
        return self.in_flight

    def finish(self):
        """Return any uncommitted evidence without inferring a final boundary."""
        if not self.frames and not self.incomplete:
            return []
        event = self.break_span("end_of_input")
        self.segment += 1
        self.incomplete = False
        return [event]

    def complete(self, request, text, finished_ms):
        if request is not self.in_flight or request is None:
            raise ValueError("Completion does not identify the in-flight request")
        if not isfinite(finished_ms) or finished_ms < request.timestamps[-1]:
            raise ValueError("Completion timestamp precedes its input")
        self.in_flight = None
        text = " ".join(text.split()) if isinstance(text, str) and len(text) <= 2048 else ""
        event = dict(segment=request.segment, source_start_ms=request.timestamps[0],
                     source_end_ms=request.timestamps[-1], latency_ms=finished_ms - request.timestamps[-1])
        if request.kind == "final":
            if not text or repeated_phrase(text):
                return dict(event, kind="uncertain", reason="invalid_final", evidence=request)
            return dict(event, kind="final", text=text, origin=request.origin)

        if (request.segment != self.segment or not self.frames or
                request.timestamps[0] < self.frames[0][0] or event["latency_ms"] > self.config.max_preview_lag_ms):
            self.stats["stale_previews"] += 1
            return None
        if not text or repeated_phrase(text):
            self.stats["rejected_previews"] += 1
            self.history.clear()
            return None
        self.history.append((request.timestamps[0], text))
        stable = (agreed_prefix(t for _, t in self.history)
                  if len(self.history) == self.config.agreement
                  and all(start == request.timestamps[0] for start, _ in self.history) else "")
        if (text, stable) == self.shown:
            self.stats["duplicate_updates_suppressed"] += 1
            return None
        changed_text = bool(self.shown[0] and text != self.shown[0])
        if changed_text:
            self.stats["revisions"] += 1
        self.shown = (text, stable)
        return dict(event, kind="draft", stable=stable, provisional=text, revision=changed_text)
