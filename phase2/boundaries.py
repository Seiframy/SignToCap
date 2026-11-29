"""Experimental, causal sentence boundaries for timestamped COCO-WholeBody poses."""
from collections import deque
from dataclasses import dataclass
from math import ceil, isfinite
from statistics import median

import numpy as np

from captions import signer_positions

JOINTS = [9, 10, *range(91, 133)]
HANDS = (slice(2, 23), slice(23, 44))


@dataclass(frozen=True)
class BoundaryConfig:
    pre_roll_ms: float = 250
    onset_ms: float = 120
    min_signing_ms: float = 450
    end_pause_ms: float = 650
    tracking_loss_ms: float = 250
    onset_motion: float = .85
    quiet_motion: float = .40
    wrist_weight: float = 1.5
    motion_window_ms: float = 120
    max_frames: int = 256


@dataclass(frozen=True)
class PoseWindow:
    first_frame: int
    end_frame: int  # Exclusive. Never includes inferred or fabricated frames.
    start_ms: float
    end_ms: float
    reason: str
    tracking_gap: bool


@dataclass(frozen=True)
class BoundaryEvent:
    end_ms: float
    decision_ms: float


@dataclass(frozen=True)
class Detection:
    state: str
    windows: tuple[PoseWindow, ...] = ()
    boundary: BoundaryEvent | None = None


class BoundaryDetector:
    """Emit frame ranges so replay or a future consumer can own the pose buffer."""

    def __init__(self, fps=24, config=BoundaryConfig()):
        if not isfinite(fps) or not 0 < fps <= 60:
            raise ValueError("Expected a positive fixed capture rate at or below 60 FPS")
        self.config = config
        self.period = 1000 / fps
        limits = (config.pre_roll_ms, config.onset_ms, config.min_signing_ms, config.end_pause_ms,
                  config.tracking_loss_ms, config.onset_motion, config.quiet_motion, config.wrist_weight,
                  config.motion_window_ms)
        if (not all(isfinite(n) and n >= 0 for n in limits)
                or min(config.onset_ms, config.min_signing_ms, config.end_pause_ms, config.tracking_loss_ms,
                       config.quiet_motion, config.wrist_weight) == 0
                or config.onset_motion <= config.quiet_motion
                or type(config.max_frames) is not int or not 1 <= config.max_frames <= 256
                or ceil((config.pre_roll_ms + config.onset_ms) / self.period) + 2 > config.max_frames):
            raise ValueError("Invalid boundary thresholds or frame budget")
        self.history = deque(maxlen=config.max_frames)
        self.motion_history = deque(maxlen=config.max_frames)
        self.last = self.previous = None
        self.index = 0
        self.reset()

    def reset(self):
        self.history.clear()
        self.motion_history.clear()
        self.active = False
        self.onset = self.quiet = self.lost = self.window_start = None
        self.observed_signing = 0.
        self.tracking_gap = False

    def window(self, reason):
        if self.window_start is None:
            return ()
        first, start = self.window_start
        result = PoseWindow(first, self.index, start, self.last + self.period, reason, self.tracking_gap)
        self.window_start = None
        self.tracking_gap = False
        return (result,)

    def push(self, keypoints, scores, at_ms):
        at = float(at_ms)
        if not isfinite(at) or at < 0 or (self.last is not None and at <= self.last):
            raise ValueError("Capture timestamps must be finite and strictly increasing")
        points, confidence = np.asarray(keypoints), np.asarray(scores)
        if points.shape != (1, 133, 2) or confidence.shape != (1, 133):
            raise ValueError("Expected one COCO-WholeBody pose")
        if not np.isfinite(points).all() or not np.isfinite(confidence).all():
            raise ValueError("Nonfinite pose")
        delta = self.period if self.last is None else at - self.last
        windows = ()
        if delta > 1.75 * self.period:
            windows = self.window("capture_gap")
            self.reset()
            self.previous = None
            delta = self.period

        position, valid = signer_positions(points[None], confidence[None], JOINTS)
        position, valid = position[0], valid[0]
        healthy = any(valid[i] and np.count_nonzero(valid[hand]) >= 5 for i, hand in enumerate(HANDS))
        motion = None
        if healthy and self.previous is not None:
            previous, prior_valid = self.previous
            overlap = prior_valid & valid
            hands = [i for i, hand in enumerate(HANDS)
                     if overlap[i] and np.count_nonzero(overlap[hand]) >= 5]
            if hands:
                speed = np.linalg.norm(position - previous, axis=-1) * 1000 / delta
                motion = max(max(float(np.sort(speed[HANDS[i]][overlap[HANDS[i]]])[-5:].mean()),
                                 float(speed[i]) * self.config.wrist_weight) for i in hands)
        if motion is None:
            self.motion_history.clear()
        else:
            self.motion_history.append((at, motion))
            while self.motion_history[0][0] < at - self.config.motion_window_ms:
                self.motion_history.popleft()
            motion = median(value for _, value in self.motion_history)
        self.previous = (position, valid) if healthy else None
        index = self.index
        self.index += 1
        self.last = at

        if not self.active:
            if not healthy:
                self.reset()
                return Detection("tracking_lost", windows)
            self.history.append((index, at))
            if motion is None or motion < self.config.onset_motion:
                self.onset = None
                return Detection("idle", windows)
            if self.onset is None:
                self.onset = at
            if at - self.onset < self.config.onset_ms:
                return Detection("onset", windows)
            self.active = True
            self.observed_signing = at - self.onset
            self.window_start = next(item for item in self.history if item[1] >= self.onset - self.config.pre_roll_ms)
            self.history.clear()

        if self.window_start is None:
            self.window_start = (index, at)
        if motion is None:
            self.quiet = None
            self.tracking_gap = True
            if self.lost is None:
                self.lost = at
            if at - self.lost >= self.config.tracking_loss_ms:
                windows += self.window("tracking_lost")
                self.reset()
            state = "tracking_lost"
        else:
            self.lost = None
            if motion > self.config.quiet_motion:
                self.quiet = None
                self.observed_signing += delta
                state = "active"
            else:
                if self.quiet is None:
                    self.quiet = at
                if at - self.quiet >= self.config.end_pause_ms:
                    boundary = (BoundaryEvent(self.quiet, at)
                                if self.observed_signing >= self.config.min_signing_ms else None)
                    windows += self.window("boundary" if boundary else "too_short")
                    self.reset()
                    return Detection("sustained_pause", windows, boundary)
                state = "brief_pause"
        if self.window_start is not None and self.index - self.window_start[0] >= self.config.max_frames:
            windows += self.window("continuation")
        return Detection(state, windows)

    def finish(self):
        windows = self.window("end_of_input")
        self.reset()
        self.previous = None
        return Detection("idle", windows)
