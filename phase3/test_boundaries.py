import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from boundaries import BoundaryConfig, BoundaryDetector, BoundaryEvent
from evaluate_boundaries import match_ends, uncovered_ms


class Replay:
    def __init__(self, rate=24, config=BoundaryConfig()):
        self.detector = BoundaryDetector(rate, config)
        self.frame = 0
        self.offset = 0.
        self.rate = rate
        self.results = []

    def add(self, count, *, fingers=False, wrists=False, visible=True):
        for _ in range(count):
            points = np.zeros((1, 133, 2), dtype=np.float32)
            points[0, 5, 0], points[0, 6, 0] = .2, .5
            if fingers or wrists:
                self.offset = .06 if self.offset == 0 else 0.
            points[0, 96:108, 0] = self.offset
            if wrists:
                points[0, 9, 0] = self.offset
                points[0, 91:112, 0] = self.offset
            confidence = np.full((1, 133), float(visible), dtype=np.float32)
            self.results.append(self.detector.push(points, confidence, self.frame * 1000 / self.rate))
            self.frame += 1

    @property
    def boundaries(self):
        return [event.boundary for event in self.results if event.boundary]

    @property
    def windows(self):
        return [window for event in self.results for window in event.windows]


class BoundaryTests(unittest.TestCase):
    def test_in_place_finger_signing_short_hold_and_two_sentences(self):
        for rate in (6, 12, 24):
            with self.subTest(rate=rate):
                stream = Replay(rate)
                stream.add(rate // 2)
                stream.add(rate, fingers=True)
                stream.add(max(2, int(rate * .35)))
                self.assertFalse(stream.boundaries)
                self.assertIn("brief_pause", [event.state for event in stream.results])
                stream.add(rate, fingers=True)
                stream.add(rate)
                stream.add(rate, fingers=True)
                stream.add(rate)
                self.assertEqual(len(stream.boundaries), 2)
                self.assertEqual(len(stream.windows), 2)
                self.assertLess(stream.windows[0].first_frame, rate // 2)
                self.assertLessEqual(stream.windows[0].end_frame, stream.windows[1].first_frame)
                self.assertTrue(all(.65 <= (b.decision_ms - b.end_ms) / 1000 <= .65 + 1 / rate
                                    for b in stream.boundaries))

    def test_still_idle_and_short_activity_never_emit_boundaries(self):
        stream = Replay()
        stream.add(60)
        self.assertFalse(stream.windows)
        stream.add(6, fingers=True)
        stream.add(35)
        self.assertFalse(stream.boundaries)
        self.assertEqual([window.reason for window in stream.windows], ["too_short"])

    def test_tracking_loss_is_not_quiet_and_recovers_with_fresh_evidence(self):
        stream = Replay()
        stream.add(24, fingers=True)
        stream.add(3, visible=False)
        stream.add(24, fingers=True)
        self.assertFalse(stream.boundaries)
        stream.add(20, visible=False)
        stream.add(24)
        self.assertFalse(stream.boundaries)
        self.assertEqual([w.reason for w in stream.windows], ["tracking_lost"])
        self.assertTrue(stream.windows[0].tracking_gap)
        stream.add(24, fingers=True)
        stream.add(24)
        self.assertEqual(len(stream.boundaries), 1)
        self.assertFalse(stream.windows[-1].tracking_gap)

    def test_long_windows_cover_real_frames_and_eof_is_explicit(self):
        stream = Replay(config=BoundaryConfig(max_frames=24))
        stream.add(79, fingers=True)
        finish = stream.detector.finish()
        windows = stream.windows + list(finish.windows)
        self.assertEqual([w.reason for w in windows], ["continuation"] * 3 + ["end_of_input"])
        self.assertEqual([i for w in windows for i in range(w.first_frame, w.end_frame)], list(range(79)))
        self.assertFalse(stream.boundaries)

    def test_order_and_missing_frames(self):
        stream = Replay()
        stream.add(24, wrists=True)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            stream.detector.push(np.zeros((1, 133, 2)), np.ones((1, 133)), 0)
        stream.frame += 5
        stream.add(1)
        self.assertEqual(stream.windows[-1].reason, "capture_gap")
        self.assertEqual(stream.windows[-1].end_frame, 24)
        self.assertFalse(stream.boundaries)

    def test_evaluation_matches_a_boundary_once_and_counts_clipped_time(self):
        events = [BoundaryEvent(1120, 1800), BoundaryEvent(2100, 2800)]
        self.assertEqual(match_ends([1000, 1100, 2000], events, 200), ((1, 0), (2, 1)))
        stream = Replay()
        stream.add(24, fingers=True)
        window = stream.detector.finish().windows[0]
        self.assertAlmostEqual(uncovered_ms(0, 1200, [window]), 200)
