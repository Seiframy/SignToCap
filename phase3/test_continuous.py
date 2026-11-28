from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
from boundaries import BoundaryEvent
from continuous import Config, ContinuousEngine

POINTS = np.zeros((1, 133, 2), dtype=np.float32)
POINTS[0, 6, 0] = .3
SCORES = np.ones((1, 133), dtype=np.float32)


class Feed:
    def __init__(self, **config):
        self.engine = ContinuousEngine(Config(**config))
        self.index = 0
        self.period = self.engine.period

    def frames(self, n, scores=SCORES):
        events = []
        for _ in range(n):
            events.extend(self.engine.push(POINTS, scores, self.index * self.period))
            self.index += 1
        return events

    def complete(self, request, text, delay=20):
        return self.engine.complete(request, text, max(self.engine.latest, request.timestamps[-1] + delay))


class ContinuousTests(unittest.TestCase):
    def test_provisional_revision_common_prefix_and_shifted_window(self):
        feed = Feed(context_ms=3000, interval_ms=500)
        engine = feed.engine
        feed.frames(12)
        texts = ("we need a ticket", "we need a new ticket", "we need more tickets")
        starts = []
        for text in texts:
            request = engine.take_request()
            starts.append(request.timestamps[0])
            draft = feed.complete(request, text)
            feed.frames(12)
        self.assertEqual(starts, [0, 0, 0])
        self.assertEqual((draft["stable"], draft["provisional"], draft["revision"]), ("we need", texts[2], True))
        self.assertIsNone(feed.complete(engine.take_request(), texts[2]))
        self.assertEqual(engine.stats["duplicate_updates_suppressed"], 1)
        feed.frames(72)
        shifted = engine.take_request()
        self.assertGreater(shifted.timestamps[0], 0)
        self.assertLess(shifted.timestamps[-1] - shifted.timestamps[0], 3000)
        draft = feed.complete(shifted, "we need more tickets")
        self.assertEqual(draft["stable"], "")
        self.assertEqual(draft["provisional"], texts[2])
        feed.frames(12)
        self.assertIsNone(feed.complete(engine.take_request(), "now now now"))
        self.assertEqual(engine.stats["rejected_previews"], 1)

    def test_slow_inference_coalesces_requests_and_rejects_stale_completion(self):
        feed = Feed(interval_ms=500)
        engine = feed.engine
        feed.frames(12)
        old = engine.take_request()
        feed.frames(60)
        self.assertIsNone(engine.take_request())
        self.assertEqual(engine.stats["coalesced_previews"], 4)
        self.assertIsNone(feed.complete(old, "stale text"))
        newest = engine.take_request()
        self.assertEqual(newest.timestamps[-1], engine.latest)
        with self.assertRaisesRegex(ValueError, "in-flight"):
            feed.complete(old, "out of order")
        self.assertEqual(feed.complete(newest, "new text")["provisional"], "new text")

    def test_consecutive_manual_and_annotated_finals_can_repeat_real_content(self):
        feed = Feed()
        engine = feed.engine
        feed.frames(24)
        hint = engine.hint(BoundaryEvent(500, 920))
        self.assertEqual(hint["kind"], "boundary_hint")
        self.assertEqual(engine.segment, 0)
        preview = engine.take_request()
        engine.finalize("manual")
        feed.frames(24)
        with self.assertRaises(BufferError):
            engine.finalize("annotated")
        self.assertEqual(len(engine.frames), 24)
        self.assertIsNone(feed.complete(preview, "late preview"))
        one = engine.take_request()
        engine.finalize("annotated")
        first = feed.complete(one, "Yes.")
        two = engine.take_request()
        second = feed.complete(two, "Yes.")
        self.assertEqual([(e["segment"], e["origin"], e["text"]) for e in (first, second)],
                         [(0, "manual", "Yes."), (1, "annotated", "Yes.")])
        self.assertEqual(len(one.timestamps), 24)
        self.assertNotIn(two.timestamps[0], one.timestamps)
        self.assertFalse(engine.finalize())

    def test_loss_and_capture_gap_keep_evidence_and_block_partial_final(self):
        for reason in ("capture_gap", "tracking_loss"):
            with self.subTest(reason=reason):
                feed = Feed()
                feed.frames(24)
                old = feed.engine.take_request()
                if reason == "capture_gap":
                    feed.index += 3
                    events = feed.frames(1)
                else:
                    events = feed.frames(1, scores=np.zeros_like(SCORES))
                self.assertEqual(events[0]["reason"], reason)
                self.assertEqual(len(events[0]["evidence"].timestamps), 24)
                feed.frames(24)
                self.assertIsNone(feed.complete(old, "stale draft"))
                result = feed.engine.finalize()
                self.assertEqual(result[0]["reason"], "incomplete_segment")
                self.assertIsNone(feed.engine.take_request())
                with self.assertRaisesRegex(ValueError, "ordered"):
                    feed.engine.push(POINTS, SCORES, 0.)

    def test_long_sessions_emit_every_frame_with_bounded_buffers(self):
        feed = Feed()
        engine = feed.engine
        events = feed.frames(1300)
        events += engine.finalize()
        self.assertEqual([e["reason"] for e in events], ["frame_limit"] * 5 + ["incomplete_segment"])
        timestamps = [time for event in events for time in event["evidence"].timestamps]
        self.assertEqual(timestamps, [i * feed.period for i in range(1300)])
        self.assertTrue(all(len(e["evidence"].timestamps) <= 256 for e in events))
        self.assertEqual(engine.stats["peak_buffer_frames"], 256)
        self.assertIsNone(engine.take_request())
        self.assertFalse(engine.history)

    def test_replaceable_translate_interface_and_failed_final(self):
        feed = Feed()
        feed.frames(24)
        feed.engine.finalize()
        final = feed.engine.take_request()
        translator = Mock()
        translator.translate.return_value = ("example", [], {})
        self.assertEqual(final.decode(translator), "example")
        self.assertEqual(translator.translate.call_args.args[0].shape, (24, 1, 133, 2))
        self.assertEqual(translator.translate.call_args.kwargs, {"beams": 1, "tokens": 48})
        invalid = feed.complete(final, "")
        self.assertEqual(invalid["reason"], "invalid_final")
        self.assertIs(invalid["evidence"], final)
