import base64
from io import BytesIO
from threading import Event
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from desktop import UniSignBackend


class ContinuousLiveTests(unittest.TestCase):
    def backend(self):
        backend = UniSignBackend.__new__(UniSignBackend)
        backend.pose = Mock()
        backend.pose.extract.return_value = np.zeros((1, 133, 2)), np.ones((1, 133))
        backend.model = Mock()
        backend.start("continuous", 24)
        self.addCleanup(lambda: backend.stop() if backend.session is not None else None)
        return backend

    def test_frame_ingestion_proceeds_during_decode_and_final_uses_exact_window(self):
        backend = self.backend()
        began, release = Event(), Event()
        self.addCleanup(release.set)

        def translate(points, scores, *, beams, tokens):
            if tokens == 24:
                began.set()
                if not release.wait(3):
                    raise RuntimeError("Fixture timed out")
            return ("final caption" if tokens == 48 else "old draft"), [], {}

        backend.model.translate.side_effect = translate
        jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
        for slot in range(12):
            backend.frame(jpeg, slot, slot * 1000 / 24)
        self.assertTrue(began.wait(2))
        for slot in range(12, 24):
            backend.frame(jpeg, slot, slot * 1000 / 24)
        self.assertEqual(backend.pose.extract.call_count, 24)
        backend.commit(23)
        pending = backend.session.future
        self.assertFalse(pending.done())
        release.set()
        pending.result(timeout=3)
        self.assertEqual(backend.session.poll()["events"], [])
        backend.session.future.result(timeout=3)
        events = backend.session.poll()["events"]
        self.assertEqual([(e["kind"], e["text"]) for e in events], [("final", "final caption")])
        self.assertEqual(backend.model.translate.call_args.args[0].shape[0], 24)

    def test_missing_tail_exports_actual_poses_and_never_finalizes(self):
        backend = self.backend()
        jpeg = cv2.imencode(".jpg", np.zeros((16, 16, 3), dtype=np.uint8))[1].tobytes()
        for slot in range(8):
            backend.frame(jpeg, slot, slot * 1000 / 24)
        events = backend.commit(8)["events"]
        self.assertEqual([e["reason"] for e in events], ["capture_gap", "incomplete_segment"])
        with np.load(BytesIO(base64.b64decode(events[0]["evidence"]["data"])), allow_pickle=False) as poses:
            np.testing.assert_allclose(poses["timestamps_ms"], np.arange(8) * 1000 / 24)
        backend.model.translate.assert_not_called()
