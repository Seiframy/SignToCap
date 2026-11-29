"""Run one continuous translation decode without blocking pose ingestion."""
import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from time import perf_counter

import numpy as np

from boundaries import BoundaryDetector
from continuous import ContinuousEngine


def wire_event(event):
    if (request := event.get("evidence")) is None:
        return event
    archive = BytesIO()
    np.savez_compressed(archive, keypoints=request.points, scores=request.scores, timestamps_ms=request.timestamps)
    return dict(event, evidence=dict(format="pose_npz_base64", frames=len(request.timestamps),
                                     data=base64.b64encode(archive.getvalue()).decode("ascii")))


class ContinuousLive:
    def __init__(self, config, model):
        self.engine = ContinuousEngine(config)
        self.boundaries = BoundaryDetector(config.fps)
        self.model = model
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="continuous-decode")
        self.future = self.clock_offset = None

    def decode(self, request):
        began = perf_counter()
        try:
            text = request.decode(self.model)
        except Exception:
            text = None
        return text, (perf_counter() - began) * 1000, perf_counter() * 1000 - self.clock_offset

    def service(self, *, dispatch=True):
        events = []
        if self.future is not None and self.future.done():
            text, work, finished = self.future.result()
            request = self.engine.in_flight
            event = self.engine.complete(request, text, max(finished, request.timestamps[-1]))
            self.future = None
            if event is not None:
                if text is None:
                    event["reason"] = "final_decode_failed"
                events.append(dict(event, work_ms=work))
            elif text is None:
                events.append(dict(kind="telemetry", reason="preview_decode_failed", work_ms=work))
        if dispatch and self.future is None and (request := self.engine.take_request()) is not None:
            self.future = self.executor.submit(self.decode, request)
        return events

    def result(self, events, **status):
        return dict(kind="continuous_events", events=[wire_event(e) for e in events],
                    stats=dict(self.engine.stats), **status)

    def frame(self, points, scores, at_ms, missing):
        if self.clock_offset is None:
            self.clock_offset = perf_counter() * 1000 - at_ms
        # Ingest loss/overflow first so a completed preview from damaged evidence is stale.
        events = self.engine.push(points, scores, at_ms, missing_slot=bool(missing))
        hint = self.boundaries.push(points, scores, at_ms).boundary
        if hint:
            events.append(self.engine.hint(hint))
        return self.result(events + self.service())

    def poll(self):
        return self.result(self.service())

    def commit(self, missing_tail=False):
        events = self.service(dispatch=False)
        if self.engine.pending_final is not None:
            return self.result(events + self.service(), commit_busy=True)
        if missing_tail:
            events.append(self.engine.break_span("capture_gap"))
        events.extend(self.engine.finalize())
        return self.result(events + self.service(), commit_busy=False)

    def stop(self):
        events = self.service(dispatch=False)
        for request in (self.engine.in_flight, self.engine.pending_final):
            if request is not None and request.kind == "final":
                events.append(dict(kind="uncertain", reason="stopped_before_final",
                                   segment=request.segment, evidence=request))
        events.extend(self.engine.finish())
        events.append(dict(kind="telemetry", reason="continuous_summary", stats=dict(self.engine.stats)))
        self.executor.shutdown(wait=False, cancel_futures=True)
        return self.result(events)
