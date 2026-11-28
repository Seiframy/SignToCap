# Phase 8A continuous re-translation engine

This document records the offline milestone. See [Phase 8B](../phase3/PHASE8B.md) for the later worker integration and frozen-model replay.

`continuous.py` accepts timestamped COCO-WholeBody poses from the existing capture path. It defaults to 24 FPS, a rolling four-second preview window and a request every 750 ms. Configure preview context from three to six seconds and cadence from 500 to 1,000 ms. The engine uses the existing pose normalization, caption prefix logic, repeated-phrase check and `Translator.translate` interface. The desktop still uses its existing manual Sign & Translate path.

## Caller contract

- Feed one ordered frame at a time with `push`. Call `take_request` whenever the worker is available, then pass its result and completion time back through `complete`. `Request.decode` can use the existing frozen Uni-Sign translator. A future backend can consume the same request and return text. Keep all calls on one serial event loop. Catch inference failures and complete the request with empty text to release the slot.
- The engine retains at most 256 current poses, one inference snapshot, one pending final snapshot and one preview marker. New preview work replaces pending older work. Finals take priority. Stale previews from earlier segments, discarded spans or excessive latency are ignored. Capture timestamps and completion timestamps must share a clock.
- A draft replaces the prior draft for its segment. The `stable` text is an advisory prefix, earned across three valid hypotheses with the same source start. Shifted windows must establish their own agreement. Drafts can revise both the full provisional text and the stable prefix. Identical updates are suppressed. The caller owns transcript storage.
- Drain capture through the boundary before calling `finalize("manual")` or `finalize("annotated")`. If an older final is pending, wait for it to dispatch before crossing the new boundary. Finalization decodes the whole uninterrupted segment once. The same text may appear in two distinct sentences with different source ranges. Phase 7 hints have no authority to finalize.
- Tracking loss, gaps, a segment exceeding 256 frames, or end-of-input without a boundary produce explicit incomplete events. Their `evidence` snapshots contain the actual available poses in order. Persist or handle these events as they arrive if you need recovery. The engine does not merge over-cap fragments or emit a final from the tail alone.

## Offline replay

Only the two previously authorized continuous development tracks are accepted by the CLI. It feeds pose frames in the annotated intervals and uses their annotated cuts, including adjacent sentences with no pause. The scripted backend emits controlled variations and returns the reference for a final. This checks scheduling, presentation and frame accounting. No model or final evaluation inputs are loaded.

```powershell
$stage = Join-Path $env:LOCALAPPDATA 'Temp/signgpt-phase2-stage'
$pose = Join-Path $stage 'cpu-venv/Scripts/python.exe'
$manifest = Join-Path $stage 'continuous/prepared/continuous.jsonl'
& $pose -B phase2/replay_continuous.py $manifest
```

| Target FPS and simulated worker time | Finals / 6 | Draft revisions | Coalesced / cancelled previews | Stale results | Peak buffer / request frames | Median draft / annotated final latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 FPS, 250 ms | 5 | 45 | 0 / 0 | 3 | 256 / 246 | 250 / 347 ms |
| 24 FPS, 1,250 ms | 5 | 19 | 20 / 5 | 6 | 256 / 246 | 1,292 / 1,535 ms |
| 12 FPS, 250 ms | 6 | 46 | 0 / 0 | 3 | 138 / 138 | 250 / 298 ms |

All 993 input poses at 24 FPS and all 496 at 12 FPS were accounted for in final requests or incomplete evidence. No final was duplicated. One segment exceeded the frame cap at 24 FPS and produced two incomplete evidence events. Draft latency is completion minus the latest input timestamp. Final latency is completion minus the annotation end. These are simulated times rather than measurements of Uni-Sign, webcam, or GPU performance.

Phase 8B can exercise the same interface with real frozen inference and manual or annotated cuts. Before live use, measure queue age, caption quality, provisional churn and model latency. A capped segment still needs an explicit recovery workflow if the caller wants a complete caption. Phase 7's motion hints remain experimental.
