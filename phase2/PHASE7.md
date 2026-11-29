# Phase 7 experimental sentence boundaries

`boundaries.py` consumes ordered COCO-WholeBody poses with capture timestamps and returns detector state, pose-window ranges and optional estimated sentence ends. The detector runs in offline replay. The desktop still uses explicit Sign & Translate commits. Existing caption stabilization in `CaptionState` still compares text across hypotheses for the older streaming benchmark. Text and model calls are outside the new detector.

- Reuses shoulder-relative, shoulder-span normalization from the legacy pose pipeline. It combines motion of valid finger joints with wrist displacement and takes a short causal median.
- Uses separate onset and quiet thresholds, 250 ms of pre-roll, at least 450 ms of observed signing motion, and a 650 ms sustained observed pause by default. A brief hold leaves the sentence active. Finger movement can detect signing in place when wrists stay still. A fully static hold and a true pause can still look identical.
- Missing or incomparable landmarks cancel pause evidence. The detector flags affected windows and reports sustained loss or a timestamp gap without emitting a sentence end. End-of-input also emits an explicit unfinished range.
- Active stretches produce ordered, nonoverlapping continuation windows of at most 256 actual frames. The exclusive frame bounds let the consumer retain every observed frame in that stretch. Continuations are capacity events. Downstream must preserve their order, handle flagged gaps, and avoid publishing them as complete sentences.

## Offline replay

Run from the repository root using the existing pose environment and authorized continuous pose manifest. The final ID list is used only to reject overlapping sources before any pose is loaded.

```powershell
$stage = Join-Path $env:LOCALAPPDATA 'Temp/signgpt-phase2-stage'
$pose = Join-Path $stage 'cpu-venv/Scripts/python.exe'
$manifest = Join-Path $stage 'continuous/prepared/continuous.jsonl'
& $pose -B phase2/evaluate_boundaries.py $manifest --exclude-final ../phase6-storage/inputs/final-ids.txt
```

Replay sampled the same two continuous development recordings at 24, 12 and 6 FPS, using real source timestamps. Six manually realigned How2Sign sentence ends were matched one-to-one within ±500 ms of an estimated end. Decision latency uses the event timestamp minus the annotated end. Clipping measures uncovered annotated time across emitted windows, including incomplete windows. A clipped segment has more than one frame interval of uncovered time.

| Setting | Matched / 6 | Missed | False | Clipped segments | Uncovered | Continuations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 24 FPS default | 0 | 6 | 0 | 0 | 0 ms | 3 |
| 12 FPS default | 0 | 6 | 0 | 0 | 0 ms | 1 |
| 6 FPS default | 0 | 6 | 0 | 0 | 0 ms | 0 |
| 24 FPS, 330 ms pause, quiet 2.0, onset 2.8 | 0 | 6 | 3 | 2 | 750 ms | 2 |

The shorter, more sensitive comparison can be reproduced with `--rates 24 --end-pause-ms 330 --quiet-motion 2.0 --onset-motion 2.8`. Its median delay from estimated pause onset to decision was 333 ms across three false events. Reference-relative latency is unavailable because no event matched. The default retained all annotated time in emitted ranges but did not recover sentence ends. At 24 FPS, replay took roughly 0.11 seconds for 1,030 already-extracted pose frames on the local CPU. This timing excludes capture, extraction, transport, and translation.

Two recordings and six approximate annotations cannot establish generalization. The internal gaps in these recordings were 0–280 ms, and some sentences directly abut. Phase 8 can build offline transport and revision tests with oracle or manual boundaries. Automatic caption finalization still needs better boundary evidence and a larger independently reviewed development set.
