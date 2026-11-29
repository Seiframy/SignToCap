# Phase 8B real continuous validation

**Continuous Translation (experimental)** uses the existing camera, ordered JPEG batches, guarded SSH worker and frozen Uni-Sign model. Pose ingestion and inference overlap in the worker with one inference Future. Pending previews coalesce and finals take priority. The UI separates provisional text, the stable prefix and manual finals. Phase 7 emits telemetry hints only. The defaults are 24 FPS, a four-second window and a 750 ms interval. The selectors also support 6 and 12 FPS, three to six seconds of context, and 500–1,000 ms between previews.

Click **Finalize sentence** to drain capture through a specific slot and commit that segment. Missing slots, lost tracking, over-cap segments and unfinished stops produce incomplete events. The existing local evidence export includes the actual available poses as base64-encoded NPZ with recorded timestamps. Over-cap fragments stay separate. An emergency or hard watchdog stop can interrupt delivery of the worker's latest evidence. Earlier exported or locally checkpointed evidence remains available. Use the legacy **Sign & Translate** mode for a short controlled sentence.

## CPU results

Two authorized development excerpts ran through the original checkpoint at 24 FPS. The same sampled poses and greedy 48-token settings were used for complete clips and annotated finals. Preview requests used up to 24 tokens. Inference was real CPU execution. Deadlines, queueing, and caption delivery were reconstructed on the capture clock using measured inference durations. The run excludes webcam, JPEG, pose extraction and transport.

| Measure | Result |
| --- | --- |
| Comparable finalized captions | 2/2 matched their complete-clip output |
| Complete-clip and annotated-final scores | 23.71 chrF and 9.68 BLEU in both arms |
| Time to first provisional text | 1,071 and 1,104 ms |
| Annotated final latency | 5,989 and 3,183 ms, including pending inference |
| Final model work | 3,075 and 1,680 ms |
| Preview throughput | Five real decodes, about 0.63 decodes/s combined |
| Queue behavior | One coalesced preview, three stale preview completions, zero accepted revisions in the two short excerpts |
| Evidence accounting | 113/113 frames, zero duplicate finals, peak active buffer 80 frames |

The numeric example changed 270 to 280. The aviation example lost the instructional meaning and introduced an unsupported reference to a tool. The first accepted drafts were generic acknowledgments. A separate 276-frame development excerpt at 24 FPS exercised long-window replay with real inference. It emitted two drafts with one revision, coalesced seven previews, cancelled two pending previews at invalidation, and rejected four stale completions. It retained all frames in 256- and 20-frame incomplete evidence and emitted zero finals.

A separate 12 FPS name-and-place excerpt produced the same complete-clip and annotated-final caption at 24.92 chrF and 9.75 BLEU. The name, organization and city were wrong. The first draft arrived at 929 ms, two text revisions were accepted, and the annotated final arrived at 5,482 ms. All 123 poses were accounted for. Keep these scores separate from the two-clip 24 FPS corpus.

No live webcam throughput, GPU latency, or broad accuracy was measured. Stable-prefix display is regression-tested. CPU replay did not sustain three accepted same-anchor hypotheses on these excerpts.

## Subsequent guarded CUDA validation

Separate approval is required for an exact Pod generation, all-in hourly rate and duration. Stage only the committed code and the three already authorized development files to the existing private volume. Set `SIGNTOCAP_VOLUME_ID` to the approved volume ID before running these commands from the Windows repository root.

```powershell
$stage = Join-Path $env:LOCALAPPDATA 'Temp/signgpt-phase2-stage'
$source = Join-Path $stage 'continuous/prepared'
$bundle = Join-Path (Resolve-Path ../signgpt-results) 'phase8b-code.tar'
git archive --format=tar --output=$bundle HEAD phase2 phase3
if ($LASTEXITCODE) { throw 'Code archive failed' }
$aws = Join-Path $env:ProgramFiles 'Amazon/AWSCLIV2/aws.exe'
$env:AWS_REQUEST_CHECKSUM_CALCULATION = 'when_required'
$env:AWS_RESPONSE_CHECKSUM_VALIDATION = 'when_required'
$s3 = @('--profile','signgpt-volume','--region','EUR-IS-1','--endpoint-url','https://s3api-eur-is-1.runpod.io/')
$volume = $env:SIGNTOCAP_VOLUME_ID
if (!$volume) { throw 'Set SIGNTOCAP_VOLUME_ID to the approved volume ID' }
$dest = "s3://$volume/signgpt-phase8b"
& $aws s3 cp $bundle "$dest/code.tar" @s3
if ($LASTEXITCODE) { throw 'Code staging failed' }
foreach ($name in @('continuous.jsonl','fzueHkUDyhE-8-rgb_front.npz','G3OMdQo1zjY-10-rgb_front.npz')) {
  & $aws s3 cp (Join-Path $source $name) "$dest/dev/$name" @s3
  if ($LASTEXITCODE) { throw "Could not stage $name" }
}
```

Manually start and attach the approved Pod using [the guarded runbook](LIVE-TEST.md). Keep SignToCap open and wait for both watchdogs. Leave the webcam idle for terminal replay and begin with at least four minutes left on the original 15-minute Pod clock. In the authenticated web terminal:

```bash
cd /workspace/signgpt-phase8b &&
tar -xf code.tar &&
work=/workspace/signgpt-validation &&
report="$PWD/replay-$(date -u +%Y%m%dT%H%M%SZ)" &&
umask 077 &&
mkdir "$report" &&
timeout --kill-after=5s 180s "$work/.venv-py312/bin/python" -B phase3/phase8_validate.py \
  "$PWD/dev/continuous.jsonl" "$work/Uni-Sign" "$work/assets" "$report/cuda.json" --device cuda --fps 24 &&
"$work/.venv-py312/bin/python" -B phase3/phase5_metrics.py "$report/cuda.json" "$report/cuda-scores.json"
```

Review the private report for preview latency, revisions, backlog, duplicate finals, retained evidence and paired corpus scores. Check numbers, names and unsupported additions against the existing reference clips. For a separately approved webcam check, launch the updated local desktop from the repository root:

```powershell
python -B .\phase3\desktop.py --open
```

Attach, choose **Continuous Translation (experimental)** and start with the defaults. Sign two short sentences and click **Finalize sentence** after each. Compare provisional, stable and final text, and export the local evidence. Inspect pose provider and dropped-slot counts before interpreting captions. Use 12 FPS if the first run shows a sustained capture bottleneck and the authorized budget permits another run. After each check or error, click **Stop GPU** and verify **Exited**. The terminal timeout stops the command. Pod shutdown remains a separate action.
