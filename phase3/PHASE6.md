# Phase 6 adapter experiment

The first candidate uses rank-8 LoRA with alpha 16 on the 24 mT5 decoder cross-attention query/value projections. These layers connect English generation to the encoded signing. The original model is frozen, and new LoRA layers start as an identity update. A projection-only control uses the same fresh-pose plan with a separate checkpoint. The previous 16-example publisher-pose pilot is too small for this run. Start with unaugmented fresh poses so the comparison isolates the adapter. If needed, run a separate augmentation ablation with `--noise 0.002 --missing 0.02`, which perturbs only visible finger joints and leaves anchors intact.

## 1. Prepare from Windows while GPUs are stopped

Reuse verified cached poses first. For local extraction, use only already available authorized front-view recordings named `VIDEO_NAME.mp4`, official realigned CSVs, and lists of eligible `SENTENCE_NAME` IDs. The example expects those inputs in `../phase6-input`. Store all new Phase 6 local outputs in the same `../phase6-storage` directory so the commands enforce an aggregate **2,000,000,000-byte** cap. The commands check filesystem free space too. Missing assets require separate approval and should be retrieved on the existing mounted RunPod volume. The laptop workflow does not download raw training assets or model weights.

Target 128 training and 16 validation clips after grouping. Choose at least 12 untouched final clips as a starting point and keep the final IDs fixed before training. Prefer complete 2–10 second sentences that fit 24 FPS. An optional JSON mapping from source ID to stable signer ID enables signer-disjoint grouping and requires coverage of every relevant source.

From the working clone:

```powershell
$inputDir = (Resolve-Path ../phase6-input).Path
$stage = Join-Path $env:LOCALAPPDATA 'Temp/signgpt-phase2-stage'
$py = Join-Path $stage 'cpu-venv/Scripts/python.exe'
$env:TORCH_HOME = Join-Path $stage 'ort-cache/rtmlib'
$train = Join-Path $inputDir 'how2sign_realigned_train.csv'
$test = Join-Path $inputDir 'how2sign_realigned_test.csv'
$audit = (Resolve-Path ../phase3/audit-data/fresh.jsonl).Path
$prior = (Resolve-Path ../signgpt-results/20261127T062446887049Z).Path
$store = [IO.Path]::GetFullPath((Join-Path $PWD '../phase6-storage'))
$plan = Join-Path $store 'plan-v1'
$signers = @()
if (Test-Path "$inputDir/signers.json") { $signers = @('--signers', "$inputDir/signers.json") }
& $py -B phase3/phase6.py extract $train "$inputDir/train-videos" "$inputDir/train-ids.txt" "$stage/Uni-Sign" "$store/train-poses" --dataset train --fps 24 --storage-root $store
if ($LASTEXITCODE) { throw 'Train extraction failed' }
& $py -B phase3/phase6.py extract $test "$inputDir/final-videos" "$inputDir/final-ids.txt" "$stage/Uni-Sign" "$store/final-poses" --dataset test --fps 24 --storage-root $store
if ($LASTEXITCODE) { throw 'Final extraction failed' }
& $py -B phase3/phase6.py prepare "$store/train-poses/clips.jsonl" $train $audit "$store/final-poses/clips.jsonl" $test $plan --train-limit 128 --validation-limit 16 --per-source 8 --storage-root $store @signers --seen $audit "$prior/how2sign-oracle-events.jsonl" "$prior/continuous-oracle-events.jsonl"
if ($LASTEXITCODE) { throw 'Plan preparation failed' }
& $py -B phase3/phase6.py check $plan
if ($LASTEXITCODE) { throw 'Plan verification failed' }
```

Add other previously used manifests to `--seen` if applicable. For cached fresh poses with verified official timestamps, use the same manifest schema emitted by `extract`. Publisher tracks from the selective archive downloader are supported with `--origin publisher` for a separately motivated comparison. The fresh recipe uses the same RTMW extraction and pinned Uni-Sign part loader as deployment, with fixed-cadence source frames and no filled gaps. The data plan validates official rows, durations, four group-disjoint splits, duplicate pose content, and portable track hashes. Without signer data, isolation applies at the source-video level. The pinned test CSV is checksum-verified. Existing diagnostic clips over 256 native frames are excluded from this deployment-sized diagnostic set.

Stage only committed code and the authorized portable pose plan. Set `SIGNTOCAP_VOLUME_ID` to the approved volume ID and use its configured private profile.

```powershell
$env:AWS_REQUEST_CHECKSUM_CALCULATION = 'when_required'
$env:AWS_RESPONSE_CHECKSUM_VALIDATION = 'when_required'
$s3 = @('--profile','signgpt-volume','--region','EUR-IS-1','--endpoint-url','https://s3api-eur-is-1.runpod.io/')
$volume = $env:SIGNTOCAP_VOLUME_ID
if (!$volume) { throw 'Set SIGNTOCAP_VOLUME_ID to the approved volume ID' }
$dest = "s3://$volume/signgpt-phase6"
$package = Join-Path $store 'phase6-code.tar'
& $py -B phase3/phase6.py storage $package --storage-root $store --reserve-bytes 10000000
if ($LASTEXITCODE) { throw 'Insufficient local budget for the source bundle' }
if (Test-Path -LiteralPath $package) { throw 'Code bundle already exists' }
New-Item -ItemType Directory -Force -Path $store | Out-Null
git archive --format=tar --output=$package HEAD phase2 phase3
if ($LASTEXITCODE) { throw 'Code bundle failed' }
aws s3 cp $package "$dest/phase6-code.tar" @s3
if ($LASTEXITCODE) { throw 'Code staging failed' }
aws s3 sync $plan "$dest/plan-v1/" @s3
if ($LASTEXITCODE) { throw 'Plan staging failed' }
```

### Cache misses on a separately approved Pod

The locked selection for this run contains 128 training clips from 16 recordings, 16 validation clips from four other official-train recordings, and 12 untouched final clips from six official-test recordings. It excludes 36 earlier evaluation sources. Signer metadata was unavailable, so isolation is by source recording. The staged inputs also include three eligible cached diagnostic poses. The old pilot’s publisher poses do not match the fresh training arm. Both cached annotation files matched the official deposit checksums.

Use the exact staged command below after approving a preparation session, attaching through SignToCap, and waiting for both watchdogs with at least nine minutes left. Repeat the same command in approved sessions until it reports **Verified plan** with 128 training, 16 validation, three diagnostic and 12 final clips. It resumes completed batches and only downloads and extracts missing recordings. It never launches training. Use **Stop GPU** and confirm **Exited** after each session.

The command defaults to the worker's existing ONNX Runtime GPU 1.20.2 cache. It warms up on a real source frame, then reports CUDA operators for both the detector and pose network before extracting the batch. CUDA verification failure stops the command. Existing valid batches are rechecked and kept. The old materializer used CPU and its floating-point sampler stalled on a 23.976 FPS source. The corrected sampler records verified source frame bounds and checks the exact scheduled pose count.

The runner reopens the video and decodes from frame zero when a seek is rejected, lands at the wrong timestamp, or produces an incomplete crop. Both paths enforce the 2 ms timestamp tolerance. It atomically checkpoints each validated pose, resumes already verified clips, and records failures in `materialization-failures.jsonl` while continuing other clips. It publishes the portable plan only after the exact locked IDs verify.

An official MP4 header audit found four original training clips beyond the ends of their source videos. With approval, the four were replaced by frame-verified clips from the same source recordings. The updated selection preserved source isolation and the untouched final IDs. The resulting locked plan verified all 159 examples.

```bash
cd /workspace/signgpt-phase6 && tar -xf phase6-code.tar && \
  export TORCH_HOME=/workspace/signgpt-validation/cache/rtmlib && \
  flock -n /workspace/signgpt-validation/.phase6-job.lock timeout --kill-after=10s 470s \
    /workspace/signgpt-validation/.venv-py312/bin/python -B phase3/phase6_materialize.py \
    "$PWD" /workspace/signgpt-validation/Uni-Sign
```

Official Dataverse front-view training parts `45397, 45398, 45399, 45474, 45479, 45481, 45482, 45483, 45572` are each 32,212,254,720 bytes. The final part `45396` is 21,645,045,293 bytes. The official test ZIP `13763` is 24,941,280,047 bytes. All endpoints returned exact 206 ranges in bounded probes. The train ZIP is a true multi-disk archive. The reader maps each member to its part and uses the standard ZIP decompression and CRC checks. The 26 selected source members total about 1.91 GB of compressed transfer across batches before range overhead. The largest raw member is about 82 MB and only one is kept at a time. [Official How2Sign Dataverse deposit](https://doi.org/10.34810/DATA33)

For an alternate selection:

Stage just the CSVs and ID lists under `/workspace/signgpt-phase6/inputs` if they are absent. Use one short list per batch and a new output directory for each completed batch. On the authenticated web terminal, set `PHASE6_ARCHIVE_URL` and `PHASE6_ARCHIVE_BYTES` to the approved, range-capable ZIP endpoint and its exact object size. Point `TORCH_HOME` to the existing RTMW cache with the two extracted ONNX files. For example, with the train list for the first batch:

```bash
cd /workspace/signgpt-phase6
work=/workspace/signgpt-validation
root="$PWD"
df -h /workspace
bash phase3/run-phase6.sh extract "$root/inputs/how2sign_realigned_train.csv" - \
  "$root/inputs/train-ids-01.txt" "$work/Uni-Sign" "$root/train-poses-01" \
  --dataset train --fps 24 --storage-root "$root" --transfer-mib 512 \
  --archive-url "${PHASE6_ARCHIVE_URL:?Set the approved endpoint}" \
  --archive-bytes "${PHASE6_ARCHIVE_BYTES:?Set the exact ZIP size}"
```

Repeat for a separately selected range source and IDs for `--dataset test`. Supply additional completed manifests to `phase6.py prepare` with repeated `--extra-train` or `--extra-final` flags, and use the existing volume's diagnostic and prior-run manifests. Use the same `--storage-root "$root"`. The extractor checks the mounted volume before range reads and checks again against the largest selected archive member before fetching raw media. It needs exact HTTP 206 responses, holds one raw source at a time, removes its own temporary copy after extracting that source, and stores compressed NPZ tracks. A hard process kill may leave that run's temporary directory, which counts toward the next preflight. The range path has offline ZIP tests. Live endpoints and the Pod mount are still pending verification.

## 2. Run one approved supervised GPU job

Choose any supported full GPU available on the existing volume. Use the existing `/workspace/signgpt-validation` environment with the pinned original model, patched source, PyTorch, and SacreBLEU 2.5.1. The preflight checks the detected GPU and native BF16, and reads available memory after the attached worker has loaded. The values below are conservative starting thresholds for a physical batch of one with automatic checkpointing. Actual peaks depend on sentence length and adapter method.

| Detected GPU profile | Minimum free GiB | Evidence |
| --- | ---: | --- |
| H100 SXM 80 GB | 20 | Phase 6 LoRA training and diagnostic evaluation completed. |
| A100 SXM 80 GB | 20 | Offline profile checks. Phase 6 remains experimental. |
| A100 SXM or PCIe 40 GB | 18 | Offline training and guarded attachment profile checks. Live attachment and training remain experimental. |
| L40S 48 GB | 18 | Offline profile checks. Phase 6 remains experimental. |
| RTX 4090 24 GB | 15 | CUDA pose inference was verified previously. Training remains experimental. |
| L4 24 GB | 15 | Offline profile checks. Training remains experimental. |

Approve the displayed compute plus container hourly quote, manually start that exact Pod, and attach it through SignToCap. Wait for both watchdogs and keep the webcam idle. Start the command with at least nine minutes left on the existing **15-minute Pod deadline**. Each wrapper invocation is bounded to eight minutes, including termination grace. The default training soft deadline is 420 seconds, including model and plan loading.

```bash
cd /workspace/signgpt-phase6
tar -xf phase6-code.tar
plan="$PWD/plan-v1"
state="$PWD/results/lora-v1.pt"
bash phase3/run-phase6.sh gpu-check --batch-size 1 --activation-checkpointing auto
bash phase3/run-phase6.sh train "$plan" "$state" --storage-root "$PWD" --method lora --steps 32 --batch-size 1 --accumulation 4 --activation-checkpointing auto --validate-every 4 --patience 3 --lr 0.0001 --seconds 420
```

For a larger batch, pass `--batch-size N` to both commands before starting a new recipe. The logical batch is independent of `--accumulation`. Only equal-length pose sequences share a physical batch, so temporal convolutions receive real frames throughout. The runner uses BF16 autocast, FP32 adapter weights, disables the decoder KV cache during training and can recompute decoder activations. The preflight defaults to a physical batch of one when free VRAM is under 36 GiB and enables recomputation below 32 GiB. Numerical results can vary slightly when changing physical batch size or hardware.

If the job reaches its time budget, use the same command with `--resume` during a separately approved session. Keep the recipe, logical batch size, plan, and original model fixed. For CUDA out-of-memory, the process exits and preserves the last completed state. Resume that state with `--physical-batch-size 1 --activation-checkpointing on`, or use a GPU with more free VRAM. When no update was saved, start the job without `--resume`. The same preflight applies after switching hardware. A fresh recipe requires a different checkpoint path.

AdamW uses a warmup/decay schedule and gradient clipping. The checkpoint atomically saves the completed update, optimizer and scheduler state, and best validation weights. A suspended validation resumes before the next update. For the projection control, use a separate state and substitute `--method projection --lr 0.0002`. Each candidate has a separate budget.

Estimate one session from its approved hourly rate `R`. Eight minutes of compute and container is `R × 8 / 60`, and the 15-minute cap is `R × 15 / 60`. At the earlier indicative $2.20/hour rate, those figures are about **$0.29** and **$0.55**, with shared storage and taxes separate. The full 32-step recipe includes 128 training microbatches and up to eight validation passes, so it may need multiple sessions. Measure step and validation times before budgeting a second session. The earlier H100 pilot established compatibility with the original model and a smaller job.

## 3. Evaluate, shut down and retrieve

Use remaining time only if the guarded deadline permits. Otherwise run evaluation during a separately approved session. Evaluate the diagnostic set before locking a candidate for the final set.

```bash
cd /workspace/signgpt-phase6
plan="$PWD/plan-v1"
state="$PWD/results/lora-v1.pt"
bash phase3/run-phase6.sh evaluate "$plan" "$state" "$PWD/results/lora-v1-diagnostic.json" --split diagnostic --storage-root "$PWD"
# Once the candidate and recipe are frozen:
bash phase3/run-phase6.sh evaluate "$plan" "$state" "$PWD/results/lora-v1-final.json" --split final --storage-root "$PWD"
bash phase3/run-phase6.sh export "$state" "$PWD/results/lora-v1-adapter.pt" --storage-root "$PWD"
```

The same process compares base and adapter on identical examples and reports chrF, BLEU, decode time, termination, repetition, literal numeral differences and peak GPU memory for each arm. Review sentence completeness, meaning, spelled-out numbers, named entities and unsupported content against the references and authorized videos. Keep the original model unless the locked adapter improves fresh-pose semantics and scores without meaningful regressions in numbers, names, or unsupported details.

After each job or error, click **Stop GPU** in SignToCap and verify the exact Pod is **Exited** in RunPod. Use manual **Stop** in RunPod if needed and verify shutdown. Preserve the volume. The resume checkpoint uses one saved state and one atomic-write temporary file per candidate. To retrieve approved results after shutdown, use the PowerShell variables from step 1 and list the specific artifacts that exist. Include only the adapter export, score reports and any essential log:

```powershell
$files = @('lora-v1-adapter.pt', 'lora-v1-diagnostic.json', 'lora-v1-final.json')
foreach ($name in $files) {
  $key = "signgpt-phase6/results/$name"
  $target = Join-Path $store $name
  $pending = "$target.part"
  if ((Test-Path -LiteralPath $target) -or (Test-Path -LiteralPath $pending)) { throw "Local file already exists: $name" }
  $meta = aws s3api head-object --bucket $volume --key $key @s3 | ConvertFrom-Json
  if ($LASTEXITCODE -or -not $meta.ETag) { throw "Cannot verify result size: $name" }
  & $py -B phase3/phase6.py storage $target --storage-root $store --reserve-bytes $meta.ContentLength
  if ($LASTEXITCODE) { throw "Local storage preflight failed: $name" }
  aws s3api get-object --bucket $volume --key $key --if-match $meta.ETag $pending @s3 | Out-Null
  if ($LASTEXITCODE -or (Get-Item -LiteralPath $pending).Length -ne $meta.ContentLength) { throw "Incomplete result: $name" }
  Move-Item -LiteralPath $pending -Destination $target
}
```

Budget about **160 MB** for roughly 159 compact tracks plus their portable plan copies, and about **5–10 MB** for returned artifacts per candidate, depending on logs. On RunPod allow about **225 MB plus the largest selected raw source** for pose caches, the plan, and working checkpoint space for one candidate. Run preflight against actual ZIP sizes and free bytes. Use existing allocated capacity. Storage expansion requires separate approval. Each independently approved preparation or training session has the same compute-rate formula above.

## Offline verification

CPU tests verified portable plan construction and leakage rejection, landmark augmentation, gradient flow through a small mT5, and matching resumed and uninterrupted optimizer updates. On the pinned checkpoint, the 294,912-parameter LoRA started with the same decoded tokens as the base for a short diagnostic window. CUDA materialization and the H100 trial have since completed. Reuse the verified plan and [Phase 6 measurements](../BENCHMARKS.md#phase-6-verified-run). The adapter was rejected and final evaluation remains unused.
