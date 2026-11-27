# Phase 6 adapter experiment

The first candidate uses rank-8 LoRA with alpha 16 on the 24 mT5 decoder cross-attention query/value projections. These layers connect English generation to the encoded signing. The original model is frozen, and new LoRA layers start as an identity update. A projection-only control uses the same fresh-pose plan with a separate checkpoint. The previous 16-example publisher-pose pilot is too small for this run. Start with unaugmented fresh poses so the comparison isolates the adapter. If needed, run a separate augmentation ablation with `--noise 0.002 --missing 0.02`, which perturbs only visible finger joints and leaves anchors intact.

## 1. Prepare from Windows while GPUs are stopped

Use authorized whole front-view recordings with the official `VIDEO_NAME.mp4` filenames, the official realigned train and test CSVs, and lists of eligible `SENTENCE_NAME` IDs. The command expects these in `../phase6-input` beside the working clone. Prepare `train-ids.txt` from several source recordings, targeting at least 128 training and 16 validation clips after grouping, and `final-ids.txt` from test sources absent from prior runs. A first final set of 12 or more clips is a reasonable pilot target. Prefer complete 2–10 second sentences that fit 24 FPS. Keep the final IDs fixed before training. An optional JSON mapping from source ID to stable signer ID enables signer-disjoint grouping and requires coverage of every relevant source in all manifests and prior-run lists.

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
$plan = Join-Path $inputDir 'plan-v1'
$signers = @()
if (Test-Path "$inputDir/signers.json") { $signers = @('--signers', "$inputDir/signers.json") }
& $py -B phase3/phase6.py extract $train "$inputDir/train-videos" "$inputDir/train-ids.txt" "$stage/Uni-Sign" "$inputDir/train-poses" --dataset train --fps 24
if ($LASTEXITCODE) { throw 'Train extraction failed' }
& $py -B phase3/phase6.py extract $test "$inputDir/final-videos" "$inputDir/final-ids.txt" "$stage/Uni-Sign" "$inputDir/final-poses" --dataset test --fps 24
if ($LASTEXITCODE) { throw 'Final extraction failed' }
& $py -B phase3/phase6.py prepare "$inputDir/train-poses/clips.jsonl" $train $audit "$inputDir/final-poses/clips.jsonl" $test $plan --train-limit 128 --validation-limit 16 --per-source 8 @signers --seen $audit "$prior/how2sign-oracle-events.jsonl" "$prior/continuous-oracle-events.jsonl"
if ($LASTEXITCODE) { throw 'Plan preparation failed' }
& $py -B phase3/phase6.py check $plan
if ($LASTEXITCODE) { throw 'Plan verification failed' }
```

Add other previously used manifests to `--seen` if applicable. For cached fresh poses with verified official timestamps, use the same manifest schema emitted by `extract`. Publisher tracks from the selective archive downloader are supported with `--origin publisher` for a separately motivated comparison. The fresh recipe uses the same RTMW extraction and pinned Uni-Sign part loader as deployment, with fixed-cadence source frames and no filled gaps. The data plan validates official rows, durations, four group-disjoint splits, duplicate pose content, and portable track hashes. Without signer data, isolation applies at the source-video level. The pinned test CSV is checksum-verified. Existing diagnostic clips over 256 native frames are excluded from this deployment-sized diagnostic set.

Stage only committed code and the authorized portable pose plan, using the existing private volume profile:

```powershell
$env:AWS_REQUEST_CHECKSUM_CALCULATION = 'when_required'
$env:AWS_RESPONSE_CHECKSUM_VALIDATION = 'when_required'
$s3 = @('--profile','signgpt-volume','--region','EUR-IS-1','--endpoint-url','https://s3api-eur-is-1.runpod.io/')
$dest = 's3://4q8k7ibb17/signgpt-phase6'
$package = Join-Path $inputDir 'phase6-code.tar'
git archive --format=tar --output=$package HEAD phase2 phase3
if ($LASTEXITCODE) { throw 'Code bundle failed' }
aws s3 cp $package "$dest/phase6-code.tar" @s3
if ($LASTEXITCODE) { throw 'Code staging failed' }
aws s3 sync $plan "$dest/plan-v1/" @s3
if ($LASTEXITCODE) { throw 'Plan staging failed' }
```

## 2. Run one approved supervised GPU job

Use one H100 SXM 80 GB on the existing network volume as the first choice, based on the previous working H100 pilot. A supported A100 SXM 80 GB is a BF16-compatible fallback with Phase 6 performance pending. Use the existing `/workspace/signgpt-validation` environment with the pinned original model, patched source, PyTorch, and SacreBLEU 2.5.1. For planning, reserve roughly 15–40 GiB free above the attached worker's footprint. The BF16 weights are only part of memory use. Backpropagation activations, large-vocabulary logits, workspaces, and the resident worker dominate the uncertainty. Treat this as a planning range pending measured allocated and reserved peaks.

Approve the displayed compute plus container hourly quote, manually start that exact Pod, and attach it through SignToCap. Wait for both watchdogs and keep the webcam idle. Start the command with at least nine minutes left on the existing **15-minute Pod deadline**. Each wrapper invocation is bounded to eight minutes, including termination grace. The default training soft deadline is 420 seconds, including model and plan loading.

```bash
cd /workspace/signgpt-phase6
tar -xf phase6-code.tar
plan="$PWD/plan-v1"
state="$PWD/results/lora-v1.pt"
bash phase3/run-phase6.sh train "$plan" "$state" --method lora --steps 32 --accumulation 4 --validate-every 4 --patience 3 --lr 0.0001 --seconds 420
```

If the job reaches its time budget, use the same command with `--resume` during a separately approved session. Keep the recipe, plan, and original model fixed. A fresh run requires a different checkpoint path. AdamW uses a warmup/decay schedule and gradient clipping. The checkpoint atomically saves the completed update, optimizer and scheduler state, and best validation weights. A suspended validation resumes before the next update. Batch-one BF16 autocast and FP32 adapter weights limit memory, while validation loss selects the saved candidate. For the projection control, use a separate state and substitute `--method projection --lr 0.0002`. Each candidate has a separate budget.

Estimate one session from its approved hourly rate `R`. Eight minutes of compute and container is `R × 8 / 60`, and the 15-minute cap is `R × 15 / 60`. At the earlier indicative $2.20/hour rate, those figures are about **$0.29** and **$0.55**, with shared storage and taxes separate. The full 32-step recipe includes 128 training microbatches and up to eight validation passes, so it may need multiple sessions. Measure step and validation times before budgeting a second session. The earlier H100 pilot established compatibility with the original model and a smaller job.

## 3. Evaluate, shut down and retrieve

Use remaining time only if the guarded deadline permits. Otherwise run evaluation during a separately approved session. Evaluate the diagnostic set before locking a candidate for the final set.

```bash
cd /workspace/signgpt-phase6
plan="$PWD/plan-v1"
state="$PWD/results/lora-v1.pt"
bash phase3/run-phase6.sh evaluate "$plan" "$state" "$PWD/results/lora-v1-diagnostic.json" --split diagnostic
# Once the candidate and recipe are frozen:
bash phase3/run-phase6.sh evaluate "$plan" "$state" "$PWD/results/lora-v1-final.json" --split final
```

The same process compares base and adapter on identical examples and reports chrF, BLEU, decode time, termination, repetition, literal numeral differences and peak GPU memory for each arm. Review sentence completeness, meaning, spelled-out numbers, named entities and unsupported content against the references and authorized videos. Keep the original model unless the locked adapter improves fresh-pose semantics and scores without meaningful regressions in numbers, names, or unsupported details.

After each job or error, click **Stop GPU** in SignToCap and verify the exact Pod is **Exited** in RunPod. Use manual **Stop** in RunPod if needed and verify shutdown. Preserve the volume. Retrieve private scores to the local ignored workspace using the existing PowerShell profile after shutdown:

```powershell
aws s3 sync "$dest/results/" ../signgpt-results/phase6/ --exclude '*' --include '*.json' @s3
if ($LASTEXITCODE) { throw 'Result download failed' }
```

## Offline verification

CPU tests verified portable plan construction and leakage rejection, landmark augmentation, gradient flow through a small mT5, and matching resumed and uninterrupted optimizer updates. On the actual pinned checkpoint, the 294,912-parameter LoRA started with exactly the same decoded tokens as the base for a short diagnostic pose window. New authorized source recordings and an untouched final set still need to be staged. Phase 6 GPU training performance, peak memory, duration, and accuracy remain unverified.
