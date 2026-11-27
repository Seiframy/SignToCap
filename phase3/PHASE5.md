# Phase 5 translation accuracy

The evaluator uses the original pinned How2Sign checkpoint and existing paired pose audit. Four diagnostic clips from two recordings and six held-out clips from six separate recordings are scored separately. The same held-out clips appeared in earlier project evaluations, so an independent acceptance set is still needed.

## Reproduce

From the repository root, use the existing Uni-Sign inference runtime and its staged, patched upstream source. Provide the directory containing the authorized paired manifests, NPZ tracks, and `pose-audit.json`. Keep inputs and raw reports in ignored directories such as `phase3/audit-data` and `signgpt-results`.

```powershell
python -B phase3/phase5_pose_audit.py $audit --upstream $upstream
python -B phase3/phase5_compare.py $audit $upstream $assets signgpt-results/phase5-diagnostic.json --split diagnostic
python -B phase3/phase5_compare.py $audit $upstream $assets signgpt-results/phase5-heldout.json --split heldout
py -3.12 -m venv .venv-phase5-eval
& .venv-phase5-eval/Scripts/python.exe -m pip install sacrebleu==2.5.1
& .venv-phase5-eval/Scripts/python.exe -B phase3/phase5_metrics.py signgpt-results/phase5-diagnostic.json signgpt-results/phase5-diagnostic-scores.json
& .venv-phase5-eval/Scripts/python.exe -B phase3/phase5_metrics.py signgpt-results/phase5-heldout.json signgpt-results/phase5-heldout-scores.json
```

`$assets` contains `mt5-base` and `how2sign_pose_only_slt.pth`. Use new output filenames for each run. The comparison varies pose source and cadence independently, then changes only beam count on fresh 24 FPS poses. A diagnostic oracle substitutes both publisher hand blocks including confidence. All inputs use real frame indices. Clips above 256 scheduled frames use the offline oracle's deterministic whole-clip cap. The application requires a selected rate that fits its window. Median model time excludes acquisition, extraction, and transport.

## Pose findings

- All four diagnostic pairs had equal native frame counts and zero fully missing detections. Fresh 6 FPS observations retained 69–78% of the summed native fingertip path length on intervals where every observation exceeded the confidence threshold. Path length also includes extractor jitter.
- On jointly confident raw landmarks, per-clip median fingertip differences were 0.0074–0.0111 in image-normalized coordinates, compared with 0.0031–0.0035 for the body and 0.0021–0.0026 for the face subset used by Uni-Sign. After the pinned loader, hand and body distances were of comparable magnitude on the three native clips at or below 256 frames. The face distances remained smaller.
- The pinned loader uses wrist-relative hands, face-relative coordinates, and a scale from the confident body bounding box across the sentence. It zeros landmarks at confidence 0.3 or below. Each selected real frame has an active attention mask. Shoulder steps can flag suspicious jumps but cannot establish a signer switch. The pose audit does not measure landmark accuracy against ground truth.

## Diagnostic inference

| Condition | chrF | BLEU | Median model s |
| --- | ---: | ---: | ---: |
| Fresh, 6 FPS | 20.42 | 3.24 | 3.90 |
| Fresh, 24 FPS | 31.24 | 11.41 | 5.59 |
| Publisher, 6 FPS | 21.22 | 2.79 | 4.09 |
| Publisher, 24 FPS | 33.16 | 11.31 | 5.63 |
| Fresh, 24 FPS, four beams | 29.58 | 8.99 | 10.31 |
| Fresh with publisher hands, 24 FPS | 35.03 | 12.81 | 5.40 |

The hand substitution raised chrF on these four clips while still changing a reference number. Fresh 24 FPS recovered the correct entity on the numerical sentence but predicted 280 instead of 270. Publisher 24 FPS got both right. All arms missed the named entities in the aviation introduction, often adding unsupported names or organizations. Fresh 24 FPS greedy reached its token budget once. Four beams reached it twice and triggered the repetition flag once. These observations support keeping greedy decoding and testing the token budget separately. CPU timings are single observations per clip, and the two split runs briefly overlapped.

Upload Video & Translate now offers **Highest fitting rate**. It chooses the highest of 24, 12, or 6 FPS permitted by the source cadence and whole-sentence window. Select an explicit rate for a controlled comparison or shorter processing time.

## Held-out inference

| Condition | chrF | BLEU | Median model s |
| --- | ---: | ---: | ---: |
| Fresh, 6 FPS | 20.53 | 6.76 | 3.79 |
| Fresh, 24 FPS | 35.31 | 17.89 | 5.65 |
| Publisher, 6 FPS | 22.39 | 9.31 | 4.07 |
| Publisher, 24 FPS | 34.25 | 18.08 | 6.10 |
| Fresh, 24 FPS, four beams | 30.31 | 14.08 | 8.05 |

Matching cadence narrowed the publisher gap. Fresh 24 FPS scored 1.06 chrF above publisher 24 FPS and 0.19 BLEU below it. This small sample supports cadence as an important factor in the earlier gap. The fresh 24 FPS greedy captions retained more of the reference on the brow-brush and removability sentences, while the letters, portal, and several details remained wrong. A single text review still found unsupported details or omitted meaning in all six fresh 24 FPS captions. Three of six fresh 24 FPS greedy decodes reached the token limit without EOS. Four beams reached the limit on three and repeated a phrase on one. All comparisons used 48 new tokens and SacreBLEU 2.5.1 with BLEU 13a and default chrF. Rates of 12 FPS and automatic fallback were exercised for selection correctness. Quality comparisons here covered 6 and 24 FPS.

## Review and follow-up

The scored JSON includes paired text, literal numeral differences, a repeated-phrase flag, a token-budget flag and review fields. Review meaning as preserved, partial, or changed, and separately record wrong or missing numbers, named entities, and unsupported additions. The numeral flags compare digit strings after removing grouping commas. Spelled-out numbers and paraphrases require review. Spot-check unsupported additions against the video where possible, since an English reference can omit details.

Still to validate are webcam-specific pose quality, different RTMW profiles and their CUDA timing, multi-person signer tracking with identity labels, and whether higher capture rates sustain the revised pipeline without drops. These experiments need representative consented or authorized clips. Provider parity and end-to-end latency should be measured in the existing guarded GPU workflow when approved.

## Phase 5B token budgets

One warm CPU model decoded the same four cached diagnostic tracks at 24 FPS with greedy decoding and the original checkpoint. Each clip used identical sampling indices across budgets, and budget order rotated across clips.

| New token cap | chrF | BLEU | EOS / 4 | Limit without EOS / 4 | Repetition flags | Median CPU model s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 31.24 | 11.41 | 3 | 1 | 0 | 4.64 |
| 64 | 31.24 | 11.41 | 4 | 0 | 0 | 5.67 |
| 96 | 31.24 | 11.41 | 4 | 0 | 0 | 4.86 |
| 128 | 31.24 | 11.41 | 4 | 0 | 0 | 4.91 |

All four decoded captions were identical across caps. A longer budget allowed EOS on the incomplete aviation sentence, which still ended mid-thought. The incorrect 280 versus 270, the invented aviation names, and unsupported details also persisted. Timings are single observations per clip and include CPU runtime variability. Retain the **48-token** deployment default. The previously evaluated held-out set was reserved from this comparison.

Run the diagnostic command above with `--token-budgets` and a new output path, then pass that output to the same scoring command.
