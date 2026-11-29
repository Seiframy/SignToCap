# Phase 2 replay results

On November 27, 2026, the frozen Uni-Sign model ran on one NVIDIA L40S with PyTorch 2.6.0 and CUDA 12.4. The source-only decoder matched the reference implementation token for token on all 32 official How2Sign clips. A preliminary comparison to the English references classified 5 outputs as preserving the main meaning, 16 as partial and 11 as wrong. The review used English text and had no ASL-qualified adjudication. [How2Sign dataset and terms](https://how2sign.github.io/)

| Evaluation arm | Timed calls | SacreBLEU | Model work p50 / p95 | Generation p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Official How2Sign clips | 32 | 18.57 | 435 / 890 ms | 403 / 855 ms |
| Six annotation-bounded sentences | 6 | 6.99 | 476 / 744 ms | 439 / 707 ms |
| Continuous replay on the same two recordings | 82 | Unavailable | 304 / 731 ms | 292 / 715 ms |

The paired arms used the same two 24 FPS pose tracks (42.9 seconds total), one beam and a 48-token limit. Replay requested updates every 500 ms and emitted 78 partials, zero finals, four buffer resets and two end-of-input uncertainty events. It skipped 4 of 87 scheduled updates (4.6%). Update lag from the latest consumed pose was 317 ms at p50 and 901 ms at p95. Normalized erasure was 0.789. Replay missed the 400 ms model-work p95 and 0.30 erasure targets. These results exclude live pose extraction, upload, UI rendering and idle-only input. They motivated keeping explicit sentence boundaries while investigating continuous captions.

## Reproduce from saved outputs

Obtain the authorized continuous input manifest through the private handoff and restore it to `phase2-analysis/continuous-inputs.jsonl`. Restore the three matching `*-events.jsonl` and `*-summary.json` pairs to `signgpt-results/20261127T062446887049Z/`. Their names start with `how2sign-oracle`, `continuous-oracle` and `continuous-replay`.

Run `python phase2-analysis/build_report.py` with ReportLab installed to regenerate the local HTML and SVG. To verify the oracle BLEU from either oracle event file, run `python phase2/score.py <events.jsonl> --bleu` with SacreBLEU 2.5.1. The logged BLEU used one mixed-case reference, 13a tokenization and exponential smoothing. [Phase 2 runbook](../phase2/RUNBOOK.md)

For later matched CPU comparisons and the adaptation decision, see [Phase 5](../phase3/PHASE5.md), [Phase 6 benchmarks](../BENCHMARKS.md#phase-6-verified-run) and [Phase 8B](../phase3/PHASE8B.md).
