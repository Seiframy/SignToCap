# Current status

| Status | Result |
| --- | --- |
| Verified on GPU | Pretrained Uni-Sign produced captions on complete prerecorded ASL. The RTX 4090 used CUDA for both pose stages. Sign & Translate processed all 48 scheduled frames in its recorded test. |
| Verified on H100 | Eight-step pose-projection adaptation and paired held-out scoring completed. The fresh-pose score fell, so the adapter was rejected and the pretrained checkpoint retained. |
| Verified locally | Sign & Translate overlaps capture, transport, and pose extraction. Ordered delivery, gap rejection, and drain-before-commit were checked locally. |
| Phase 4 offline | Upload metadata, local sampling, guarded pose handoff, and 6/12/24 FPS negotiation and scheduling are implemented. Real CPU inference ran on one authorized clip. The full upload UI against a live worker and sustained higher FPS webcam capture remain pending. |
| Unverified | Remote latency of the overlapping implementation, sustained higher-FPS capture, reliable window boundaries in continuous use, and broad webcam translation accuracy. |

The recorded webcam sentence produced an incorrect paraphrase of the intended question despite healthy transport. Use [Benchmarks](BENCHMARKS.md) for the numbers and [Next steps](NEXT_STEPS.md) for the engineering backlog.

Phase 5 added an upload option for the highest supported rate that fits a complete sentence. In the six-clip CPU comparison, fresh 24 FPS improved chrF from 20.53 to 35.31 versus 6 FPS. Important meaning errors and token-limit hits persisted. See [Phase 5 results and reproduction](phase3/PHASE5.md).

Phase 5B retained 48 output tokens after all four tested budgets produced identical diagnostic captions. Phase 6 verified 159 dataset examples, CUDA materialization at about 65–70 FPS, and H100 rank-8 LoRA training. The adapter scored below the original model on diagnostics and was rejected. The original pretrained Uni-Sign remains deployed and the final set remains untouched. See [benchmarks](BENCHMARKS.md#phase-6-verified-run) and [the supervised runbook](phase3/PHASE6.md).

Phase 7 added a pose-only boundary detector and offline replay evaluator. The conservative setting retained annotated time in bounded windows and missed all six reference ends on two development recordings. Manual Sign & Translate remains the app path. See [Phase 7 evaluation](phase2/PHASE7.md).

Phase 8A added an offline continuous re-translation engine and verified its scheduling and caption revisions with scripted outputs on authorized development poses. The 24 FPS simulation preserved evidence for all frames and finalized five of six annotated segments. The remaining segment exceeded the frame cap. See [Phase 8A](phase2/PHASE8A.md).

Phase 8B connected the engine to the guarded worker and added an experimental continuous camera mode. Frozen-model CPU replay matched complete-clip and annotated-final captions on two excerpts, with material accuracy errors. Guarded CUDA and webcam validation remain pending. See [Phase 8B](phase3/PHASE8B.md).
