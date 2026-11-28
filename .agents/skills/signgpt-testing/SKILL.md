---
name: signgpt-testing
description: Find SignToCap regression tests and compare reproducible accuracy or latency results against existing baselines.
---

- Start with [benchmarks](../../../BENCHMARKS.md) and the nearest `phase3/test_*.py` or `phase3/test_*.cjs`. Use offline fixtures for control flow and the existing approved local runtime for inference. Run the targeted test before broader suites.
- For comparisons, keep split, clips, checkpoint, sample cadence, and decoding settings fixed except the tested variable. Report scheduled and processed frames, drops, and timing by stage. For accuracy, use the existing paired evaluator and review meaning and factual errors.
- Label simulated tests, real CPU inference, and real GPU measurements. Preserve timestamps and completeness checks. Paid testing requires separate approval and the [GPU runbook](../../../phase3/LIVE-TEST.md).
