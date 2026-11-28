---
name: signgpt-training
description: Prepare reproducible Uni-Sign adapter experiments and evaluate them without contaminating SignToCap's locked final split.
---

- Follow the [Phase 6 runbook](../../../phase3/PHASE6.md). Reuse the verified source-disjoint pose plan and its cached inputs. Confirm plan hashes and frame coverage before training.
- Keep original weights read-only. Record the recipe, immutable plan, base identity, and resume checkpoint. Use validation to choose a checkpoint and diagnostics to compare candidates. Keep final evaluation untouched until a candidate is frozen.
- Compare against the pretrained model on identical inputs. Review chrF, BLEU, meaning, numbers, and unsupported text. The Phase 6 LoRA was rejected. See [benchmarks](../../../BENCHMARKS.md) before proposing another run. Obtain separate approval before any paid run or storage increase.
