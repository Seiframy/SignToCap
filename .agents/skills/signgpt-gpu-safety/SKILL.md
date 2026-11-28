---
name: signgpt-gpu-safety
description: Plan or review guarded SignToCap GPU attachment, spending, and verified RunPod shutdown.
---

- Follow the [GPU runbook](../../../phase3/LIVE-TEST.md). Require approval for the exact Pod generation, total compute and storage rate, and duration. Verify GPU, volume, available space, and authenticated SSH host key. Preserve manual attachment and both watchdogs.
- Check the remaining wall-clock Pod budget before a command. A job timeout stops the process. Use **Stop GPU** and verify **Exited** for the exact Pod after every session. Treat unverified shutdown as an active blocker before attaching anywhere else.
- Use existing secure credential handling and the authorized volume. Keep keys and private evidence out of prompts, logs, and commits.
