---
name: signgpt-development
description: Resume SignToCap engineering from the current checkpoint, find the right code, and commit a targeted verified change.
---

1. Read [current status](../../../CURRENT_STATUS.md), then check the branch, working tree, and relevant recent commits. Reuse the recorded baseline and leave unrelated phase work alone.
2. Use [project context](../../../PROJECT_CONTEXT.md) to find the subsystem. Use the local graph for relationships and targeted source search for entry points. Verify graph results in source.
3. Follow changes through the UI, broker, and worker when they cross a request boundary. Preserve existing replay, sentence capture, and guarded attachment behavior unless the user changes their scope.
4. Run the narrow regression checks, record what remains unverified, and stage and commit only the milestone files.
