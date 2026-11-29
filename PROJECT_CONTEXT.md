# Project context

The Python desktop broker serves a plain HTML/CSS/JavaScript UI on loopback. The browser records frame timestamps, queues a bounded number of frames, and batches transport. The guarded worker receives ordered requests over authenticated SSH, extracts COCO-WholeBody poses with RTMW via ONNX Runtime, and runs the pinned Uni-Sign How2Sign pose-only model with mT5 and PyTorch. Caption validity checks reject incomplete windows and low-visibility detections. Sign & Translate commits a complete, signer-delimited window. Local browser storage holds optional recordings and evidence.

The Windows broker uses the RunPod API for Pod discovery, attachment checks and verified shutdown. A separate Windows watchdog and a detached Pod watchdog bind to the exact generation and the actual startup clock. The hard Pod limit is 15 minutes. The worker checks the GPU, mounts, checksums and provider assignment. Paid work begins after manual startup and explicit rate approval.

## Code and dependencies

| Location | Responsibility |
| --- | --- |
| [phase2](phase2/README.md) | Pinned Uni-Sign setup, selective archives, pose conversion, oracle/replay, scoring and training experiments |
| [phase3](phase3/README.md) | Desktop UI, GPU lifecycle, app/worker protocol, profiling and paired adaptation pilot |
| [phase2-analysis](phase2-analysis/README.md) | Optional report-generation utilities |

Replay uses standard-library Python and a modern browser. The Pod runtime uses the pinned [Phase 2 requirements](phase2/requirements.txt), PyTorch, NumPy, OpenCV, and the [hash-pinned CUDA ONNX Runtime wheel](phase3/requirements-cuda-benchmark.txt). Windows live attachment also uses OpenSSH. Use the prepared Linux Python 3.12 environment on the volume for CUDA pose verification and the pilot.

## Data and asset access

- Use the official [How2Sign download page](https://how2sign.github.io/#download) for train annotations and the [Uni-Sign publisher archive](https://huggingface.co/ZechengLi19/Uni-Sign) for pose archives and the pretrained checkpoint. Obtain the mT5 base weights using the pinned model preparation script. Read upstream terms before downloading or sharing assets.
- Ask the maintainer for the private evaluation bundle, original replay events, authorized warm-up frame, and prepared runtime. The checkout excludes recordings, extracted landmarks, training/evaluation texts, model weights, and rejected adapters. Restore optional resources at the paths documented in [Quickstart](QUICKSTART.md) rather than committing them.
- The pilot joins frontal clip identities and reference windows against official training annotations. Split by source recording and exclude prior evaluation sources. Source separation alone does not establish signer separation.
- Use individual credentials and approved consent/usage terms. Keep secrets in Windows Credential Manager or the appropriate private AWS/SSH store. Share only sanitized aggregate metrics through Git.
## Local code navigation

This checkout uses Graphify 0.9.121 in the ignored `.venv-graphify` and keeps its code-only index in ignored `graphify-out`. The official Codex project installer was tested in an ignored scratch directory. This version also generated a PreToolUse hook and always-on instructions, so the working project uses a small local query-only skill and the repository's own `AGENTS.md`. No hook, watcher, external backend or global settings were enabled. The PyPI wheel matched its published SHA-256. [Graphify installation and privacy](https://github.com/Graphify-Labs/graphify) · [Pinned release provenance](https://pypi.org/project/graphifyy/0.9.121/)

From the repository root, refresh manually when source changes warrant it:

```powershell
$env:GRAPHIFY_BACKEND = 'none'
$env:GRAPHIFY_QUERY_LOG_DISABLE = '1'
$env:PYTHONUTF8 = '1'
$graphify = '.venv-graphify/Scripts/graphify.exe'
& $graphify extract . --code-only --max-workers 1 --no-viz
& $graphify explain 'CaptionState'
```

| Navigation question | What worked |
| --- | --- |
| Webcam frame entry | The query found `captureFrame`, `beginCapture`, and the Python frame handlers. The frontend HTTP handoff still needed source search for `deliverFrames` and `/api/frames`. |
| Boundaries and stabilization | The graph exposed `CaptionState`, the streaming classes, and the broker import. Source confirmed that explicit Sign & Translate commits are handled separately in `UniSignBackend.commit`. |
| Adapter save and resume | The broad query surfaced pose materialization and the old pilot. Targeted `rg` found `save_state` and `optimize` directly. `graphify explain` then showed callers, restore, and pending validation. |

Use Graphify for relationships and targeted `rg` for known symbols or protocol strings. The graph did little to reduce exploration for these already familiar entry points. Verify important edges in source. The skill files passed frontmatter and link checks. This sandbox denied the Codex app-server's local state startup, so live discovery still needs a fresh task scoped to this repository. Type a `$signgpt-…` name and restart Codex if the skills do not appear.
