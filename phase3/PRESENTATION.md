# SignToCap presentation demo

Start with **Recorded replay**, then use **Prerecorded translation** to show one complete sentence with its English reference and genuine saved model output. Both work offline. Add one fresh inference demonstration only if the separately approved GPU is ready.

## Open the app

```powershell
Set-Location 'C:\Users\elzam\OneDrive - French University In Egypt\Documents\ChatGPT\Sign Gpt\.handover-sync'
python -B .\phase3\desktop.py --open
```

The research videos are in the existing SignToCap media cache. The catalog and genuine events are in ignored directories in the parent workspace. The nested checkout now discovers those files. Restart an already open app so the server reloads the catalog.

## Offline sequence and fallback

1. Select **Recorded replay → Roller derby → Play**. The footage follows the saved streaming timeline, which produced partials but zero finals. Scrub to about 16 seconds to show the English reference and the separately labeled **Saved complete-clip model output**.
2. Select **Prerecorded translation → Roller derby → Sentence 3**. Play the selected sentence, then show the English reference and saved caption. The model misread 270 as 280. The saved caption came from an earlier complete-clip inference. **Translate sentence** runs fresh inference only with a guarded GPU.
3. In **Upload Video & Translate**, choose the leagues file below and click **Inspect video** to show local playback and metadata offline.

Upload samples in `C:\Users\elzam\OneDrive - French University In Egypt\Documents\ChatGPT\Sign Gpt\.handover-sync\demo-media`:

| File | Verified H.264 video | English reference |
| --- | --- | --- |
| `fzueHkUDyhE_3-8-rgb_front.mp4` | 81 frames at 24 FPS, 3.375 s | “There are approximately 270 leagues around the world right now.” |
| `fzueHkUDyhE_1-8-rgb_front.mp4` | 166 frames at 24 FPS, 6.917 s | “We had a banked track the actually had to take from arena to arena set it up and tear it down.” |

The second row preserves the official annotation wording. Both copies match the authorized diagnostic cache hashes. Keep the clips and raw results local. Credit Duarte et al., *How2Sign*, CVPR 2021, and follow the dataset research-use terms. [How2Sign](https://how2sign.github.io/) · [Official archive](https://doi.org/10.34810/DATA33)

## Offline verification

The headless rehearsal verified replay and annotated video playback, the saved model output, upload metadata, and simulated camera previews in all three camera modes. Local HTTP tests also verified video range responses and real CPU pose extraction for the upload and an annotated sentence, with simulated translation responses. Fresh GPU inference and physical webcam tests remain pending.

## Manual GPU tests

Manually start the separately approved Pod, open SignToCap, enter the approved all-in ceiling, use **Refresh Pods**, select the exact running Pod, and click **Attach & Prepare GPU**. Complete the authenticated host-key dialog if prompted. Wait for both watchdogs and **Model warmed**. The 15-minute Pod clock and 60-second camera deadline still apply. [Guarded procedure](LIVE-TEST.md)

| Mode | Exact manual action | Expected evidence |
| --- | --- | --- |
| **Prerecorded translation** | **Roller derby → Sentence 3 → Translate sentence**. | Fresh caption or uncertainty. Compare with the separate reference and saved output. |
| **Upload Video & Translate** | Select the leagues MP4. Choose **12 FPS** for a shorter extraction or **Highest fitting rate** for 24 FPS. Click **Translate video**. | Local pose extraction, then fresh output or uncertainty. |
| **Live camera** | **Enable camera → Start Live Test**. Sign a sentence, then click **Commit sentence**. | Rolling preview and a manual commit attempt. Caption quality is unverified. |
| **Sign & Translate** | **Enable camera → 6 FPS → Start Signing**. Sign one short sentence, then click **Translate**. | A complete-window attempt and a shutdown request. |
| **Continuous Translation (experimental)** | **Enable camera → 24 FPS / 4 seconds / 750 ms → Start continuous test**. Sign two short sentences and click **Finalize sentence** after each. | Revisable provisional text, a stable prefix only with agreement, and manual finals or incomplete evidence. Try 12 FPS only if sustained drops appear and another attempt is approved. |

Prefer one upload or prerecorded translation before starting a webcam test. Use **End Test and Stop GPU** or **Stop GPU**, then verify **Exited** in RunPod. Ending a webcam test stops the Pod. Another mode may require a separately approved session. If the GPU connection fails, return to the offline sequence.

The latest local shutdown log, at 02:17:06 Cairo time on November 28, recorded a RunPod status or watchdog check failure followed by **verified stopped**. The local pending shutdown marker was absent. An older start failure recorded insufficient capacity. These records describe past sessions. Verify the current Pod state in RunPod.
