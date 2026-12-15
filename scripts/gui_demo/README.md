# AutoFlatten Interactive Studio — Demo Video Scripts

Reproducible scripts for capturing and rendering a narrated, closed-captioned HD (`1600×900`, 30 fps) walkthrough of the AutoFlatten Interactive Studio GUI.

## Files

- `record_demo.py` — Launches an isolated `autoflatten edit` server and drives Playwright Chromium to record lossless timestamped UI frames + `timeline.json` (with an animated pointer, click ripples, and live 3D cut-handle dragging).
- `build_demo_video.py` — Synthesizes voiceover narration (`edge-tts` Microsoft Neural voices by default, or macOS `say` offline), automatically pads static reading holds (especially across the 7-step guided tour) to match narration duration, generates `.srt` and `.vtt` subtitle sidecars, and encodes a `1600×900` H.264 + broadcast-normalized AAC MP4 with always-visible burned-in closed captions.
- `transcript.md` — Editable narration transcript for all 22 demo segments.

## Requirements

- `ffmpeg` on `PATH`
- Python packages: `playwright` (with Chromium installed), `pillow`, `numpy`, and `edge-tts` (optional if using `--tts say` on macOS)

## Usage

1. **Record lossless UI frames:**

```bash
python scripts/gui_demo/record_demo.py \
  --subject-dir /path/to/freesurfer/sub-001 \
  --subjects-dir /path/to/freesurfer \
  --work-dir /tmp/autoflatten_demo
```

2. **Synthesize voiceover, closed captions, and render MP4:**

```bash
python scripts/gui_demo/build_demo_video.py \
  --frames-dir /tmp/autoflatten_demo/demo_frames \
  --output /tmp/autoflatten_demo/autoflatten_gui_demo.mp4 \
  --tts edge-tts \
  --voice en-US-AvaMultilingualNeural
```

Pass `--tts say --voice "Zoe (Premium)"` for offline macOS synthesis, or `--embed-cc` to also attach a toggleable `mov_text` subtitle stream instead of burning captions into the bottom bar.
