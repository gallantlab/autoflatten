#!/usr/bin/env python3
"""Synthesize natural voiceover (edge-tts or macOS say), pace reading holds, generate
SRT/WebVTT sidecars, and encode a 1600x900 30fps MP4 with burned-in closed captions."""

import argparse
import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_W = 1600
OUT_H = 900
UI_H = 820
BAR_H = OUT_H - UI_H  # 80px
FPS = 30
FADE_SEC = 0.14
SAMPLE_RATE = 48000

# Per-segment pacing parameters (lead before speech, post reading pause, hold anchor before seg end)
SEGMENT_PACING = [
    {"lead": 0.35, "post_pad": 1.25, "hold_from_end": 0.05},  # 00 OVERVIEW
    {"lead": 0.55, "post_pad": 1.25, "hold_from_end": 0.05},  # 01 TOUR 1 / 7
    {"lead": 0.45, "post_pad": 1.20, "hold_from_end": 0.05},  # 02 TOUR 2 / 7
    {"lead": 0.45, "post_pad": 1.20, "hold_from_end": 0.05},  # 03 TOUR 3 / 7
    {"lead": 0.45, "post_pad": 1.25, "hold_from_end": 0.05},  # 04 TOUR 4 / 7
    {"lead": 0.45, "post_pad": 1.20, "hold_from_end": 0.05},  # 05 TOUR 5 / 7
    {"lead": 0.45, "post_pad": 1.20, "hold_from_end": 0.05},  # 06 TOUR 6 / 7
    {"lead": 0.45, "post_pad": 1.15, "hold_from_end": 1.15},  # 07 TOUR 7 / 7 (before Finish)
    {"lead": 0.35, "post_pad": 0.65, "hold_from_end": 0.05},  # 08 SINGLE HEMISPHERE
    {"lead": 0.25, "post_pad": 0.65, "hold_from_end": 0.05},  # 09 SYNCED CURSOR
    {"lead": 0.30, "post_pad": 0.75, "hold_from_end": 0.05},  # 10 EDITING CUTS
    {"lead": 0.25, "post_pad": 0.65, "hold_from_end": 0.05},  # 11 LIVE CUT EDITING
    {"lead": 0.25, "post_pad": 0.65, "hold_from_end": 0.05},  # 12 UNDO & REDO
    {"lead": 0.30, "post_pad": 0.65, "hold_from_end": 1.05},  # 13 PARCELLATION (before uncheck)
    {"lead": 0.30, "post_pad": 0.85, "hold_from_end": 0.05},  # 14 DISTORTION & LIVE QC
    {"lead": 0.30, "post_pad": 0.65, "hold_from_end": 0.05},  # 15 16K PRECISE MODE
    {"lead": 0.30, "post_pad": 0.70, "hold_from_end": 0.05},  # 16 ADVANCED MODE
    {"lead": 0.30, "post_pad": 0.65, "hold_from_end": 0.05},  # 17 REGIONAL SUB-PATCH
    {"lead": 0.45, "post_pad": 0.90, "hold_from_end": 1.15},  # 18 LOAD PATCH (while modal open)
    {"lead": 0.30, "post_pad": 0.75, "hold_from_end": 0.05},  # 19 VERSIONED EXPORT
    {"lead": 0.35, "post_pad": 0.65, "hold_from_end": 0.05},  # 20 FULL-RES NATIVE EXPORT
    {"lead": 0.25, "post_pad": 1.60, "hold_from_end": 0.05},  # 21 EXPORT COMPLETE
]


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if Path(cand).exists():
            return cand
    raise FileNotFoundError("ffmpeg not found on PATH")


def parse_transcript_md(path: Path) -> list[str]:
    """Parse numbered **NN · TITLE** blocks from transcript.md."""
    raw = path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"^\*\*(\d{2})\s*·[^\n]*\*\*(?:\s*\([^)]*\))?\s*\n(.*?)(?=\n\*\*\d{2}\s*·|\Z)",
        re.MULTILINE | re.DOTALL,
    )
    entries = {}
    for m in pattern.finditer(raw):
        idx = int(m.group(1))
        text = " ".join(line.strip() for line in m.group(2).strip().splitlines() if line.strip())
        entries[idx] = text
    if not entries:
        raise ValueError(f"No transcript segments found in {path}")
    return [entries[i] for i in sorted(entries)]


def text_for_tts(written: str) -> str:
    """Convert clean written caption text to natural spoken phonetics for TTS."""
    s = written
    replacements = [
        ("AutoFlatten", "Auto Flatten"),
        ("RIGA", "Riga"),
        ("aparc", "A-park"),
        ("Cmd+Z", "Command Z"),
        ("Cmd+Y", "Command Y"),
        ("8k", "8 K"),
        ("16k", "16 K"),
        ("QC", "Q C"),
        (" & ", " and "),
        (" / ", " "),
        ("Distortion %", "Distortion percent"),
        ("%", " percent"),
        ("Full-Res", "Full Res"),
        ('"', ""),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    return s


def read_and_trim_wav(wav_path: Path) -> tuple[np.ndarray, float]:
    """Read a 48kHz PCM WAV file and trim leading/trailing silence cleanly."""
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getframerate() == SAMPLE_RATE
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch).mean(axis=1)

    nz = np.where(np.abs(pcm) > 0.008)[0]
    if len(nz) > 0:
        margin = int(0.025 * SAMPLE_RATE)
        i0 = max(0, int(nz[0]) - margin)
        i1 = min(len(pcm), int(nz[-1]) + margin)
        pcm = pcm[i0:i1].copy()

    fade_n = min(int(0.015 * SAMPLE_RATE), len(pcm) // 4)
    if fade_n > 1:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, fade_n, dtype=np.float32)))
        pcm[:fade_n] *= ramp
        pcm[-fade_n:] *= ramp[::-1]
    return pcm, len(pcm) / SAMPLE_RATE


def synthesize_clip(
    idx: int,
    spoken_text: str,
    audio_dir: Path,
    ffmpeg_bin: str,
    tts_engine: str,
    voice: str,
    edge_tts_bin: str,
    rate: str,
    say_rate: int,
) -> tuple[np.ndarray, float]:
    audio_dir.mkdir(parents=True, exist_ok=True)
    wav_path = audio_dir / f"clip_{idx:02d}.wav"

    if tts_engine == "edge-tts":
        mp3_path = audio_dir / f"clip_{idx:02d}.mp3"
        subprocess.run(
            [
                edge_tts_bin,
                "--voice",
                voice,
                f"--rate={rate}",
                "--text",
                spoken_text,
                "--write-media",
                str(mp3_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(mp3_path),
                "-ar",
                str(SAMPLE_RATE),
                "-ac",
                "1",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    elif tts_engine == "say":
        subprocess.run(
            [
                "say",
                "-v",
                voice,
                "-r",
                str(say_rate),
                "-o",
                str(wav_path),
                f"--data-format=LEI16@{SAMPLE_RATE}",
                spoken_text,
            ],
            check=True,
        )
    else:
        raise ValueError(f"Unsupported TTS engine: {tts_engine}")

    return read_and_trim_wav(wav_path)


def wrap_two_lines(text: str, width: int = 44) -> str:
    """Wrap cue cleanly into at most 2 balanced lines without ever dropping words."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    mid = len(text) // 2
    spaces = [i for i, ch in enumerate(text) if ch == " "]
    if not spaces:
        return text
    best = min(spaces, key=lambda idx: abs(idx - mid))
    return f"{text[:best]}\n{text[best + 1:]}"


def split_into_cues(text: str, start: float, end: float, max_chars_per_cue: int = 84):
    """Split a narration segment into balanced 1-2 line closed-caption cues."""
    dur = max(0.2, end - start)
    if len(text) <= max_chars_per_cue:
        return [(start, end, wrap_two_lines(text))]

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    for sent in sentences:
        if len(sent) <= max_chars_per_cue:
            chunks.append(sent)
        else:
            mid = len(sent) // 2
            cands = [m.end() for m in re.finditer(r"[,;:]\s+|\s+—\s+", sent)]
            if cands:
                best = min(cands, key=lambda pos: abs(pos - mid))
                left = sent[:best].strip()
                right = sent[best:].strip()
                if len(left) >= 20 and len(right) >= 20:
                    chunks.extend([left, right])
                    continue
            sp = sent.rfind(" ", 0, mid + 8)
            if sp == -1:
                sp = sent.find(" ", mid)
            if sp != -1:
                chunks.extend([sent[:sp].strip(), sent[sp:].strip()])
            else:
                chunks.append(sent)

    merged = []
    for ch in chunks:
        if merged and len(merged[-1]) + 1 + len(ch) <= max_chars_per_cue:
            merged[-1] = f"{merged[-1]} {ch}"
        else:
            merged.append(ch)

    weights = [len(c) + (10 if c.endswith(".") else 0) for c in merged]
    total_w = sum(weights)
    cues = []
    cur = start
    for idx_c, (ch, w) in enumerate(zip(merged, weights)):
        c_end = end if idx_c == len(merged) - 1 else cur + dur * (w / total_w)
        cues.append((cur, c_end, wrap_two_lines(ch)))
        cur = c_end
    return cues


def fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def hex_to_rgb(h: str):
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def load_font(candidates, size: int, index: int = 0):
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=index)
            except Exception:
                try:
                    return ImageFont.truetype(path, size=size)
                except Exception:
                    continue
    return ImageFont.load_default()


FONT_BADGE = load_font(
    [
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    size=13,
    index=1,
)
FONT_CC_1LINE = load_font(
    [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    size=23,
    index=0,
)
FONT_CC_2LINE = load_font(
    [
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ],
    size=21,
    index=0,
)
FONT_TIME = load_font(
    [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ],
    size=13,
    index=0,
)


def fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def render_cc_bar(badge: str, color_hex: str, cc_text: str) -> Image.Image:
    """Render static 1600x80 RGB bottom bar with chapter badge pill + live closed caption."""
    img = Image.new("RGBA", (OUT_W, BAR_H), (7, 12, 22, 255))
    draw = ImageDraw.Draw(img)
    draw.line([(0, 0), (OUT_W, 0)], fill=(30, 41, 59, 255), width=1)

    r, g, b = hex_to_rgb(color_hex)
    badge_txt = badge.upper()
    bbox_b = draw.textbbox((0, 0), badge_txt, font=FONT_BADGE)
    bw = bbox_b[2] - bbox_b[0]
    bh = bbox_b[3] - bbox_b[1]

    pad_x = 12
    pill_h = 30
    pill_w = bw + pad_x * 2
    pill_x = 24
    pill_y = (BAR_H - pill_h) // 2 + 2

    bg_r, bg_g, bg_b = 7, 12, 22
    alpha = 0.20
    fill_rgb = (
        int(bg_r * (1.0 - alpha) + r * alpha),
        int(bg_g * (1.0 - alpha) + g * alpha),
        int(bg_b * (1.0 - alpha) + b * alpha),
        255,
    )
    border_alpha = 0.78
    border_rgb = (
        int(bg_r * (1.0 - border_alpha) + r * border_alpha),
        int(bg_g * (1.0 - border_alpha) + g * border_alpha),
        int(bg_b * (1.0 - border_alpha) + b * border_alpha),
        255,
    )
    draw.rounded_rectangle(
        [pill_x, pill_y, pill_x + pill_w, pill_y + pill_h],
        radius=7,
        fill=fill_rgb,
        outline=border_rgb,
        width=2,
    )

    tr = min(255, int(r * 0.45 + 255 * 0.55))
    tg = min(255, int(g * 0.45 + 255 * 0.55))
    tb = min(255, int(b * 0.45 + 255 * 0.55))
    tx_b = pill_x + (pill_w - bw) // 2 - bbox_b[0]
    ty_b = pill_y + (pill_h - bh) // 2 - bbox_b[1]
    draw.text((tx_b, ty_b), badge_txt, font=FONT_BADGE, fill=(tr, tg, tb, 255))

    lines = [ln.strip() for ln in cc_text.splitlines() if ln.strip()]
    area_x0 = pill_x + pill_w + 22
    area_x1 = OUT_W - 122
    area_w = area_x1 - area_x0

    font_c = FONT_CC_1LINE if len(lines) == 1 else FONT_CC_2LINE
    single_line = " ".join(lines)
    bb_single = draw.textbbox((0, 0), single_line, font=FONT_CC_1LINE)
    if (bb_single[2] - bb_single[0]) <= area_w - 24:
        lines = [single_line]
        font_c = FONT_CC_1LINE
    else:
        max_lw = max(
            draw.textbbox((0, 0), ln, font=font_c)[2] - draw.textbbox((0, 0), ln, font=font_c)[0]
            for ln in lines
        )
        if max_lw > area_w:
            font_c = load_font(
                [
                    "/System/Library/Fonts/SFNS.ttf",
                    "/System/Library/Fonts/HelveticaNeue.ttc",
                    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                ],
                size=18,
                index=0,
            )

    if len(lines) == 1:
        bb = draw.textbbox((0, 0), lines[0], font=font_c)
        lh = bb[3] - bb[1]
        tx = area_x0 - bb[0]
        ty = (BAR_H - lh) // 2 + 2 - bb[1]
        draw.text((tx, ty), lines[0], font=font_c, fill=(248, 250, 252, 255))
    else:
        line_gap = 7
        bbs = [draw.textbbox((0, 0), ln, font=font_c) for ln in lines]
        heights = [bb[3] - bb[1] for bb in bbs]
        total_h = sum(heights) + line_gap * (len(lines) - 1)
        cur_y = (BAR_H - total_h) // 2 + 2
        for ln, bb, lh in zip(lines, bbs, heights):
            tx = area_x0 - bb[0]
            ty = cur_y - bb[1]
            draw.text((tx, ty), ln, font=font_c, fill=(248, 250, 252, 255))
            cur_y += lh + line_gap

    return img.convert("RGB")


def draw_dynamic_bar(base_bar: Image.Image, t: float, total_dur: float) -> np.ndarray:
    bar = base_bar.copy()
    draw = ImageDraw.Draw(bar)

    frac = max(0.0, min(1.0, t / max(total_dur, 1e-6)))
    prog_w = int(round(OUT_W * frac))
    if prog_w > 0:
        draw.rectangle([0, 0, prog_w, 3], fill=(56, 189, 248))
        tip_x0 = max(0, prog_w - 6)
        draw.rectangle([tip_x0, 0, prog_w, 3], fill=(125, 211, 252))

    tc = f"{fmt_mmss(t)} / {fmt_mmss(total_dur)}"
    bbox_t = draw.textbbox((0, 0), tc, font=FONT_TIME)
    tw = bbox_t[2] - bbox_t[0]
    th = bbox_t[3] - bbox_t[1]
    tx = OUT_W - 24 - tw - bbox_t[0]
    ty = (BAR_H - th) // 2 + 2 - bbox_t[1]
    draw.text((tx, ty), tc, font=FONT_TIME, fill=(100, 116, 139))
    return np.asarray(bar, dtype=np.uint8)


def load_ui_frame(path: Path) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (OUT_W, UI_H):
        im = im.resize((OUT_W, UI_H), Image.Resampling.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


def parse_args():
    default_transcript = Path(__file__).resolve().parent / "transcript.md"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--frames-dir",
        required=True,
        type=Path,
        help="Directory containing captured PNG frames and timeline.json from record_demo.py",
    )
    p.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output MP4 path (sidecar .srt and .vtt are written alongside)",
    )
    p.add_argument(
        "--transcript",
        type=Path,
        default=default_transcript,
        help="Markdown transcript file (default: scripts/gui_demo/transcript.md)",
    )
    p.add_argument(
        "--audio-dir",
        type=Path,
        default=None,
        help="Directory for intermediate synthesized clips (default: <frames-dir>/../demo_audio)",
    )
    p.add_argument(
        "--tts",
        choices=("edge-tts", "say"),
        default="edge-tts",
        help="TTS engine: edge-tts (Microsoft Neural, default) or say (macOS offline)",
    )
    p.add_argument(
        "--voice",
        default="en-US-AvaMultilingualNeural",
        help="TTS voice name (e.g., en-US-AvaMultilingualNeural, en-US-AndrewMultilingualNeural, or 'Zoe (Premium)')",
    )
    p.add_argument(
        "--edge-tts-bin",
        default="edge-tts",
        help="Path to edge-tts CLI binary (default: edge-tts on PATH)",
    )
    p.add_argument(
        "--rate",
        default="-3%",
        help="edge-tts speaking rate adjustment (default: -3%%)",
    )
    p.add_argument(
        "--say-rate",
        type=int,
        default=172,
        help="macOS say speaking rate in WPM (default: 172)",
    )
    p.add_argument(
        "--embed-cc",
        action="store_true",
        help="Also embed a toggleable mov_text English subtitle stream inside the MP4",
    )
    return p.parse_args()


def main():
    args = parse_args()
    ffmpeg_bin = find_ffmpeg()
    frames_dir = args.frames_dir.resolve()
    out_mp4 = args.output.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    srt_path = out_mp4.with_suffix(".srt")
    vtt_path = out_mp4.with_suffix(".vtt")
    audio_dir = (
        args.audio_dir.resolve()
        if args.audio_dir
        else (frames_dir.parent / f"demo_audio_{args.tts}")
    )

    tl = json.loads((frames_dir / "timeline.json").read_text())
    frames = tl["frames"]
    captions = tl["captions"]
    orig_total = float(tl["duration"])

    cc_texts = parse_transcript_md(args.transcript.resolve())
    assert len(cc_texts) == len(captions) == len(SEGMENT_PACING), (
        f"Segment count mismatch: transcript={len(cc_texts)}, "
        f"timeline={len(captions)}, pacing={len(SEGMENT_PACING)}"
    )

    print(
        f"Synthesizing {len(cc_texts)} narration clips via {args.tts} ({args.voice})...",
        flush=True,
    )
    clips = []
    for idx, written in enumerate(cc_texts):
        spoken = text_for_tts(written)
        pcm, dur = synthesize_clip(
            idx=idx,
            spoken_text=spoken,
            audio_dir=audio_dir,
            ffmpeg_bin=ffmpeg_bin,
            tts_engine=args.tts,
            voice=args.voice,
            edge_tts_bin=args.edge_tts_bin,
            rate=args.rate,
            say_rate=args.say_rate,
        )
        clips.append((pcm, dur))
        print(f"  clip {idx:02d}: {dur:5.2f}s | {captions[idx]['badge']}", flush=True)

    # Build time-warped segments, audio placements, SRT cues, and burned-in CC spans
    segments = []
    audio_placements = []
    all_srt_cues = []
    cc_spans = []
    out_cursor = 0.0

    if captions[0]["start"] > 0.0:
        d0 = float(captions[0]["start"])
        segments.append(
            {
                "kind": "play",
                "out_start": out_cursor,
                "out_end": out_cursor + d0,
                "orig_start": 0.0,
                "orig_end": d0,
            }
        )
        out_cursor += d0

    for i, (cap, pace, cc_txt, (pcm, clip_dur)) in enumerate(
        zip(captions, SEGMENT_PACING, cc_texts, clips)
    ):
        orig_start = float(cap["start"])
        orig_end = float(cap["end"]) if cap["end"] is not None else orig_total
        orig_dur = max(0.05, orig_end - orig_start)

        lead = float(pace["lead"])
        post_pad = float(pace["post_pad"])
        hold_from_end = min(float(pace["hold_from_end"]), orig_dur * 0.45)

        needed_dur = lead + clip_dur + post_pad
        extra_hold = max(0.0, needed_dur - orig_dur)

        seg_out_start = out_cursor
        hold_orig_t = max(orig_start + 0.05, orig_end - hold_from_end)

        dur_a = hold_orig_t - orig_start
        if dur_a > 0:
            segments.append(
                {
                    "kind": "play",
                    "out_start": out_cursor,
                    "out_end": out_cursor + dur_a,
                    "orig_start": orig_start,
                    "orig_end": hold_orig_t,
                }
            )
            out_cursor += dur_a

        if extra_hold > 0:
            segments.append(
                {
                    "kind": "hold",
                    "out_start": out_cursor,
                    "out_end": out_cursor + extra_hold,
                    "orig_t": hold_orig_t,
                }
            )
            out_cursor += extra_hold

        dur_c = orig_end - hold_orig_t
        if dur_c > 0:
            segments.append(
                {
                    "kind": "play",
                    "out_start": out_cursor,
                    "out_end": out_cursor + dur_c,
                    "orig_start": hold_orig_t,
                    "orig_end": orig_end,
                }
            )
            out_cursor += dur_c

        seg_out_end = out_cursor
        voice_start = seg_out_start + lead
        voice_end = min(seg_out_end - 0.05, voice_start + clip_dur + 0.15)
        audio_placements.append((voice_start, pcm))

        cues = split_into_cues(cc_txt, voice_start, voice_end)
        all_srt_cues.extend(cues)

        for ci, (t0, t1, txt) in enumerate(cues):
            span_start = 0.0 if (i == 0 and ci == 0) else (seg_out_start if ci == 0 else t0)
            span_end = seg_out_end if ci == len(cues) - 1 else t1
            cc_spans.append(
                {
                    "start": span_start,
                    "end": span_end,
                    "badge": cap["badge"],
                    "color": cap["color"],
                    "text": txt,
                }
            )

    total_out_dur = out_cursor

    # Verify 100% word preservation and write SRT & VTT sidecars
    expected_words = " ".join(cc_texts).split()
    actual_words = " ".join(c[2].replace("\n", " ") for c in all_srt_cues).split()
    assert expected_words == actual_words, "Closed-caption word mismatch!"

    srt_lines = [
        f"{n}\n{fmt_srt_time(t0)} --> {fmt_srt_time(t1)}\n{txt}\n"
        for n, (t0, t1, txt) in enumerate(all_srt_cues, start=1)
    ]
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    vtt_lines = ["WEBVTT\n"] + [
        f"{fmt_srt_time(t0).replace(',', '.')} --> {fmt_srt_time(t1).replace(',', '.')}\n{txt}\n"
        for t0, t1, txt in all_srt_cues
    ]
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    print(f"Wrote {len(all_srt_cues)} cues ({len(actual_words)} words) to SRT/VTT", flush=True)

    # Assemble & normalize master 48kHz audio track
    total_samples = int(np.ceil((total_out_dur + 0.25) * SAMPLE_RATE))
    master = np.zeros(total_samples, dtype=np.float32)
    for start_sec, pcm in audio_placements:
        s0 = int(round(start_sec * SAMPLE_RATE))
        s1 = min(total_samples, s0 + len(pcm))
        if s1 > s0:
            master[s0:s1] += pcm[: s1 - s0]
    peak = float(np.max(np.abs(master))) if len(master) else 1.0
    if peak > 0.95:
        master *= 0.95 / peak

    raw_wav = audio_dir / "master_raw.wav"
    norm_m4a = audio_dir / "master_norm.m4a"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes((np.clip(master, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())

    print("Normalizing voiceover loudness and encoding AAC audio track...", flush=True)
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            "highpass=f=75,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ac",
            "2",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(norm_m4a),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    # Pre-render static burned-in CC bottom bars
    cc_bars = [render_cc_bar(s["badge"], s["color"], s["text"]) for s in cc_spans]

    def map_orig_t(t: float) -> float:
        for seg in segments:
            if seg["out_start"] <= t <= seg["out_end"] + 1e-6:
                if seg["kind"] == "hold":
                    return seg["orig_t"]
                return seg["orig_start"] + (t - seg["out_start"])
        last = segments[-1]
        return last["orig_t"] if last["kind"] == "hold" else last["orig_end"]

    total_out_frames = int(round(total_out_dur * FPS))
    tmp_mp4 = out_mp4.with_name(f".{out_mp4.stem}.tmp.mp4")

    ffmpeg_cmd = [
        ffmpeg_bin,
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{OUT_W}x{OUT_H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(norm_m4a),
    ]
    if args.embed_cc:
        ffmpeg_cmd += ["-i", str(srt_path)]
    ffmpeg_cmd += ["-map", "0:v:0", "-map", "1:a:0"]
    if args.embed_cc:
        ffmpeg_cmd += [
            "-map",
            "2:0",
            "-c:s",
            "mov_text",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:0",
            "title=English (CC)",
            "-disposition:s:0",
            "default",
        ]
    ffmpeg_cmd += [
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-metadata:s:a:0",
        "language=eng",
        "-shortest",
        "-movflags",
        "+faststart",
        str(tmp_mp4),
    ]

    print(f"Encoding {total_out_frames} frames ({total_out_dur:.2f}s @ {FPS}fps)...", flush=True)
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    frame_ts = np.array([float(f["t"]) for f in frames], dtype=np.float64)
    cached_f_idx = -1
    cached_ui_arr = None
    canvas = np.empty((OUT_H, OUT_W, 3), dtype=np.uint8)
    span_idx = 0

    try:
        for out_i in range(total_out_frames):
            t = out_i / FPS
            orig_t = map_orig_t(t)
            f_idx = int(np.searchsorted(frame_ts, orig_t, side="right")) - 1
            f_idx = max(0, min(len(frames) - 1, f_idx))
            if f_idx != cached_f_idx:
                cached_ui_arr = load_ui_frame(frames_dir / frames[f_idx]["file"])
                cached_f_idx = f_idx

            while span_idx + 1 < len(cc_spans) and t >= cc_spans[span_idx + 1]["start"]:
                span_idx += 1

            sp = cc_spans[span_idx]
            dt_in = t - sp["start"]
            if span_idx > 0 and 0.0 <= dt_in < FADE_SEC:
                alpha = dt_in / FADE_SEC
                blended = Image.blend(cc_bars[span_idx - 1], cc_bars[span_idx], alpha)
                bar_arr = draw_dynamic_bar(blended, t, total_out_dur)
            else:
                bar_arr = draw_dynamic_bar(cc_bars[span_idx], t, total_out_dur)

            canvas[:UI_H, :, :] = cached_ui_arr
            canvas[UI_H:, :, :] = bar_arr
            proc.stdin.write(canvas.tobytes())

            if out_i % (FPS * 25) == 0:
                print(f"  encoded {t:5.1f}s / {total_out_dur:5.1f}s...", flush=True)
    finally:
        proc.stdin.close()
        ret = proc.wait()

    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with code {ret}")

    tmp_mp4.replace(out_mp4)
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"Done! Wrote {out_mp4} ({size_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
