#!/usr/bin/env python3
"""Record a lossless-frame walkthrough of AutoFlatten Interactive Studio via Playwright."""

import argparse
import base64
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

VIEWPORT_W = 1600
VIEWPORT_H = 820
REC_W = 1600
REC_H = 820

INIT_SCRIPT = r"""
(() => {
  // 1. Track 3D cut handle screen positions drawn onto #hud3dCanvas
  window.__demoHandles = {};
  const origFillText = CanvasRenderingContext2D.prototype.fillText;
  CanvasRenderingContext2D.prototype.fillText = function(text, x, y, ...rest) {
    try {
      if (this && this.canvas && this.canvas.id === "hud3dCanvas") {
        const s = String(text).trim();
        if (/^\d+$/.test(s)) {
          window.__demoHandles[s] = { x: Number(x), y: Number(y), t: performance.now() };
        }
      }
    } catch (_) {}
    return origFillText.call(this, text, x, y, ...rest);
  };

  // 2. Inject crisp, subtle custom cursor + click ripple for the demo movie
  function installCursor() {
    if (document.getElementById("__demoCursor")) return;
    const style = document.createElement("style");
    style.textContent = `
      #__demoCursor {
        position: fixed;
        top: 0;
        left: 0;
        width: 24px;
        height: 24px;
        pointer-events: none;
        z-index: 2147483647;
        transform: translate3d(-100px, -100px, 0);
        filter: drop-shadow(0 2px 4px rgba(0, 0, 0, 0.72));
        transition: opacity 0.15s ease;
      }
      .__demoRipple {
        position: fixed;
        width: 14px;
        height: 14px;
        margin-left: -7px;
        margin-top: -7px;
        border-radius: 50%;
        border: 2.5px solid #38bdf8;
        background: rgba(56, 189, 248, 0.22);
        pointer-events: none;
        z-index: 2147483646;
        animation: __demoRippleAnim 0.42s ease-out forwards;
      }
      @keyframes __demoRippleAnim {
        0% { transform: scale(0.5); opacity: 0.95; }
        100% { transform: scale(3.0); opacity: 0; }
      }
    `;
    document.head.appendChild(style);

    const cur = document.createElement("div");
    cur.id = "__demoCursor";
    cur.innerHTML = `<svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M4.2 2.4L18.8 12.2L12.1 13.5L15.1 19.7L12.6 20.9L9.6 14.7L4.8 18.7L4.2 2.4Z"
            fill="#0f172a" stroke="#ffffff" stroke-width="1.7" stroke-linejoin="round"/>
    </svg>`;
    document.body.appendChild(cur);

    window.addEventListener("mousemove", (e) => {
      cur.style.transform = `translate3d(${e.clientX - 4}px, ${e.clientY - 2}px, 0)`;
    }, { capture: true, passive: true });

    window.addEventListener("mousedown", (e) => {
      const r = document.createElement("div");
      r.className = "__demoRipple";
      r.style.left = `${e.clientX}px`;
      r.style.top = `${e.clientY}px`;
      document.body.appendChild(r);
      setTimeout(() => r.remove(), 460);
    }, { capture: true, passive: true });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", installCursor);
  } else {
    installCursor();
  }
})();
"""


class DemoRecorder:
    def __init__(self, page, cdp, frames_dir: Path):
        self.page = page
        self.cdp = cdp
        self.frames_dir = frames_dir
        self.frames = []
        self.captions = []
        self.recording = False
        self.t0 = None
        self.cur_x = VIEWPORT_W * 0.5
        self.cur_y = VIEWPORT_H * 0.5
        self._frame_idx = 0

    def _on_frame(self, params):
        session_id = params["sessionId"]
        try:
            self.cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
        except Exception:
            pass
        if not self.recording:
            return
        now = time.monotonic()
        if self.t0 is None:
            self.t0 = now
        rel_t = now - self.t0
        fname = f"frame_{self._frame_idx:05d}.png"
        self._frame_idx += 1
        data = base64.b64decode(params["data"])
        (self.frames_dir / fname).write_bytes(data)
        self.frames.append({"file": fname, "t": rel_t})

    def start(self):
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.cdp.on("Page.screencastFrame", self._on_frame)
        self.t0 = time.monotonic()
        self.recording = True
        fname = f"frame_{self._frame_idx:05d}.png"
        self._frame_idx += 1
        raw_png = self.page.screenshot(type="png")
        (self.frames_dir / fname).write_bytes(raw_png)
        self.frames.append({"file": fname, "t": 0.0, "full_dpr": True})
        self.cdp.send(
            "Page.startScreencast",
            {
                "format": "png",
                "maxWidth": REC_W,
                "maxHeight": REC_H,
                "everyNthFrame": 1,
            },
        )

    def stop(self):
        end_t = self.now()
        fname = f"frame_{self._frame_idx:05d}.png"
        self._frame_idx += 1
        raw_png = self.page.screenshot(type="png")
        (self.frames_dir / fname).write_bytes(raw_png)
        self.frames.append({"file": fname, "t": end_t, "full_dpr": True})
        self.recording = False
        try:
            self.cdp.send("Page.stopScreencast")
        except Exception:
            pass
        if self.captions and self.captions[-1]["end"] is None:
            self.captions[-1]["end"] = end_t
        return end_t

    def now(self) -> float:
        return 0.0 if self.t0 is None else (time.monotonic() - self.t0)

    def set_caption(self, badge: str, text: str, color: str = "#38bdf8"):
        t = self.now()
        if self.captions and self.captions[-1]["end"] is None:
            self.captions[-1]["end"] = t
        self.captions.append(
            {
                "start": t,
                "end": None,
                "badge": badge,
                "color": color,
                "text": text,
            }
        )
        print(f"[{t:6.2f}s] [{badge}] {text}", flush=True)

    def wait(self, sec: float):
        deadline = time.monotonic() + sec
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            self.page.wait_for_timeout(min(50, int(rem * 1000) + 1))

    def smooth_move(self, tx: float, ty: float, duration: float = 0.42):
        sx, sy = self.cur_x, self.cur_y
        steps = max(8, int(duration * 50))
        dt_ms = max(8, int((duration * 1000) / steps))
        for i in range(1, steps + 1):
            u = i / steps
            e = u * u * (3.0 - 2.0 * u)
            nx = sx + (tx - sx) * e
            ny = sy + (ty - sy) * e
            self.page.mouse.move(nx, ny)
            self.cur_x, self.cur_y = nx, ny
            self.page.wait_for_timeout(dt_ms)

    def smooth_click(self, selector: str, duration: float = 0.42, pause: float = 0.25):
        loc = self.page.locator(selector).first
        loc.scroll_into_view_if_needed()
        self.page.wait_for_timeout(60)
        box = loc.bounding_box()
        if not box:
            raise RuntimeError(f"Element not visible for click: {selector}")
        tx = box["x"] + box["width"] * 0.5
        ty = box["y"] + box["height"] * 0.5
        self.smooth_move(tx, ty, duration=duration)
        self.page.mouse.down()
        self.page.wait_for_timeout(75)
        self.page.mouse.up()
        if pause > 0:
            self.wait(pause)
        return box

    def smooth_drag(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        move_dur: float = 0.4,
        drag_dur: float = 0.9,
    ):
        self.smooth_move(x0, y0, duration=move_dur)
        self.page.mouse.down()
        self.page.wait_for_timeout(90)
        steps = max(14, int(drag_dur * 50))
        dt_ms = max(10, int((drag_dur * 1000) / steps))
        for i in range(1, steps + 1):
            u = i / steps
            e = u * u * (3.0 - 2.0 * u)
            nx = x0 + (x1 - x0) * e
            ny = y0 + (y1 - y0) * e
            self.page.mouse.move(nx, ny)
            self.cur_x, self.cur_y = nx, ny
            self.page.wait_for_timeout(dt_ms)
        self.page.wait_for_timeout(60)
        self.page.mouse.up()

    def wait_ready(self, timeout: float = 25.0, min_settle: float = 0.35):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            state = self.page.evaluate(
                """() => {
                  const pill = document.getElementById("statusPill");
                  const txt = document.getElementById("statusText");
                  const btn = document.getElementById("btnExportFlat");
                  return {
                    ready: pill ? pill.classList.contains("ready") : false,
                    text: txt ? txt.textContent.trim() : "",
                    exportBusy: btn ? btn.disabled : false,
                  };
                }"""
            )
            if state["ready"] and state["text"] == "Ready" and not state["exportBusy"]:
                self.wait(min_settle)
                return True
            self.page.wait_for_timeout(80)
        return False


def wait_server_up(url: str, server_proc, log_path: Path, timeout: float = 90.0) -> str:
    """Wait for the GUI server to print its tokenized URL and respond."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rc = server_proc.poll()
        if rc is not None:
            out = log_path.read_text() if log_path.exists() else ""
            raise RuntimeError(f"Server exited early with code {rc}:\n{out}")
        if log_path.exists():
            txt = log_path.read_text()
            for line in txt.splitlines():
                if "Serving http://" in line:
                    return line.split("Serving ", 1)[1].strip()
        time.sleep(0.3)
    out = log_path.read_text() if log_path.exists() else ""
    raise RuntimeError(f"Server timed out after {timeout}s:\n{out}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--subject-dir",
        required=True,
        type=Path,
        help="Path to the FreeSurfer subject directory (e.g., .../freesurfer/sub-001)",
    )
    p.add_argument(
        "--subjects-dir",
        type=Path,
        default=None,
        help="FreeSurfer SUBJECTS_DIR containing fsaverage (defaults to subject parent)",
    )
    p.add_argument(
        "--work-dir",
        required=True,
        type=Path,
        help="Working directory where demo_frames/, demo_exports/, and logs are written",
    )
    p.add_argument(
        "--seed-patches-dir",
        type=Path,
        default=None,
        help="Optional directory with existing .patch.3d files copied into demo_exports/ for Load Patch",
    )
    p.add_argument(
        "--port",
        type=int,
        default=8791,
        help="Port for the temporary AutoFlatten GUI server (default: 8791)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    subject_dir = args.subject_dir.resolve()
    subjects_dir = (
        args.subjects_dir.resolve() if args.subjects_dir else subject_dir.parent
    )
    work_dir = args.work_dir.resolve()
    frames_dir = work_dir / "demo_frames"
    export_dir = work_dir / "demo_exports"
    base_url = f"http://127.0.0.1:{args.port}"

    if frames_dir.exists():
        shutil.rmtree(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    if args.seed_patches_dir and args.seed_patches_dir.is_dir():
        for name in ("lh.autoflatten.patch.3d", "rh.autoflatten.patch.3d"):
            src = args.seed_patches_dir / name
            if src.exists():
                shutil.copy2(src, export_dir / name)

    print(f"Launching dedicated AutoFlatten GUI server on port {args.port}...", flush=True)
    server_log_path = work_dir / "demo_server.log"
    server_log_f = open(server_log_path, "w")
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "autoflatten.cli",
            "edit",
            str(subject_dir),
            "--subjects-dir",
            str(subjects_dir),
            "--hemi",
            "both",
            "--port",
            str(args.port),
            "--output-dir",
            str(export_dir),
            "--no-browser",
        ],
        stdout=server_log_f,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        launch_url = wait_server_up(base_url, server_proc, server_log_path, timeout=90.0)
        print("Server is up! Launching Playwright Chromium...", flush=True)

        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=[
                    f"--window-size={VIEWPORT_W},{VIEWPORT_H + 80}",
                    "--use-gl=angle",
                    "--use-angle=metal",
                    "--enable-webgl",
                    "--ignore-gpu-blocklist",
                ],
            )
            context = browser.new_context(
                viewport={"width": VIEWPORT_W, "height": VIEWPORT_H},
                device_scale_factor=1,
            )
            page = context.new_page()
            page.add_init_script(INIT_SCRIPT)
            cdp = context.new_cdp_session(page)

            page.goto(launch_url, wait_until="domcontentloaded")

            print("Waiting for initial both-hemisphere load & RIGA solve...", flush=True)
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                st = page.evaluate(
                    """() => {
                      const pill = document.getElementById("statusPill");
                      const txt = document.getElementById("statusText")?.textContent?.trim() || "";
                      const t3d = document.getElementById("pane3dTitle")?.textContent || "";
                      const stats = document.getElementById("flatStatsChip")?.textContent || "";
                      return {
                        ready: pill?.classList.contains("ready") && txt === "Ready",
                        full3d: t3d.includes("Full-Res"),
                        hasTris: !stats.startsWith("0 "),
                      };
                    }"""
                )
                if st["ready"] and st["full3d"] and st["hasTris"]:
                    break
                page.wait_for_timeout(150)
            else:
                raise RuntimeError("Timed out waiting for initial GUI Ready state")

            if page.locator("#btnQcClose").is_visible():
                page.locator("#btnQcClose").click()
                page.wait_for_timeout(200)
            page.wait_for_timeout(600)

            rec = DemoRecorder(page, cdp, frames_dir)
            rec.start()

            # 1. Overview
            rec.set_caption(
                "OVERVIEW",
                "AutoFlatten Interactive Studio — real-time cortical flattening powered by RIGA",
                "#38bdf8",
            )
            rec.wait(2.8)

            # 2. Guided Tour (Steps 1 -> 7)
            rec.set_caption(
                "TOUR 1 / 7",
                "Guided Tour: live header metrics track solve speed, mean distortion, and flipped triangles",
                "#38bdf8",
            )
            rec.smooth_click("#btnStartTour", duration=0.45, pause=2.3)

            tour_captions = [
                ("TOUR 2 / 7", "Inspect the full-resolution 3D inflated surface"),
                ("TOUR 3 / 7", "Live 2D flatmap with full mesh resolution and QC histogram"),
                ("TOUR 4 / 7", "Drag 3D cut handles directly on the cortex with Undo/Redo"),
                ("TOUR 5 / 7", "Overlay FreeSurfer cortical parcellations on 3D & 2D"),
                ("TOUR 6 / 7", "Inspect Distortion % or toggle 8k / 16k previews"),
                ("TOUR 7 / 7", "Export native full-resolution .flat.patch.3d & .patch.3d"),
            ]
            for badge, cap_text in tour_captions:
                rec.set_caption(badge, cap_text, "#38bdf8")
                rec.smooth_click("#btnTourNext", duration=0.35, pause=2.35)
            rec.smooth_click("#btnTourNext", duration=0.35, pause=0.5)

            # 3. Single Hemisphere (LH) & Synced Cursor
            rec.set_caption(
                "SINGLE HEMISPHERE",
                "Switch to a single hemisphere (LH) for larger 3D & 2D viewports",
                "#38bdf8",
            )
            rec.smooth_click('#hemiViewSwitch [data-hemi-view="lh"]', duration=0.45, pause=1.2)
            rec.smooth_click('#pane3d .cam-btn[data-cam="lateral"]', duration=0.4, pause=1.1)
            rec.smooth_click('#pane3d .cam-btn[data-cam="medial"]', duration=0.4, pause=0.9)

            pane3d_box = page.locator("#pane3d").bounding_box()
            cx3 = pane3d_box["x"] + pane3d_box["width"] * 0.50
            cy3 = pane3d_box["y"] + pane3d_box["height"] * 0.50
            rec.set_caption(
                "SYNCED CURSOR",
                "Synced magenta crosshair tracks exact correspondence across 3D & 2D",
                "#e879f9",
            )
            rec.smooth_move(cx3 - 65, cy3 - 55, duration=0.55)
            rec.wait(0.35)
            rec.smooth_move(cx3 + 55, cy3 - 70, duration=0.65)
            rec.wait(0.35)
            rec.smooth_move(cx3 + 90, cy3 + 25, duration=0.65)
            rec.wait(0.45)

            # 4. Live Cut Editing + Undo/Redo
            rec.set_caption(
                "EDITING CUTS",
                "Select a cut in the sidebar to display numbered 3D control handles",
                "#fbbf24",
            )
            page.evaluate("() => { window.__demoHandles = {}; }")
            rec.smooth_click('#cutsList .cut-item:has-text("Calcarine")', duration=0.45, pause=1.25)

            hud_box = page.locator("#hud3dCanvas").bounding_box()
            handles = page.evaluate("() => window.__demoHandles")
            if handles:
                sorted_keys = sorted(handles.keys(), key=lambda k: int(k))
                tip_key = sorted_keys[-1]
                h_pos = handles[tip_key]
                hx = hud_box["x"] + h_pos["x"]
                hy = hud_box["y"] + h_pos["y"]
                dx = 52.0 if h_pos["x"] < hud_box["width"] * 0.45 else -52.0
                dy = -48.0 if h_pos["y"] > hud_box["height"] * 0.45 else 48.0

                rec.set_caption(
                    "LIVE CUT EDITING",
                    "Drag a 3D handle across the cortex — RIGA re-flattens in <0.5 s",
                    "#fbbf24",
                )
                rec.smooth_drag(hx, hy, hx + dx, hy + dy, move_dur=0.5, drag_dur=1.15)
                rec.wait_ready(timeout=15.0, min_settle=0.45)
                rec.wait(1.6)

                handles2 = page.evaluate("() => window.__demoHandles")
                mid_key = sorted_keys[len(sorted_keys) // 2] if len(sorted_keys) >= 3 else tip_key
                if mid_key in handles2:
                    hp2 = handles2[mid_key]
                    hx2 = hud_box["x"] + hp2["x"]
                    hy2 = hud_box["y"] + hp2["y"]
                    rec.smooth_drag(hx2, hy2, hx2 + 24, hy2 - 36, move_dur=0.45, drag_dur=0.9)
                    rec.wait_ready(timeout=15.0, min_settle=0.45)
                    rec.wait(1.1)

            rec.set_caption(
                "UNDO & REDO",
                "Step backward and forward through cut edits with Undo/Redo",
                "#fbbf24",
            )
            rec.smooth_click("#btnUndoEdit", duration=0.45, pause=0.2)
            rec.wait_ready(timeout=15.0, min_settle=0.4)
            rec.wait(1.2)
            rec.smooth_click("#btnRedoEdit", duration=0.35, pause=0.2)
            rec.wait_ready(timeout=15.0, min_settle=0.4)
            rec.wait(1.1)
            if page.locator("#btnCutDoneSimple").is_visible():
                rec.smooth_click("#btnCutDoneSimple", duration=0.35, pause=0.4)

            # 5. Parcellation, Distortion %, QC Histogram, & 16k Precise
            rec.set_caption(
                "PARCELLATION OVERLAY",
                "Overlay FreeSurfer aparc labels on 3D & 2D surfaces",
                "#a78bfa",
            )
            rec.smooth_click("#chkShowParc", duration=0.45, pause=1.1)
            pane2d_box = page.locator("#pane2d").bounding_box()
            cx2 = pane2d_box["x"] + pane2d_box["width"] * 0.50
            cy2 = pane2d_box["y"] + pane2d_box["height"] * 0.50
            rec.smooth_move(cx2 - 55, cy2 - 30, duration=0.55)
            rec.wait(0.6)
            rec.smooth_move(cx2 + 65, cy2 + 25, duration=0.65)
            rec.wait(1.1)
            rec.smooth_click("#chkShowParc", duration=0.4, pause=0.4)

            rec.set_caption(
                "DISTORTION & LIVE QC",
                "Inspect local stretch in Distortion % view and live QC histogram",
                "#34d399",
            )
            rec.smooth_click("#lblModeDist", duration=0.45, pause=1.0)
            if not page.locator("#qcCard").is_visible():
                rec.smooth_click("#btnToggleQc", duration=0.45, pause=2.2)
            else:
                rec.wait(2.2)

            rec.set_caption(
                "16K PRECISE MODE",
                "Toggle 16k (Precise) for a higher-resolution interactive RIGA preview",
                "#34d399",
            )
            rec.smooth_click("#lblRes16k", duration=0.45, pause=0.2)
            rec.wait_ready(timeout=20.0, min_settle=0.4)
            rec.wait(1.8)
            rec.smooth_click("#lblModeCurv", duration=0.35, pause=0.4)
            if page.locator("#btnQcClose").is_visible():
                rec.smooth_click("#btnQcClose", duration=0.35, pause=0.3)
            rec.smooth_click("#lblRes8k", duration=0.35, pause=0.2)
            rec.wait_ready(timeout=15.0, min_settle=0.3)

            # 6. Advanced Mode: Regional Sub-Patch & Load Existing Patch
            rec.set_caption(
                "ADVANCED MODE",
                "Advanced Mode unlocks regional sub-patches and custom cut authoring",
                "#38bdf8",
            )
            rec.smooth_click("#btnAdvancedMode", duration=0.45, pause=1.1)

            rec.set_caption(
                "REGIONAL SUB-PATCH",
                "Extract and flatten a focused regional sub-patch (Occipital / Early Visual)",
                "#34d399",
            )
            box_sel = page.locator("#selPatchPreset").bounding_box()
            rec.smooth_move(
                box_sel["x"] + box_sel["width"] * 0.5,
                box_sel["y"] + box_sel["height"] * 0.5,
                duration=0.4,
            )
            page.locator("#selPatchPreset").select_option("occipital")
            rec.wait_ready(timeout=20.0, min_settle=0.4)
            rec.smooth_click('#pane3d .cam-btn[data-cam="occipital"]', duration=0.4, pause=2.1)

            rec.smooth_click("#btnPatchReset", duration=0.45, pause=0.2)
            rec.wait_ready(timeout=20.0, min_settle=0.35)
            rec.smooth_click('#pane3d .cam-btn[data-cam="medial"]', duration=0.35, pause=0.35)
            rec.smooth_click("#btnModeSimple", duration=0.4, pause=0.5)

            rec.set_caption(
                "LOAD EXISTING PATCH",
                "Resume earlier work via Load Patch… or CLI --patch",
                "#38bdf8",
            )
            rec.smooth_click("#btnLoadPatch", duration=0.45, pause=2.2)
            rec.smooth_click("#btnCloseLoadPatchModal", duration=0.4, pause=0.5)

            # 7. Versioned Suffix & Full-Res Native Export
            rec.set_caption(
                "VERSIONED EXPORT",
                'Add an optional filename suffix (e.g., "demo") to avoid overwriting exports',
                "#34d399",
            )
            rec.smooth_click("#inputExportSuffix", duration=0.4, pause=0.2)
            page.locator("#inputExportSuffix").type("demo", delay=95)
            rec.wait(1.3)

            rec.set_caption(
                "FULL-RES NATIVE EXPORT",
                "Flatten & Export Full-Res runs native RIGA on the full cortical mesh",
                "#22c55e",
            )
            rec.smooth_click("#btnExportFlat", duration=0.4, pause=0.3)
            rec.wait_ready(timeout=45.0, min_settle=0.5)

            rec.set_caption(
                "EXPORT COMPLETE",
                "Native full-resolution .flat.patch.3d & .patch.3d saved with 0 flips",
                "#22c55e",
            )
            rec.wait(3.2)

            total_dur = rec.stop()
            print(
                f"Recording finished: {len(rec.frames)} frames over {total_dur:.2f}s",
                flush=True,
            )
            timeline = {
                "duration": total_dur,
                "width": REC_W,
                "height": REC_H,
                "frames": rec.frames,
                "captions": rec.captions,
            }
            (frames_dir / "timeline.json").write_text(json.dumps(timeline, indent=2))
            browser.close()
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except Exception:
            server_proc.kill()
        server_log_f.close()
        print("Temporary recording server stopped.", flush=True)


if __name__ == "__main__":
    main()
