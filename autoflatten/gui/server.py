"""Tornado HTTP + WebSocket streaming server for real-time cortical flattening."""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
import threading
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

try:
    import tornado.ioloop
    import tornado.web
    import tornado.websocket
except ImportError as exc:
    raise ImportError(
        "Tornado is required for the interactive GUI server. "
        "Install it with: pip install 'autoflatten[gui]'"
    ) from exc

from autoflatten.gui.engine import RealtimeFlattenEngine

HERE = Path(__file__).resolve().parent


class ServerState:
    """Thread-safe shared server state protecting the single engine instance."""

    def __init__(self, engine: RealtimeFlattenEngine, export_dir: str):
        self.engine = engine
        self.export_dir = export_dir
        self.lock = threading.Lock()
        self.seq_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flatten")
        self.latest_flatten_seq = 0
        self.is_busy = False

    def bump_seq(self) -> int:
        with self.seq_lock:
            self.latest_flatten_seq += 1
            return self.latest_flatten_seq

    def current_seq(self) -> int:
        with self.seq_lock:
            return self.latest_flatten_seq

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False)


class IndexHandler(tornado.web.RequestHandler):
    """Serve ``static/index.html`` on ``GET /``."""

    def initialize(self, static_dir: Path) -> None:
        self.static_dir = static_dir

    def get(self) -> None:
        index_path = self.static_dir / "index.html"
        if not index_path.exists():
            self.set_status(404)
            self.finish(f"UI not found at {index_path}")
            return
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        self.finish(index_path.read_bytes())


class HealthHandler(tornado.web.RequestHandler):
    """Return server and engine status as JSON on ``GET /api/health``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        eng = self.state.engine
        self.set_header("Content-Type", "application/json")
        self.finish(
            json.dumps(
                {
                    "status": "ok",
                    "subject": eng.subject,
                    "hemi": eng.hemi,
                    "n_fine_verts": int(len(eng.pts_inf)),
                    "n_coarse_verts": int(eng.v_max),
                    "n_coarse_faces": int(eng.f_max),
                    "resolution_id": eng._current_resolution_id(),
                    "n_cuts": len(eng.cuts),
                    "parcellation": eng.active_parcellation_id,
                    "parcellation_enabled": bool(eng.parcellation_enabled),
                    "busy": self.state.is_busy,
                }
            )
        )


class FlattenWebSocketHandler(tornado.websocket.WebSocketHandler):
    """Bidirectional WebSocket protocol for interactive cutting and live flattening."""

    def initialize(self, state: ServerState) -> None:
        self.state = state
        self.ioloop = tornado.ioloop.IOLoop.current()
        self._closed = False

    def check_origin(self, origin: str) -> bool:
        return True

    def open(self) -> None:
        self._closed = False
        with self.state.lock:
            payload = self.state.engine.get_init_payload()
            payload["can_autoload_cuts"] = self.state.engine.can_autoload_cuts(
                [self.state.export_dir]
            )
        self._safe_write(json.dumps(payload))

    def on_close(self) -> None:
        self._closed = True

    def _safe_write(self, text: str) -> None:
        if self._closed:
            return
        try:
            self.write_message(text)
        except tornado.websocket.WebSocketClosedError:
            self._closed = True

    def _emit_from_worker(self, event: dict[str, Any]) -> None:
        if self._closed:
            return
        text = json.dumps(event)
        self.ioloop.add_callback(self._safe_write, text)

    def _run_job(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            traceback.print_exc()
            self._emit_from_worker({"type": "error", "message": str(exc)})

    def on_message(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            message = message.decode("utf-8")
        try:
            msg = json.loads(message)
        except json.JSONDecodeError as exc:
            self._safe_write(
                json.dumps({"type": "error", "message": f"Invalid JSON: {exc}"})
            )
            return

        mtype = msg.get("type") or msg.get("action")
        if mtype == "ping":
            self._safe_write(json.dumps({"type": "pong"}))
            return

        if mtype in ("load_template", "load_default_cuts"):
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", False))
            use_default = mtype == "load_default_cuts"
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        if use_default:
                            res = self.state.engine.load_default_cuts(
                                [self.state.export_dir]
                            )
                            self._emit_from_worker(
                                {
                                    "type": "cuts_updated",
                                    "cuts": res["cuts"],
                                    "cuts_source": res["cuts_source"],
                                }
                            )
                        else:
                            cuts = self.state.engine.load_template_cuts()
                            self._emit_from_worker(
                                {
                                    "type": "cuts_updated",
                                    "cuts": cuts,
                                    "cuts_source": "template",
                                }
                            )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "add_cut":
            waypoints = msg.get("waypoints")
            if waypoints is None:
                waypoints = msg.get("waypoints_coarse")
            if not isinstance(waypoints, list) or len(waypoints) < 2:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "add_cut requires 'waypoints' with at least 2 coarse vertex indices.",
                        }
                    )
                )
                return
            snap_to_mwall = bool(msg.get("snap_to_mwall", True))
            name = msg.get("name")
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        cut_entry, route_ms = self.state.engine.add_geodesic_cut(
                            waypoints, snap_to_mwall=snap_to_mwall, name=name
                        )
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "cuts": self.state.engine.get_cuts_payload(),
                                "patch": self.state.engine.get_patch_payload(),
                                "route_ms": float(round(route_ms, 2)),
                                "added_cut_id": cut_entry["id"],
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "update_cut":
            cut_id = msg.get("id") or msg.get("cut_id")
            waypoints = msg.get("waypoints")
            if waypoints is None:
                waypoints = msg.get("waypoints_coarse")
            if not cut_id or not isinstance(waypoints, list) or len(waypoints) < 2:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "update_cut requires 'cut_id' and at least 2 'waypoints_coarse'.",
                        }
                    )
                )
                return
            snap_to_mwall = (
                bool(msg["snap_to_mwall"]) if "snap_to_mwall" in msg else None
            )
            name = msg.get("name")
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        cut_entry, route_ms = self.state.engine.update_geodesic_cut(
                            str(cut_id),
                            waypoints,
                            snap_to_mwall=snap_to_mwall,
                            name=name,
                        )
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "cuts": self.state.engine.get_cuts_payload(),
                                "patch": self.state.engine.get_patch_payload(),
                                "route_ms": float(round(route_ms, 2)),
                                "updated_cut_id": cut_entry["id"],
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "set_patch":
            patch_type = str(msg.get("patch_type", "full")).lower()
            auto_flatten = bool(msg.get("auto_flatten", True))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        eng = self.state.engine
                        if patch_type == "full":
                            if "apply_cuts" in msg:
                                eng.apply_cuts_in_subpatch = bool(msg["apply_cuts"])
                            patch_payload = eng.clear_subpatch()
                        elif patch_type == "preset":
                            patch_payload = eng.set_subpatch_preset(
                                preset_id=str(msg.get("preset_id", "atl")),
                                radius_mm=(
                                    float(msg["radius_mm"])
                                    if msg.get("radius_mm") is not None
                                    else None
                                ),
                                apply_cuts=(
                                    bool(msg["apply_cuts"])
                                    if "apply_cuts" in msg
                                    else None
                                ),
                            )
                        elif patch_type == "radius":
                            if msg.get("seed_coarse") is None:
                                raise ValueError(
                                    "set_patch (radius) requires 'seed_coarse'."
                                )
                            patch_payload = eng.set_subpatch_geodesic(
                                seed_coarse=int(msg["seed_coarse"]),
                                radius_mm=float(msg.get("radius_mm", 55.0)),
                                preset_id=msg.get("preset_id"),
                                name=msg.get("name"),
                                apply_cuts=(
                                    bool(msg["apply_cuts"])
                                    if "apply_cuts" in msg
                                    else None
                                ),
                            )
                        elif patch_type == "boundary":
                            wps = msg.get("waypoints_coarse")
                            if wps is None:
                                wps = msg.get("waypoints")
                            if not isinstance(wps, list):
                                raise ValueError(
                                    "set_patch (boundary) requires 'waypoints_coarse'."
                                )
                            patch_payload = eng.set_subpatch_boundary(
                                waypoints_coarse=wps,
                                fence_to_mwall=bool(msg.get("fence_to_mwall", True)),
                                invert=bool(msg.get("invert", False)),
                                apply_cuts=(
                                    bool(msg["apply_cuts"])
                                    if "apply_cuts" in msg
                                    else None
                                ),
                                name=msg.get("name"),
                            )
                        elif patch_type == "options":
                            patch_payload = eng.set_subpatch_options(
                                apply_cuts=bool(msg.get("apply_cuts", False))
                            )
                        else:
                            raise ValueError(f"Unknown patch_type: {patch_type!r}")

                        self._emit_from_worker(
                            {"type": "patch_updated", "patch": patch_payload}
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            eng.flatten_streaming(
                                warm_start=False,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype in ("toggle_mwall", "set_mwall"):
            if "excluded" in msg:
                excluded = bool(msg["excluded"])
            elif "enabled" in msg:
                excluded = bool(msg["enabled"])
            else:
                excluded = True
            auto_flatten = bool(msg.get("auto_flatten", False))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        eng = self.state.engine
                        res = eng.set_medial_wall(excluded)
                        self._emit_from_worker(
                            {
                                "type": "mwall_updated",
                                "mwall": res["mwall"],
                                "patch": res["patch"],
                            }
                        )
                        has_boundary = bool(
                            eng.exclude_mwall
                            or eng.patch_coarse_mask is not None
                            or any(c["enabled"] for c in eng.cuts)
                        )
                        if auto_flatten and has_boundary and seq == self.state.current_seq():
                            eng.flatten_streaming(
                                warm_start=False,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "toggle_cut":
            cut_id = msg.get("id") or msg.get("cut_id")
            if not cut_id or "enabled" not in msg:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "toggle_cut requires 'id' and 'enabled'.",
                        }
                    )
                )
                return
            enabled = bool(msg["enabled"])
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        self.state.engine.toggle_cut(str(cut_id), enabled)
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "cuts": self.state.engine.get_cuts_payload(),
                                "patch": self.state.engine.get_patch_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "delete_cut":
            cut_id = msg.get("id") or msg.get("cut_id")
            if not cut_id:
                self._safe_write(
                    json.dumps(
                        {"type": "error", "message": "delete_cut requires 'id'."}
                    )
                )
                return
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", False))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        self.state.engine.delete_cut(str(cut_id))
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "cuts": self.state.engine.get_cuts_payload(),
                                "patch": self.state.engine.get_patch_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "clear_cuts":
            auto_flatten = bool(msg.get("auto_flatten", False))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        self.state.engine.clear_cuts()
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "cuts": self.state.engine.get_cuts_payload(),
                                "patch": self.state.engine.get_patch_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq():
                            self.state.engine.flatten_streaming(
                                warm_start=False,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "flatten":
            warm_start = bool(msg.get("warm_start", False))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    if seq != self.state.current_seq():
                        return
                    self.state.is_busy = True
                    try:
                        self.state.engine.flatten_streaming(
                            warm_start=warm_start,
                            on_event=self._emit_from_worker,
                            should_cancel=lambda: seq != self.state.current_seq(),
                        )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype in ("load_parcellation", "set_parcellation", "toggle_parcellation"):
            parc_name = (
                msg.get("parcellation")
                or msg.get("id")
                or msg.get("name")
            )
            has_enabled = "enabled" in msg
            enabled_val = bool(msg.get("enabled", True))
            if mtype == "load_parcellation" and not parc_name:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "load_parcellation requires 'id' or 'parcellation'.",
                        }
                    )
                )
                return

            def task() -> None:
                with self.state.lock:
                    eng = self.state.engine
                    if parc_name:
                        payload = eng.load_parcellation(str(parc_name))
                        if has_enabled and not enabled_val:
                            payload = eng.set_parcellation_enabled(False)
                    else:
                        payload = eng.set_parcellation_enabled(enabled_val)
                    self._emit_from_worker(
                        {
                            "type": "parcellation_updated",
                            "parcellation": payload,
                            "parcellations": eng.list_parcellations(),
                        }
                    )

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "set_resolution":
            target = (
                msg.get("target_faces")
                or msg.get("target_coarse_faces")
                or msg.get("resolution")
                or msg.get("id")
            )
            if target is None:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": (
                                "set_resolution requires 'resolution' ('8k'|'16k') "
                                "or 'target_faces'."
                            ),
                        }
                    )
                )
                return
            auto_flatten = bool(msg.get("auto_flatten", True))
            seq = self.state.bump_seq()

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        eng = self.state.engine
                        reload_payload = eng.set_coarse_resolution(target)
                        reload_payload["can_autoload_cuts"] = eng.can_autoload_cuts(
                            [self.state.export_dir]
                        )
                        self._emit_from_worker(reload_payload)
                        has_boundary = bool(
                            eng.exclude_mwall
                            or eng.patch_coarse_mask is not None
                            or any(c["enabled"] for c in eng.cuts)
                        )
                        should_flatten = (
                            auto_flatten
                            and has_boundary
                            and (
                                eng.patch_coarse_mask is not None
                                or any(c["enabled"] for c in eng.cuts)
                            )
                        )
                        if should_flatten and seq == self.state.current_seq():
                            eng.flatten_streaming(
                                warm_start=False,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "export":
            out_dir = str(msg.get("out_dir") or self.state.export_dir)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        res = self.state.engine.export_patch_and_cuts(out_dir)
                        self._emit_from_worker({"type": "export_done", **res})
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        self._safe_write(
            json.dumps({"type": "error", "message": f"Unknown message type: {mtype!r}"})
        )


def make_app(
    engine: RealtimeFlattenEngine,
    export_dir: str,
    static_dir: Path | None = None,
) -> tuple[tornado.web.Application, ServerState]:
    """Create the Tornado web + WebSocket application."""
    sdir = static_dir if static_dir is not None else (HERE / "static")
    state = ServerState(engine=engine, export_dir=export_dir)
    app = tornado.web.Application(
        [
            (r"/", IndexHandler, {"static_dir": sdir}),
            (r"/api/health", HealthHandler, {"state": state}),
            (r"/ws", FlattenWebSocketHandler, {"state": state}),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": str(sdir)}),
        ],
        websocket_max_message_size=64 * 1024 * 1024,
    )
    return app, state


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "subject_dir",
        nargs="?",
        default=None,
        help="Path to the FreeSurfer subject directory",
    )
    parser.add_argument(
        "--subject-dir",
        dest="subject_dir_opt",
        default=None,
        help="Path to the FreeSurfer subject directory (alternative flag form)",
    )
    parser.add_argument("--subjects-dir", default=None)
    parser.add_argument("--template-file", default=None)
    parser.add_argument(
        "--parcellation",
        default=None,
        help="FreeSurfer parcellation name (e.g. aparc, aparc.a2009s) or .annot path to preload",
    )
    parser.add_argument("--hemi", default="lh", choices=["lh", "rh"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--target-faces", type=int, default=16000)
    parser.add_argument("--export-dir", default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    resolved = args.subject_dir_opt or args.subject_dir
    if not resolved:
        parser.error("subject_dir is required (positional or via --subject-dir)")
    args.subject_dir = resolved
    return args


async def _serve(
    subject_dir: str,
    hemi: str = "lh",
    subjects_dir: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    target_faces: int = 16000,
    export_dir: str | None = None,
    open_browser: bool = True,
    template_path: str | None = None,
    parcellation: str | None = None,
) -> None:
    print(f"Initializing RealtimeFlattenEngine ({subject_dir}, {hemi})...")
    engine = RealtimeFlattenEngine(
        subject_dir=subject_dir,
        hemi=hemi,
        subjects_dir=subjects_dir,
        target_coarse_faces=target_faces,
        template_path=template_path,
        parcellation=parcellation,
    )
    out_dir = export_dir or str(
        Path(tempfile.gettempdir())
        / f"autoflatten_realtime_{engine.subject}_{engine.hemi}"
    )
    app, state = make_app(engine=engine, export_dir=out_dir)
    app.listen(port, address=host)
    url = f"http://{host}:{port}/"
    print(
        f"Ready in {engine.startup_ms:.0f} ms "
        f"({engine.v_max:,} coarse verts, {engine.f_max:,} coarse faces). "
        f"Serving {url}"
    )
    if open_browser:
        webbrowser.open(url)
    try:
        await asyncio.Event().wait()
    finally:
        state.shutdown()


def run_gui_server(
    subject_dir: str,
    hemi: str = "lh",
    subjects_dir: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    target_faces: int = 16000,
    export_dir: str | None = None,
    open_browser: bool = True,
    template_path: str | None = None,
    parcellation: str | None = None,
) -> int:
    """Launch the interactive cut-and-flatten web server."""
    try:
        asyncio.run(
            _serve(
                subject_dir=subject_dir,
                hemi=hemi,
                subjects_dir=subjects_dir,
                host=host,
                port=port,
                target_faces=target_faces,
                export_dir=export_dir,
                open_browser=open_browser,
                template_path=template_path,
                parcellation=parcellation,
            )
        )
    except KeyboardInterrupt:
        print("\nShutting down.")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    return run_gui_server(
        subject_dir=args.subject_dir,
        hemi=args.hemi,
        subjects_dir=args.subjects_dir,
        host=args.host,
        port=args.port,
        target_faces=args.target_faces,
        export_dir=args.export_dir,
        open_browser=not args.no_browser,
        template_path=args.template_file,
        parcellation=args.parcellation,
    )


if __name__ == "__main__":
    raise SystemExit(main())
