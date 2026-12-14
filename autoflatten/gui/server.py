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
        "Tornado is required for the interactive editor server. "
        "Install it with: pip install tornado"
    ) from exc

from autoflatten.gui.engine import RealtimeFlattenEngine

HERE = Path(__file__).resolve().parent


class ServerState:
    """Thread-safe shared server state protecting one or two hemisphere engines."""

    def __init__(
        self,
        export_dir: str,
        engine: RealtimeFlattenEngine | None = None,
        engines: dict[str, RealtimeFlattenEngine] | None = None,
    ):
        if engines is not None and len(engines) > 0:
            self.engines: dict[str, RealtimeFlattenEngine] = dict(engines)
        elif engine is not None:
            self.engines = {engine.hemi: engine}
        else:
            raise ValueError("ServerState requires 'engine' or non-empty 'engines'.")

        self.hemis: list[str] = list(self.engines.keys())
        self.default_hemi: str = self.hemis[0]
        self.export_dir = export_dir
        self.lock = threading.Lock()
        self.seq_lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flatten")
        self.latest_flatten_seq: dict[str, int] = {h: 0 for h in self.hemis}
        self.is_busy = False

    @property
    def engine(self) -> RealtimeFlattenEngine:
        """Primary hemisphere engine (for single-hemisphere callers)."""
        return self.engines[self.default_hemi]

    def resolve_hemis(
        self, raw_hemi: str | None, default_all: bool = False
    ) -> list[str]:
        if raw_hemi is None or str(raw_hemi).strip() == "":
            return list(self.hemis) if default_all else [self.default_hemi]
        h = str(raw_hemi).strip().lower()
        if h == "both":
            return list(self.hemis)
        if h in self.engines:
            return [h]
        raise ValueError(
            f"Hemisphere {raw_hemi!r} is not loaded (available: {', '.join(self.hemis)})."
        )

    def get_engine(self, raw_hemi: str | None = None) -> RealtimeFlattenEngine:
        target = self.resolve_hemis(raw_hemi, default_all=False)[0]
        return self.engines[target]

    def bump_seq(self, hemi: str | None = None) -> int:
        target = (
            hemi if (hemi and hemi in self.latest_flatten_seq) else self.default_hemi
        )
        with self.seq_lock:
            self.latest_flatten_seq[target] += 1
            return self.latest_flatten_seq[target]

    def bump_seqs(self, hemis: list[str]) -> dict[str, int]:
        with self.seq_lock:
            out: dict[str, int] = {}
            for h in hemis:
                self.latest_flatten_seq[h] = self.latest_flatten_seq.get(h, 0) + 1
                out[h] = self.latest_flatten_seq[h]
            return out

    def current_seq(self, hemi: str | None = None) -> int:
        target = (
            hemi if (hemi and hemi in self.latest_flatten_seq) else self.default_hemi
        )
        with self.seq_lock:
            return self.latest_flatten_seq[target]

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
        per_hemi = {
            h: {
                "hemi": e.hemi,
                "solver": "riga",
                "n_fine_verts": int(len(e.pts_inf)),
                "n_fine_faces": int(len(e.polys)),
                "n_coarse_verts": int(e.v_max),
                "n_coarse_faces": int(e.f_max),
                "resolution_id": e._current_resolution_id(),
                "n_cuts": len(e.cuts),
                "parcellation": e.active_parcellation_id,
                "parcellation_enabled": bool(e.parcellation_enabled),
            }
            for h, e in self.state.engines.items()
        }
        self.set_header("Content-Type", "application/json")
        self.finish(
            json.dumps(
                {
                    "status": "ok",
                    "solver": "riga",
                    "subject": eng.subject,
                    "hemi": "both" if len(self.state.hemis) > 1 else eng.hemi,
                    "hemis": list(self.state.hemis),
                    "hemispheres": per_hemi,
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


class FineMeshHandler(tornado.web.RequestHandler):
    """Return binary full-resolution 3D surface payload on ``GET /api/fine-mesh``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        raw_hemi = self.get_argument("hemi", default=self.state.default_hemi)
        try:
            eng = self.state.get_engine(raw_hemi)
        except ValueError as exc:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": str(exc)}))
            return

        with self.state.lock:
            blob = eng.pack_fine_mesh_binary()
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("Cache-Control", "no-store")
        self.finish(blob)


class BaryMapHandler(tornado.web.RequestHandler):
    """Return binary fine-to-coarse barycentric UV-lift map on ``GET /api/bary-map``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        raw_hemi = self.get_argument("hemi", default=self.state.default_hemi)
        try:
            eng = self.state.get_engine(raw_hemi)
        except ValueError as exc:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": str(exc)}))
            return

        with self.state.lock:
            blob = eng.pack_bary_map_binary()
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("Cache-Control", "no-store")
        self.finish(blob)


class FullresFlatmapHandler(tornado.web.RequestHandler):
    """Return binary native full-resolution flatmap preview on ``GET /api/fullres-flatmap``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        raw_hemi = self.get_argument("hemi", default=self.state.default_hemi)
        try:
            eng = self.state.get_engine(raw_hemi)
        except ValueError as exc:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": str(exc)}))
            return

        with self.state.lock:
            blob = eng.pack_fullres_flatmap_binary()
        if blob is None:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps({"error": f"No full-res flatmap cached for {eng.hemi}."})
            )
            return
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("Cache-Control", "no-store")
        self.finish(blob)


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
        payloads: list[dict[str, Any]] = []
        with self.state.lock:
            avail_hemis = list(self.state.hemis)
            total_startup_ms = float(
                round(sum(e.startup_ms for e in self.state.engines.values()), 2)
            )
            for h in avail_hemis:
                eng = self.state.engines[h]
                payload = eng.get_init_payload()
                payload["available_hemis"] = avail_hemis
                payload["total_startup_ms"] = total_startup_ms
                payload["can_autoload_cuts"] = eng.can_autoload_cuts(
                    [self.state.export_dir]
                )
                payloads.append(payload)
        for payload in payloads:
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

        raw_hemi = msg.get("hemi")

        if mtype in ("load_template", "load_default_cuts"):
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", False))
            use_default = mtype == "load_default_cuts"
            seqs = self.state.bump_seqs(target_hemis)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        loaded_hemis: list[str] = []
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            if use_default:
                                if len(target_hemis) > 1 and not eng.can_autoload_cuts(
                                    [self.state.export_dir]
                                ):
                                    continue
                                res = eng.load_default_cuts([self.state.export_dir])
                                self._emit_from_worker(
                                    {
                                        "type": "cuts_updated",
                                        "hemi": h,
                                        "cuts": res["cuts"],
                                        "mwall": eng.get_mwall_payload(),
                                        "patch": eng.get_patch_payload(),
                                        "cuts_source": res["cuts_source"],
                                    }
                                )
                            else:
                                cuts = eng.load_template_cuts()
                                self._emit_from_worker(
                                    {
                                        "type": "cuts_updated",
                                        "hemi": h,
                                        "cuts": cuts,
                                        "mwall": eng.get_mwall_payload(),
                                        "patch": eng.get_patch_payload(),
                                        "cuts_source": "template",
                                    }
                                )
                            loaded_hemis.append(h)

                        if auto_flatten:
                            for h in loaded_hemis:
                                seq_h = seqs[h]
                                if seq_h != self.state.current_seq(h):
                                    continue
                                eng = self.state.engines[h]
                                eng.flatten_streaming(
                                    warm_start=warm_start,
                                    on_event=self._emit_from_worker,
                                    should_cancel=lambda hh=h, ss=seq_h: (
                                        ss != self.state.current_seq(hh)
                                    ),
                                )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "add_cut":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            waypoints_fine = msg.get("waypoints_fine")
            waypoints = msg.get("waypoints")
            if waypoints is None:
                waypoints = msg.get("waypoints_coarse")
            has_fine = isinstance(waypoints_fine, list) and len(waypoints_fine) >= 2
            has_coarse = isinstance(waypoints, list) and len(waypoints) >= 2
            if not has_fine and not has_coarse:
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": (
                                "add_cut requires 'waypoints_fine' or 'waypoints' "
                                "with at least 2 vertex indices."
                            ),
                        }
                    )
                )
                return
            snap_to_mwall = bool(msg.get("snap_to_mwall", True))
            name = msg.get("name")
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            h = eng.hemi
            seq = self.state.bump_seq(h)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        cut_entry, route_ms = eng.add_geodesic_cut(
                            waypoints_coarse=waypoints if has_coarse else None,
                            snap_to_mwall=snap_to_mwall,
                            name=name,
                            waypoints_fine=waypoints_fine if has_fine else None,
                        )
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": eng.get_cuts_payload(),
                                "mwall": eng.get_mwall_payload(),
                                "patch": eng.get_patch_payload(),
                                "route_ms": float(round(route_ms, 2)),
                                "added_cut_id": cut_entry["id"],
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            eng.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(h),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "update_cut":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            cut_id = msg.get("id") or msg.get("cut_id")
            waypoints_fine = msg.get("waypoints_fine")
            waypoints = msg.get("waypoints")
            if waypoints is None:
                waypoints = msg.get("waypoints_coarse")
            has_fine = isinstance(waypoints_fine, list) and len(waypoints_fine) >= 2
            has_coarse = isinstance(waypoints, list) and len(waypoints) >= 2
            if not cut_id or (not has_fine and not has_coarse):
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": (
                                "update_cut requires 'cut_id' and at least 2 "
                                "'waypoints_fine' or 'waypoints_coarse'."
                            ),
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
            h = eng.hemi
            seq = self.state.bump_seq(h)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        cut_entry, route_ms = eng.update_geodesic_cut(
                            str(cut_id),
                            waypoints_coarse=waypoints if has_coarse else None,
                            snap_to_mwall=snap_to_mwall,
                            name=name,
                            waypoints_fine=waypoints_fine if has_fine else None,
                        )
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": eng.get_cuts_payload(),
                                "mwall": eng.get_mwall_payload(),
                                "patch": eng.get_patch_payload(),
                                "route_ms": float(round(route_ms, 2)),
                                "updated_cut_id": cut_entry["id"],
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            eng.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(h),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "set_patch":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            patch_type = str(msg.get("patch_type", "full")).lower()
            auto_flatten = bool(msg.get("auto_flatten", True))
            h = eng.hemi
            seq = self.state.bump_seq(h)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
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
                            seed_fine = msg.get("seed_fine")
                            seed_coarse = msg.get("seed_coarse")
                            if seed_fine is None and seed_coarse is None:
                                raise ValueError(
                                    "set_patch (radius) requires 'seed_fine' or 'seed_coarse'."
                                )
                            patch_payload = eng.set_subpatch_geodesic(
                                seed_coarse=(
                                    int(seed_coarse)
                                    if seed_coarse is not None
                                    else None
                                ),
                                seed_fine=(
                                    int(seed_fine) if seed_fine is not None else None
                                ),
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
                            wps_fine = msg.get("waypoints_fine")
                            wps = msg.get("waypoints_coarse")
                            if wps is None:
                                wps = msg.get("waypoints")
                            if not isinstance(wps_fine, list) and not isinstance(
                                wps, list
                            ):
                                raise ValueError(
                                    "set_patch (boundary) requires 'waypoints_fine' or 'waypoints_coarse'."
                                )
                            patch_payload = eng.set_subpatch_boundary(
                                waypoints_coarse=(
                                    wps if isinstance(wps, list) else None
                                ),
                                waypoints_fine=(
                                    wps_fine if isinstance(wps_fine, list) else None
                                ),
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
                            {
                                "type": "patch_updated",
                                "hemi": h,
                                "patch": patch_payload,
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            eng.flatten_streaming(
                                warm_start=False,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(h),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype in ("toggle_mwall", "set_mwall"):
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            if "excluded" in msg:
                excluded = bool(msg["excluded"])
            elif "enabled" in msg:
                excluded = bool(msg["enabled"])
            else:
                excluded = True
            auto_flatten = bool(msg.get("auto_flatten", False))
            seqs = self.state.bump_seqs(target_hemis)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            res = eng.set_medial_wall(excluded)
                            self._emit_from_worker(
                                {
                                    "type": "mwall_updated",
                                    "hemi": h,
                                    "mwall": res["mwall"],
                                    "cuts": eng.get_cuts_payload(),
                                    "patch": res["patch"],
                                }
                            )
                        if auto_flatten:
                            for h in target_hemis:
                                eng = self.state.engines[h]
                                seq_h = seqs[h]
                                has_boundary = bool(
                                    eng.exclude_mwall
                                    or eng.patch_coarse_mask is not None
                                    or any(c["enabled"] for c in eng.cuts)
                                )
                                if has_boundary and seq_h == self.state.current_seq(h):
                                    eng.flatten_streaming(
                                        warm_start=False,
                                        on_event=self._emit_from_worker,
                                        should_cancel=lambda hh=h, ss=seq_h: (
                                            ss != self.state.current_seq(hh)
                                        ),
                                    )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "toggle_cut":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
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
            h = eng.hemi
            seq = self.state.bump_seq(h)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        eng.toggle_cut(str(cut_id), enabled)
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": eng.get_cuts_payload(),
                                "mwall": eng.get_mwall_payload(),
                                "patch": eng.get_patch_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            eng.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(h),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "delete_cut":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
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
            h = eng.hemi
            seq = self.state.bump_seq(h)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        eng.delete_cut(str(cut_id))
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": eng.get_cuts_payload(),
                                "mwall": eng.get_mwall_payload(),
                                "patch": eng.get_patch_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            eng.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda: seq != self.state.current_seq(h),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "clear_cuts":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            auto_flatten = bool(msg.get("auto_flatten", False))
            seqs = self.state.bump_seqs(target_hemis)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            eng.clear_cuts()
                            self._emit_from_worker(
                                {
                                    "type": "cuts_updated",
                                    "hemi": h,
                                    "cuts": eng.get_cuts_payload(),
                                    "mwall": eng.get_mwall_payload(),
                                    "patch": eng.get_patch_payload(),
                                }
                            )
                        if auto_flatten:
                            for h in target_hemis:
                                eng = self.state.engines[h]
                                seq_h = seqs[h]
                                if seq_h == self.state.current_seq(h):
                                    eng.flatten_streaming(
                                        warm_start=False,
                                        on_event=self._emit_from_worker,
                                        should_cancel=lambda hh=h, ss=seq_h: (
                                            ss != self.state.current_seq(hh)
                                        ),
                                    )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "flatten":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            warm_start = bool(msg.get("warm_start", False))
            seqs = self.state.bump_seqs(target_hemis)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        for h in target_hemis:
                            seq_h = seqs[h]
                            if seq_h != self.state.current_seq(h):
                                continue
                            eng = self.state.engines[h]
                            eng.flatten_streaming(
                                warm_start=warm_start,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda hh=h, ss=seq_h: (
                                    ss != self.state.current_seq(hh)
                                ),
                            )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype in ("load_parcellation", "set_parcellation", "toggle_parcellation"):
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            parc_name = msg.get("parcellation") or msg.get("id") or msg.get("name")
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
                    last_err: Exception | None = None
                    succeeded = 0
                    for h in target_hemis:
                        eng = self.state.engines[h]
                        try:
                            if parc_name:
                                payload = eng.load_parcellation(str(parc_name))
                                if has_enabled and not enabled_val:
                                    payload = eng.set_parcellation_enabled(False)
                            else:
                                payload = eng.set_parcellation_enabled(enabled_val)
                            succeeded += 1
                            self._emit_from_worker(
                                {
                                    "type": "parcellation_updated",
                                    "hemi": h,
                                    "parcellation": payload,
                                    "parcellations": eng.list_parcellations(),
                                }
                            )
                        except Exception as exc:
                            last_err = exc
                            if len(target_hemis) == 1:
                                raise
                    if succeeded == 0 and last_err is not None:
                        raise last_err

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "set_resolution":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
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
            seqs = self.state.bump_seqs(target_hemis)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        avail_hemis = list(self.state.hemis)
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            reload_payload = eng.set_coarse_resolution(target)
                            reload_payload["available_hemis"] = avail_hemis
                            reload_payload["can_autoload_cuts"] = eng.can_autoload_cuts(
                                [self.state.export_dir]
                            )
                            self._emit_from_worker(reload_payload)

                        if auto_flatten:
                            for h in target_hemis:
                                eng = self.state.engines[h]
                                seq_h = seqs[h]
                                has_boundary = bool(
                                    eng.exclude_mwall
                                    or eng.patch_coarse_mask is not None
                                    or any(c["enabled"] for c in eng.cuts)
                                )
                                should_flatten = has_boundary and (
                                    eng.patch_coarse_mask is not None
                                    or any(c["enabled"] for c in eng.cuts)
                                )
                                if should_flatten and seq_h == self.state.current_seq(
                                    h
                                ):
                                    eng.flatten_streaming(
                                        warm_start=False,
                                        on_event=self._emit_from_worker,
                                        should_cancel=lambda hh=h, ss=seq_h: (
                                            ss != self.state.current_seq(hh)
                                        ),
                                    )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype == "export":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            out_dir = str(msg.get("out_dir") or self.state.export_dir)

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        exports: list[dict[str, Any]] = []
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            res = eng.export_patch_and_cuts(out_dir)
                            exports.append({"hemi": h, **res})
                        primary = exports[0]
                        self._emit_from_worker(
                            {
                                "type": "export_done",
                                **primary,
                                "exports": exports,
                            }
                        )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        if mtype in ("export_flatmap", "export_fullres"):
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            out_dir = str(msg.get("out_dir") or self.state.export_dir)
            fast = bool(msg.get("fast", False))

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        exports: list[dict[str, Any]] = []
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            res = eng.export_fullres_flatmap(
                                out_dir,
                                fast=fast,
                                on_event=self._emit_from_worker,
                            )
                            if res.get("cancelled"):
                                return
                            exports.append({"hemi": h, **res})
                        if not exports:
                            return
                        primary = exports[0]
                        self._emit_from_worker(
                            {
                                "type": "export_flatmap_done",
                                **primary,
                                "exports": exports,
                            }
                        )
                    finally:
                        self.state.is_busy = False

            self.state.executor.submit(self._run_job, task)
            return

        self._safe_write(
            json.dumps({"type": "error", "message": f"Unknown message type: {mtype!r}"})
        )


def make_app(
    engine: RealtimeFlattenEngine | None = None,
    export_dir: str = "",
    static_dir: Path | None = None,
    engines: dict[str, RealtimeFlattenEngine] | None = None,
) -> tuple[tornado.web.Application, ServerState]:
    """Create the Tornado web + WebSocket application."""
    sdir = static_dir if static_dir is not None else (HERE / "static")
    state = ServerState(export_dir=export_dir, engine=engine, engines=engines)
    app = tornado.web.Application(
        [
            (r"/", IndexHandler, {"static_dir": sdir}),
            (r"/api/health", HealthHandler, {"state": state}),
            (r"/api/fine-mesh", FineMeshHandler, {"state": state}),
            (r"/api/bary-map", BaryMapHandler, {"state": state}),
            (r"/api/fullres-flatmap", FullresFlatmapHandler, {"state": state}),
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
    parser.add_argument("--hemi", default="both", choices=["both", "lh", "rh"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--target-faces", type=int, default=16000)
    parser.add_argument(
        "-o",
        "--output-dir",
        "--export-dir",
        dest="export_dir",
        default=None,
        help="Default output directory for exported patches and cuts JSON (default: <subject_dir>/surf)",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    resolved = args.subject_dir_opt or args.subject_dir
    if not resolved:
        parser.error("subject_dir is required (positional or via --subject-dir)")
    args.subject_dir = resolved
    return args


def _resolve_parcellation_for_hemi(parcellation: str | None, hemi: str) -> str | None:
    if not parcellation:
        return None
    cand = Path(parcellation).expanduser()
    if not cand.is_file():
        return parcellation
    other = "rh" if hemi == "lh" else "lh"
    if cand.name.startswith(f"{hemi}."):
        return str(cand)
    if cand.name.startswith(f"{other}."):
        sibling = cand.with_name(f"{hemi}.{cand.name[len(other) + 1 :]}")
        return str(sibling) if sibling.is_file() else None
    return str(cand)


def _resolve_target_hemis(subject_dir: str, hemi: str) -> list[str]:
    h = hemi.strip().lower()
    if h in ("lh", "rh"):
        return [h]
    surf_dir = Path(subject_dir) / "surf"
    present = [
        cand for cand in ("lh", "rh") if (surf_dir / f"{cand}.inflated").is_file()
    ]
    return present if present else ["lh", "rh"]


async def _serve(
    subject_dir: str,
    hemi: str = "both",
    subjects_dir: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    target_faces: int = 16000,
    export_dir: str | None = None,
    open_browser: bool = True,
    template_path: str | None = None,
    parcellation: str | None = None,
) -> None:
    target_hemis = _resolve_target_hemis(subject_dir, hemi)
    print(
        f"Initializing RealtimeFlattenEngine ({subject_dir}, "
        f"hemis={', '.join(target_hemis)})..."
    )
    engines: dict[str, RealtimeFlattenEngine] = {}
    for h in target_hemis:
        parc_h = _resolve_parcellation_for_hemi(parcellation, h)
        engines[h] = RealtimeFlattenEngine(
            subject_dir=subject_dir,
            hemi=h,
            subjects_dir=subjects_dir,
            target_coarse_faces=target_faces,
            template_path=template_path,
            parcellation=parc_h,
        )

    first_eng = next(iter(engines.values()))
    surf_dir = first_eng.subject_dir / "surf"
    default_out_dir = (
        str(surf_dir)
        if surf_dir.is_dir()
        else str(
            Path(tempfile.gettempdir())
            / f"autoflatten_realtime_{first_eng.subject}_{'_'.join(target_hemis)}"
        )
    )
    out_dir = export_dir or default_out_dir
    app, state = make_app(engines=engines, export_dir=out_dir)
    app.listen(port, address=host)
    url = f"http://{host}:{port}/"
    total_ms = sum(e.startup_ms for e in engines.values())
    stats_str = ", ".join(
        f"{h}: {e.v_max:,} coarse / {len(e.pts_inf):,} fine verts ({e.startup_ms:.0f} ms)"
        for h, e in engines.items()
    )
    print(f"Ready in {total_ms:.0f} ms [{stats_str}]. Serving {url}")
    if open_browser:
        webbrowser.open(url)
    try:
        await asyncio.Event().wait()
    finally:
        state.shutdown()


def run_gui_server(
    subject_dir: str,
    hemi: str = "both",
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
