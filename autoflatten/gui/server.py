"""Tornado HTTP + WebSocket streaming server for real-time cortical flattening."""

from __future__ import annotations

import argparse
import asyncio
import errno
import json
import math
import secrets
import tempfile
import threading
import traceback
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

try:
    import tornado.httpserver
    import tornado.ioloop
    import tornado.netutil
    import tornado.web
    import tornado.websocket
except ImportError as exc:
    raise ImportError(
        "Tornado is required for the interactive editor server. "
        "Install it with: pip install tornado"
    ) from exc

from autoflatten.backend import normalize_backend_name, registered_backends
from autoflatten.mesh import TopologyError
from autoflatten.gui.engine import (
    _MAX_PATCH_UPLOAD_BYTES,
    RealtimeFlattenEngine,
    sanitize_export_suffix,
    suggest_next_suffix,
)
from autoflatten.project import (
    get_parcellations_dir,
    get_templates_dir,
    list_templates,
    sanitize_patch_name,
    sanitize_template_name,
    save_template_json,
)

HERE = Path(__file__).resolve().parent

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_WAYPOINTS: int = 256
_MAX_NAME_LEN: int = 128
_MAX_PENDING_JOBS: int = 24
_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "connect-src 'self' ws: wss:; "
    "img-src 'self' data:; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'none'"
)


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    return h in _LOOPBACK_HOSTS


def _extract_host_and_port(host_header: str) -> tuple[str, int | None]:
    raw = str(host_header or "").strip()
    if not raw:
        return "", None
    parsed = urllib.parse.urlsplit(f"//{raw}")
    hostname = (parsed.hostname or "").lower()
    try:
        port = parsed.port
    except ValueError:
        return "", None
    return hostname, port


def _allowed_hosts_for_bind(bind_host: str) -> frozenset[str]:
    cleaned = bind_host.strip().lower().strip("[]")
    if not cleaned or cleaned in _LOOPBACK_HOSTS:
        return _LOOPBACK_HOSTS
    if cleaned in ("0.0.0.0", "::"):
        return frozenset()  # Wildcard bind: auth_token protects non-loopback access
    return frozenset({*_LOOPBACK_HOSTS, cleaned})


def _safe_error_message(exc: Exception) -> str:
    if isinstance(
        exc, (ValueError, KeyError, FileNotFoundError, TopologyError, RuntimeError)
    ):
        return str(exc)
    return "Internal server error."


class ServerState:
    """Thread-safe shared server state protecting one or two hemisphere engines."""

    def __init__(
        self,
        export_dir: str,
        engine: RealtimeFlattenEngine | None = None,
        engines: dict[str, RealtimeFlattenEngine] | None = None,
        bind_host: str = "127.0.0.1",
        auth_token: str | None = None,
        default_export_suffix: str = "",
        browser_launch_token: str | None = None,
        gui_mode: str = "edit",
        templates_dir: str | None = None,
        parcellations_dir: str | None = None,
        initial_template_name: str = "",
        template_output_path: str | None = None,
        has_explicit_template: bool = False,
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
        self.gui_mode: str = "template" if gui_mode == "template" else "edit"
        self.templates_dir: str | None = templates_dir
        self.parcellations_dir: str | None = parcellations_dir
        self.initial_template_name: str = (
            sanitize_template_name(initial_template_name)
            if str(initial_template_name or "").strip()
            else ""
        )
        self.template_output_path: str | None = template_output_path
        self.has_explicit_template: bool = bool(has_explicit_template)
        self.bind_host = bind_host
        self.allowed_hosts: frozenset[str] = _allowed_hosts_for_bind(bind_host)
        self.auth_token: str | None = auth_token
        self._browser_launch_token: str | None = browser_launch_token
        self._launch_token_lock = threading.Lock()
        self.session_id: str = secrets.token_hex(8)
        self.csrf_token: str = secrets.token_urlsafe(24)
        self.default_export_suffix: str = sanitize_export_suffix(default_export_suffix)
        self._clients_lock = threading.Lock()
        self.clients: set[Any] = set()
        self.lock = threading.Lock()
        self.seq_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._pending_jobs: int = 0
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flatten")
        self._read_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="gui-read"
        )
        self.latest_flatten_seq: dict[str, int] = {h: 0 for h in self.hemis}
        self.is_busy = False

    def try_acquire_job_slot(self) -> bool:
        with self._pending_lock:
            if self._pending_jobs >= _MAX_PENDING_JOBS:
                return False
            self._pending_jobs += 1
            return True

    def release_job_slot(self) -> None:
        with self._pending_lock:
            if self._pending_jobs > 0:
                self._pending_jobs -= 1

    def consume_launch_token(self, candidate: str) -> bool:
        """Consume a single-use browser bootstrap token in constant time."""
        if not candidate:
            return False
        with self._launch_token_lock:
            tok = self._browser_launch_token
            if tok and secrets.compare_digest(candidate, tok):
                self._browser_launch_token = None
                return True
            return False

    def add_client(self, handler: Any) -> None:
        with self._clients_lock:
            self.clients.add(handler)

    def remove_client(self, handler: Any) -> None:
        with self._clients_lock:
            self.clients.discard(handler)

    def active_clients(self) -> list[Any]:
        with self._clients_lock:
            return list(self.clients)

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
        self.bump_seqs(list(self.hemis))
        self.executor.shutdown(wait=False, cancel_futures=True)
        self._read_executor.shutdown(wait=False, cancel_futures=True)


class _SecurityMixin:
    """Shared Host validation, optional token auth, Origin checks, and security headers."""

    state: ServerState
    _require_auth: bool = True

    def set_default_headers(self) -> None:
        self.set_header("X-Frame-Options", "DENY")  # type: ignore[attr-defined]
        self.set_header("X-Content-Type-Options", "nosniff")  # type: ignore[attr-defined]
        self.set_header("Referrer-Policy", "no-referrer")  # type: ignore[attr-defined]
        self.set_header("Content-Security-Policy", _CSP_HEADER)  # type: ignore[attr-defined]

    def _is_host_allowed(self) -> bool:
        allowed = self.state.allowed_hosts
        if not allowed:
            return True
        hostname, _ = _extract_host_and_port(self.request.host)  # type: ignore[attr-defined]
        return bool(hostname) and hostname in allowed

    def _is_origin_allowed(self, origin: str) -> bool:
        if not origin:
            return False
        parsed = urllib.parse.urlparse(origin)
        if parsed.scheme not in ("http", "https"):
            return False
        origin_host = (parsed.hostname or "").lower()
        if not origin_host:
            return False
        try:
            origin_port = parsed.port
        except ValueError:
            return False
        if origin_port is None:
            origin_port = 443 if parsed.scheme == "https" else 80

        req_host, req_port = _extract_host_and_port(self.request.host)  # type: ignore[attr-defined]
        if req_port is None:
            req_port = 443 if self.request.protocol == "https" else 80  # type: ignore[attr-defined]

        if origin_port != req_port:
            return False
        allowed = self.state.allowed_hosts
        if allowed:
            return origin_host in allowed
        return origin_host == req_host

    def _cookie_name(self, base: str) -> str:
        _, port = _extract_host_and_port(self.request.host)  # type: ignore[attr-defined]
        if port is None:
            port = 443 if self.request.protocol == "https" else 80  # type: ignore[attr-defined]
        return f"{base}_{port}"

    def _is_token_authorized(self) -> bool:
        expected = self.state.auth_token
        if not expected:
            return True
        candidates = [
            self.get_cookie(self._cookie_name("af_auth"), default=""),  # type: ignore[attr-defined]
            self.get_cookie("af_auth", default=""),  # type: ignore[attr-defined]
            self.request.headers.get("X-AutoFlatten-Auth", ""),  # type: ignore[attr-defined]
        ]
        for cand in candidates:
            if cand and secrets.compare_digest(str(cand), expected):
                return True
        return False

    def prepare(self) -> None:
        if not self._is_host_allowed():
            self.set_status(403)  # type: ignore[attr-defined]
            self.set_header("Content-Type", "application/json")  # type: ignore[attr-defined]
            self.finish(json.dumps({"error": "Forbidden Host header."}))  # type: ignore[attr-defined]
            return
        if self._require_auth and not self._is_token_authorized():
            self.set_status(403)  # type: ignore[attr-defined]
            self.set_header("Content-Type", "application/json")  # type: ignore[attr-defined]
            self.finish(json.dumps({"error": "Authentication required."}))  # type: ignore[attr-defined]
            return


class IndexHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Serve ``static/index.html`` on ``GET /``."""

    _require_auth = False

    def initialize(self, static_dir: Path, state: ServerState) -> None:
        self.static_dir = static_dir
        self.state = state

    def get(self) -> None:
        if self.state.auth_token:
            q_tok = self.get_query_argument("token", default="")
            valid_tok = bool(
                q_tok
                and (
                    secrets.compare_digest(q_tok, self.state.auth_token)
                    or self.state.consume_launch_token(q_tok)
                )
            )
            if valid_tok:
                self.set_cookie(
                    self._cookie_name("af_auth"),
                    self.state.auth_token,
                    path="/",
                    httponly=True,
                    samesite="Strict",
                )
                self.redirect("/")
                return
            if not self._is_token_authorized():
                self.set_status(403)
                self.set_header("Content-Type", "text/plain; charset=utf-8")
                self.finish(
                    "Authentication required. Open the tokenized URL printed in your terminal."
                )
                return

        index_path = self.static_dir / "index.html"
        if not index_path.exists():
            self.set_status(404)
            self.finish("UI not found.")
            return
        self.set_cookie(
            self._cookie_name("af_csrf"),
            self.state.csrf_token,
            path="/",
            samesite="Strict",
        )
        self.set_header("Content-Type", "text/html; charset=utf-8")
        self.set_header("Cache-Control", "no-store")
        self.finish(index_path.read_bytes())


class SafeStaticFileHandler(_SecurityMixin, tornado.web.StaticFileHandler):
    """Serve static assets with Host validation and security headers."""

    _require_auth = False

    def initialize(
        self, path: str, state: ServerState, default_filename: str | None = None
    ) -> None:
        super().initialize(path=path, default_filename=default_filename)
        self.state = state


class HealthHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Return server and engine status as JSON on ``GET /api/health``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        # Read lightweight per-engine summaries without taking the worker job lock
        # so /api/health stays instant and accurately reports busy=True during solves.
        eng = self.state.engine
        per_hemi = {h: e.get_health_summary() for h, e in self.state.engines.items()}
        primary = per_hemi[eng.hemi]
        payload = {
            "status": "ok",
            "gui_mode": self.state.gui_mode,
            "solver": eng._backend.name,
            "subject": eng.subject,
            "hemi": "both" if len(self.state.hemis) > 1 else eng.hemi,
            "hemis": list(self.state.hemis),
            "hemispheres": per_hemi,
            "n_fine_verts": primary["n_fine_verts"],
            "n_coarse_verts": primary["n_coarse_verts"],
            "n_coarse_faces": primary["n_coarse_faces"],
            "resolution_id": primary["resolution_id"],
            "n_cuts": primary["n_cuts"],
            "parcellation": primary["parcellation"],
            "parcellation_enabled": primary["parcellation_enabled"],
            "loaded_patch_name": primary["loaded_patch_name"],
            "busy": bool(self.state.is_busy),
        }
        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(json.dumps(payload))


class FineMeshHandler(_SecurityMixin, tornado.web.RequestHandler):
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

        blob = eng.pack_fine_mesh_binary()
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("Cache-Control", "no-store")
        self.finish(blob)


class BaryMapHandler(_SecurityMixin, tornado.web.RequestHandler):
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

        blob = eng.pack_bary_map_binary()
        self.set_header("Content-Type", "application/octet-stream")
        self.set_header("Cache-Control", "no-store")
        self.finish(blob)


class FullresFlatmapHandler(_SecurityMixin, tornado.web.RequestHandler):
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


class PatchesListHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Return allowlisted ``.patch.3d`` / ``_cuts.json`` files on ``GET /api/patches``."""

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

        patches = eng.list_available_patches([self.state.export_dir])
        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(json.dumps({"hemi": eng.hemi, "patches": patches}))


class LoadPatchUploadHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Upload and load a ``.patch.3d`` or ``_cuts.json`` file via ``POST /api/load-patch``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    async def post(self) -> None:
        origin = self.request.headers.get("Origin", "")
        if origin and not self._is_origin_allowed(origin):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Forbidden Origin."}))
            return

        csrf_hdr = self.request.headers.get("X-AutoFlatten-Token", "")
        if not csrf_hdr or not secrets.compare_digest(csrf_hdr, self.state.csrf_token):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Missing or invalid CSRF token."}))
            return

        raw_hemi = self.get_query_argument("hemi", default=self.state.default_hemi)
        try:
            eng = self.state.get_engine(raw_hemi)
        except ValueError as exc:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": str(exc)}))
            return

        raw_body = self.request.body or b""
        if len(raw_body) == 0:
            self.set_status(400)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Uploaded patch file is empty."}))
            return
        if len(raw_body) > _MAX_PATCH_UPLOAD_BYTES:
            self.set_status(413)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": (
                            f"Uploaded patch exceeds maximum size "
                            f"({_MAX_PATCH_UPLOAD_BYTES // (1024 * 1024)} MB)."
                        )
                    }
                )
            )
            return

        raw_name = self.request.headers.get(
            "X-Patch-Filename"
        ) or self.get_query_argument("filename", default="uploaded.patch.3d")
        safe_name = Path(str(raw_name)).name[:96] or "uploaded.patch.3d"

        if not self.state.try_acquire_job_slot():
            self.set_status(503)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": "Server busy: too many pending jobs. Please wait a moment."
                    }
                )
            )
            return

        self.state.bump_seq(eng.hemi)

        def _do_load() -> tuple[dict[str, Any], dict[str, bool]]:
            try:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        if safe_name.lower().endswith(".json"):
                            res_inner = eng.load_cuts_json_bytes(
                                raw_body, label=safe_name
                            )
                        else:
                            res_inner = eng.load_patch_bytes(raw_body, label=safe_name)
                        return res_inner, eng.get_history_payload()
                    finally:
                        self.state.is_busy = False
            finally:
                self.state.release_job_slot()

        try:
            loop = asyncio.get_running_loop()
            res, hist = await loop.run_in_executor(self.state.executor, _do_load)
        except Exception as exc:
            traceback.print_exc()
            self.set_status(400 if isinstance(exc, ValueError) else 500)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": _safe_error_message(exc)}))
            return

        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(
            json.dumps(
                {
                    "status": "ok",
                    "hemi": eng.hemi,
                    **res,
                    **hist,
                }
            )
        )


class TemplatesListHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Return available library and built-in templates on ``GET /api/templates``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    def get(self) -> None:
        tpl_dir = str(get_templates_dir(self.state.templates_dir))
        templates = list_templates(self.state.templates_dir)
        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(json.dumps({"templates_dir": tpl_dir, "templates": templates}))


class LoadParcellationUploadHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Upload and load a FreeSurfer ``.annot`` file via ``POST /api/load-parcellation``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    async def post(self) -> None:
        origin = self.request.headers.get("Origin", "")
        if origin and not self._is_origin_allowed(origin):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Forbidden Origin."}))
            return

        csrf_hdr = self.request.headers.get("X-AutoFlatten-Token", "")
        if not csrf_hdr or not secrets.compare_digest(csrf_hdr, self.state.csrf_token):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Missing or invalid CSRF token."}))
            return

        raw_name = self.request.headers.get(
            "X-Parcellation-Filename"
        ) or self.get_query_argument("filename", default="uploaded.annot")
        safe_name = Path(str(raw_name)).name[:128] or "uploaded.annot"
        raw_hemi = self.get_query_argument("hemi", default="").strip().lower()
        if not raw_hemi:
            lname = safe_name.lower()
            if lname.startswith("lh."):
                raw_hemi = "lh"
            elif lname.startswith("rh."):
                raw_hemi = "rh"
            else:
                raw_hemi = self.state.default_hemi
        try:
            eng = self.state.get_engine(raw_hemi)
        except ValueError as exc:
            self.set_status(404)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": str(exc)}))
            return

        raw_body = self.request.body or b""
        if len(raw_body) == 0:
            self.set_status(400)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Uploaded parcellation file is empty."}))
            return
        if len(raw_body) > _MAX_PATCH_UPLOAD_BYTES:
            self.set_status(413)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": (
                            f"Uploaded parcellation exceeds maximum size "
                            f"({_MAX_PATCH_UPLOAD_BYTES // (1024 * 1024)} MB)."
                        )
                    }
                )
            )
            return

        save_to_lib = self.get_query_argument(
            "save_to_library", default="0"
        ).lower() in (
            "1",
            "true",
            "yes",
        )

        if not self.state.try_acquire_job_slot():
            self.set_status(503)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": "Server busy: too many pending jobs. Please wait a moment."
                    }
                )
            )
            return

        def _do_load() -> dict[str, Any]:
            try:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        return eng.load_parcellation_bytes(
                            raw_body,
                            filename=safe_name,
                            save_to_library=save_to_lib,
                        )
                    finally:
                        self.state.is_busy = False
            finally:
                self.state.release_job_slot()

        try:
            loop = asyncio.get_running_loop()
            res = await loop.run_in_executor(self.state.executor, _do_load)
        except Exception as exc:
            traceback.print_exc()
            self.set_status(400 if isinstance(exc, ValueError) else 500)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": _safe_error_message(exc)}))
            return

        # Broadcast updated parcellation to active WebSocket clients
        ws_msg = json.dumps(
            {
                "type": "parcellation_updated",
                "hemi": eng.hemi,
                "parcellation": res["parcellation"],
                "parcellations": res["parcellations"],
                "saved_path": res.get("saved_path"),
            }
        )
        for client in self.state.active_clients():
            if not getattr(client, "_closed", True):
                client.ioloop.add_callback(client._safe_write, ws_msg)

        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(
            json.dumps(
                {
                    "status": "ok",
                    "hemi": eng.hemi,
                    "parcellation": {
                        "id": res["parcellation"]["id"],
                        "label": res["parcellation"]["label"],
                        "n_parcels": res["parcellation"]["n_parcels"],
                    },
                    "parcellations": res["parcellations"],
                    "saved_path": res.get("saved_path"),
                }
            )
        )


class LoadTemplateUploadHandler(_SecurityMixin, tornado.web.RequestHandler):
    """Upload and load a template JSON file across loaded hemispheres via ``POST /api/load-template``."""

    def initialize(self, state: ServerState) -> None:
        self.state = state

    async def post(self) -> None:
        origin = self.request.headers.get("Origin", "")
        if origin and not self._is_origin_allowed(origin):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Forbidden Origin."}))
            return

        csrf_hdr = self.request.headers.get("X-AutoFlatten-Token", "")
        if not csrf_hdr or not secrets.compare_digest(csrf_hdr, self.state.csrf_token):
            self.set_status(403)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Missing or invalid CSRF token."}))
            return

        raw_body = self.request.body or b""
        if len(raw_body) == 0:
            self.set_status(400)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": "Uploaded template file is empty."}))
            return
        if len(raw_body) > _MAX_PATCH_UPLOAD_BYTES:
            self.set_status(413)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": (
                            f"Uploaded template exceeds maximum size "
                            f"({_MAX_PATCH_UPLOAD_BYTES // (1024 * 1024)} MB)."
                        )
                    }
                )
            )
            return

        raw_name = self.request.headers.get(
            "X-Template-Filename"
        ) or self.get_query_argument("filename", default="uploaded_template.json")
        safe_name = Path(str(raw_name)).name[:128] or "uploaded_template.json"

        if not self.state.try_acquire_job_slot():
            self.set_status(503)
            self.set_header("Content-Type", "application/json")
            self.finish(
                json.dumps(
                    {
                        "error": "Server busy: too many pending jobs. Please wait a moment."
                    }
                )
            )
            return

        self.state.bump_seqs(list(self.state.hemis))

        def _do_load() -> list[dict[str, Any]]:
            try:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        loaded: list[dict[str, Any]] = []
                        last_err: Exception | None = None
                        for h in self.state.hemis:
                            eng = self.state.engines[h]
                            try:
                                res = eng.load_template_bytes(raw_body, label=safe_name)
                                loaded.append(
                                    {
                                        "hemi": h,
                                        **res,
                                        **eng.get_history_payload(),
                                    }
                                )
                            except ValueError as exc:
                                last_err = exc
                        if not loaded:
                            if last_err is not None:
                                raise last_err
                            raise ValueError(
                                "Uploaded template did not match any loaded hemisphere."
                            )
                        return loaded
                    finally:
                        self.state.is_busy = False
            finally:
                self.state.release_job_slot()

        try:
            loop = asyncio.get_running_loop()
            loaded_list = await loop.run_in_executor(self.state.executor, _do_load)
        except Exception as exc:
            traceback.print_exc()
            self.set_status(400 if isinstance(exc, ValueError) else 500)
            self.set_header("Content-Type", "application/json")
            self.finish(json.dumps({"error": _safe_error_message(exc)}))
            return

        self.set_header("Content-Type", "application/json")
        self.set_header("Cache-Control", "no-store")
        self.finish(
            json.dumps(
                {
                    "status": "ok",
                    "filename": safe_name,
                    "hemis": loaded_list,
                }
            )
        )


class FlattenWebSocketHandler(_SecurityMixin, tornado.websocket.WebSocketHandler):
    """Bidirectional WebSocket protocol for interactive cutting and live flattening."""

    def initialize(self, state: ServerState) -> None:
        self.state = state
        self.ioloop = tornado.ioloop.IOLoop.current()
        self._closed = False

    def prepare(self) -> None:
        super().prepare()
        if self._finished:
            return
        if self.state.auth_token is not None and not self.request.headers.get(
            "X-AutoFlatten-Auth"
        ):
            origin = self.request.headers.get("Origin", "")
            if not origin or not self._is_origin_allowed(origin):
                self.set_status(403)
                self.set_header("Content-Type", "application/json")
                self.finish(json.dumps({"error": "Forbidden Origin."}))

    def check_origin(self, origin: str) -> bool:
        return self._is_origin_allowed(origin)

    def open(self) -> None:
        self._closed = False
        self.state.add_client(self)

        def _build_and_send_init() -> None:
            try:
                avail_hemis = list(self.state.hemis)
                total_startup_ms = float(
                    round(sum(e.startup_ms for e in self.state.engines.values()), 2)
                )
                avail_templates = list_templates(self.state.templates_dir)
                tpl_dir_str = str(get_templates_dir(self.state.templates_dir))
                parc_dir_str = str(get_parcellations_dir(self.state.parcellations_dir))
                for h in avail_hemis:
                    if self._closed:
                        return
                    eng = self.state.engines[h]
                    with eng._read_lock:
                        payload = eng.get_init_payload()
                    payload["session_id"] = self.state.session_id
                    payload["gui_mode"] = self.state.gui_mode
                    payload["templates_dir"] = tpl_dir_str
                    payload["parcellations_dir"] = parc_dir_str
                    payload["initial_template_name"] = self.state.initial_template_name
                    payload["template_output_path"] = self.state.template_output_path
                    payload["has_explicit_template"] = self.state.has_explicit_template
                    payload["available_templates"] = avail_templates
                    payload["template_summary"] = eng.get_template_hemi_summary()
                    payload["available_hemis"] = avail_hemis
                    payload["total_startup_ms"] = total_startup_ms
                    payload["can_autoload_cuts"] = eng.can_autoload_cuts(
                        [self.state.export_dir]
                    )
                    payload["default_export_suffix"] = self.state.default_export_suffix
                    payload["available_patches"] = eng.list_available_patches(
                        [self.state.export_dir]
                    )
                    self._emit_from_worker(payload, broadcast=False)
            except Exception as exc:
                traceback.print_exc()
                self._emit_from_worker(
                    {"type": "error", "message": _safe_error_message(exc)},
                    broadcast=False,
                )

        self.state.executor.submit(_build_and_send_init)

    def on_close(self) -> None:
        self._closed = True
        self.state.remove_client(self)

    def _safe_write(self, text: str) -> None:
        if self._closed:
            return
        try:
            self.write_message(text)
        except tornado.websocket.WebSocketClosedError:
            self._closed = True

    def _emit_from_worker(
        self, event: dict[str, Any], *, broadcast: bool = True
    ) -> None:
        text = json.dumps(event)
        if broadcast:
            targets = self.state.active_clients()
            if not targets and not self._closed:
                targets = [self]
            for client in targets:
                if not client._closed:
                    client.ioloop.add_callback(client._safe_write, text)
        elif not self._closed:
            self.ioloop.add_callback(self._safe_write, text)

    def _build_error_payload(
        self, exc_or_msg: Exception | str, sync_hemi: str | None = None
    ) -> dict[str, Any]:
        msg_str = (
            _safe_error_message(exc_or_msg)
            if isinstance(exc_or_msg, Exception)
            else str(exc_or_msg)
        )
        payload: dict[str, Any] = {"type": "error", "message": msg_str}
        if sync_hemi and sync_hemi in self.state.engines:
            eng = self.state.engines[sync_hemi]
            with eng._read_lock:
                payload["hemi"] = sync_hemi
                payload["cuts"] = eng.get_cuts_payload()
                payload["mwall"] = eng.get_mwall_payload()
                payload["patch"] = eng.get_patch_payload()
                payload.update(eng.get_history_payload())
        return payload

    def _submit_job(
        self,
        fn: Callable[..., None],
        *,
        bump_hemis: list[str] | None = None,
        sync_hemi: str | None = None,
    ) -> bool:
        if not self.state.try_acquire_job_slot():
            self._safe_write(
                json.dumps(
                    {
                        "type": "error",
                        "message": "Server busy: too many pending jobs. Please wait a moment.",
                    }
                )
            )
            return False

        seqs = self.state.bump_seqs(bump_hemis) if bump_hemis else None

        def _wrapped() -> None:
            try:
                if seqs is not None:
                    fn(seqs)
                else:
                    fn()
            except Exception as exc:
                traceback.print_exc()
                self._emit_from_worker(
                    self._build_error_payload(exc, sync_hemi=sync_hemi)
                )
            finally:
                self.state.release_job_slot()

        self.state.executor.submit(_wrapped)
        return True

    def on_message(self, message: str | bytes) -> None:
        if isinstance(message, bytes):
            try:
                message = message.decode("utf-8")
            except UnicodeDecodeError:
                self._safe_write(
                    json.dumps(
                        {"type": "error", "message": "Invalid UTF-8 WebSocket frame."}
                    )
                )
                return
        try:
            msg = json.loads(message)
        except json.JSONDecodeError as exc:
            self._safe_write(
                json.dumps({"type": "error", "message": f"Invalid JSON: {exc}"})
            )
            return
        if not isinstance(msg, dict):
            self._safe_write(
                json.dumps(
                    {
                        "type": "error",
                        "message": "WebSocket payload must be a JSON object.",
                    }
                )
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

            def task(seqs: dict[str, int]) -> None:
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
                                        **eng.get_history_payload(),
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
                                        **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=target_hemis)
            return

        if mtype == "load_discovered_patch":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            patch_id = msg.get("patch_id") or msg.get("id")
            if not isinstance(patch_id, str) or not patch_id.strip():
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "load_discovered_patch requires 'patch_id'.",
                        }
                    )
                )
                return
            auto_flatten = bool(msg.get("auto_flatten", True))
            h = eng.hemi

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        res = eng.load_discovered_patch(
                            patch_id.strip(), [self.state.export_dir]
                        )
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": res["cuts"],
                                "mwall": res["mwall"],
                                "patch": res["patch"],
                                "cuts_source": res["cuts_source"],
                                "loaded_patch_name": res.get("loaded_patch_name"),
                                **eng.get_history_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            has_boundary = bool(
                                eng.exclude_mwall
                                or eng.patch_coarse_mask is not None
                                or any(c["enabled"] for c in eng.cuts)
                            )
                            if has_boundary:
                                eng.flatten_streaming(
                                    warm_start=False,
                                    on_event=self._emit_from_worker,
                                    should_cancel=lambda: seq
                                    != self.state.current_seq(h),
                                )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task, bump_hemis=[h])
            return

        if mtype in ("undo", "redo"):
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            auto_flatten = bool(msg.get("auto_flatten", True))
            is_undo = mtype == "undo"
            h = eng.hemi

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        res = eng.undo() if is_undo else eng.redo()
                        if not res.get("changed"):
                            self._emit_from_worker(
                                {
                                    "type": "history_updated",
                                    "hemi": h,
                                    **eng.get_history_payload(),
                                }
                            )
                            return
                        self._emit_from_worker(
                            {
                                "type": "cuts_updated",
                                "hemi": h,
                                "cuts": res["cuts"],
                                "mwall": res["mwall"],
                                "patch": res["patch"],
                                "loaded_patch_name": res.get("loaded_patch_name"),
                                "history_op": "undo" if is_undo else "redo",
                                **eng.get_history_payload(),
                            }
                        )
                        if auto_flatten and seq == self.state.current_seq(h):
                            has_boundary = bool(
                                eng.exclude_mwall
                                or eng.patch_coarse_mask is not None
                                or any(c["enabled"] for c in eng.cuts)
                            )
                            if has_boundary:
                                eng.flatten_streaming(
                                    warm_start=False,
                                    on_event=self._emit_from_worker,
                                    should_cancel=lambda: seq
                                    != self.state.current_seq(h),
                                )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task, bump_hemis=[h])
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
            if (has_fine and len(waypoints_fine) > _MAX_WAYPOINTS) or (
                has_coarse and len(waypoints) > _MAX_WAYPOINTS
            ):
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": f"Too many waypoints (max {_MAX_WAYPOINTS}).",
                        }
                    )
                )
                return
            snap_to_mwall = bool(msg.get("snap_to_mwall", True))
            raw_name = msg.get("name")
            name = (
                str(raw_name).strip()[:_MAX_NAME_LEN]
                if isinstance(raw_name, str) and raw_name.strip()
                else None
            )
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            h = eng.hemi

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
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
                                **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=[h], sync_hemi=h)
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
                        self._build_error_payload(
                            "update_cut requires 'cut_id' and at least 2 'waypoints_fine' or 'waypoints_coarse'.",
                            sync_hemi=eng.hemi,
                        )
                    )
                )
                return
            if (has_fine and len(waypoints_fine) > _MAX_WAYPOINTS) or (
                has_coarse and len(waypoints) > _MAX_WAYPOINTS
            ):
                self._safe_write(
                    json.dumps(
                        self._build_error_payload(
                            f"Too many waypoints (max {_MAX_WAYPOINTS}).",
                            sync_hemi=eng.hemi,
                        )
                    )
                )
                return
            snap_to_mwall = (
                bool(msg["snap_to_mwall"]) if "snap_to_mwall" in msg else None
            )
            raw_name = msg.get("name")
            name = (
                str(raw_name).strip()[:_MAX_NAME_LEN]
                if isinstance(raw_name, str) and raw_name.strip()
                else None
            )
            auto_flatten = bool(msg.get("auto_flatten", False))
            warm_start = bool(msg.get("warm_start", True))
            h = eng.hemi

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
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
                                **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=[h], sync_hemi=h)
            return

        if mtype == "set_patch":
            try:
                eng = self.state.get_engine(raw_hemi)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            patch_type = str(msg.get("patch_type", "full")).lower()
            auto_flatten = bool(msg.get("auto_flatten", True))
            sync_other_hemi = bool(msg.get("sync_other_hemi", False))
            h = eng.hemi
            bump_list = (
                list(self.state.hemis)
                if (patch_type == "parcels" and sync_other_hemi)
                else [h]
            )

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        updated_hemis: list[str] = [h]
                        if patch_type == "full":
                            if "apply_cuts" in msg:
                                eng.apply_cuts_in_subpatch = bool(msg["apply_cuts"])
                            patch_payload = eng.clear_subpatch()
                        elif patch_type == "preset":
                            rad_val = (
                                float(msg["radius_mm"])
                                if msg.get("radius_mm") is not None
                                else None
                            )
                            if rad_val is not None and not math.isfinite(rad_val):
                                raise ValueError("radius_mm must be finite.")
                            patch_payload = eng.set_subpatch_preset(
                                preset_id=str(msg.get("preset_id", "atl")),
                                radius_mm=rad_val,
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
                            rad_val = float(msg.get("radius_mm", 55.0))
                            if not math.isfinite(rad_val):
                                raise ValueError("radius_mm must be finite.")
                            raw_pname = msg.get("name")
                            clean_pname = (
                                str(raw_pname).strip()[:_MAX_NAME_LEN]
                                if isinstance(raw_pname, str) and raw_pname.strip()
                                else None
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
                                radius_mm=rad_val,
                                preset_id=msg.get("preset_id"),
                                name=clean_pname,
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
                            if (
                                isinstance(wps_fine, list)
                                and len(wps_fine) > _MAX_WAYPOINTS
                            ) or (isinstance(wps, list) and len(wps) > _MAX_WAYPOINTS):
                                raise ValueError(
                                    f"Too many boundary waypoints (max {_MAX_WAYPOINTS})."
                                )
                            raw_pname = msg.get("name")
                            clean_pname = (
                                str(raw_pname).strip()[:_MAX_NAME_LEN]
                                if isinstance(raw_pname, str) and raw_pname.strip()
                                else None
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
                                name=clean_pname,
                            )
                        elif patch_type == "parcels":
                            raw_pids = msg.get("parcel_ids")
                            raw_pnames = msg.get("parcel_names")
                            parc_id = (
                                str(msg["parcellation_id"]).strip()
                                if isinstance(msg.get("parcellation_id"), str)
                                and msg["parcellation_id"].strip()
                                else None
                            )
                            raw_pname = msg.get("name")
                            clean_pname = (
                                str(raw_pname).strip()[:_MAX_NAME_LEN]
                                if isinstance(raw_pname, str) and raw_pname.strip()
                                else None
                            )
                            patch_payload = eng.set_subpatch_parcels(
                                parcellation_id=parc_id,
                                parcel_ids=(
                                    [int(x) for x in raw_pids]
                                    if isinstance(raw_pids, list)
                                    else None
                                ),
                                parcel_names=(
                                    [str(x) for x in raw_pnames]
                                    if isinstance(raw_pnames, list)
                                    else None
                                ),
                                apply_cuts=(
                                    bool(msg["apply_cuts"])
                                    if "apply_cuts" in msg
                                    else None
                                ),
                                name=clean_pname,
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
                                **eng.get_history_payload(),
                            }
                        )

                        # Optionally mirror parcel-based patch to the opposite hemisphere by parcel names
                        if patch_type == "parcels" and sync_other_hemi:
                            active_pid = eng.patch_parcellation_id
                            fine_entry = (
                                eng._parcellation_fine_cache.get(active_pid)
                                if active_pid
                                else None
                            )
                            if fine_entry is not None and eng.patch_parcel_ids:
                                sel_names = [
                                    str(fine_entry["parcels"][pid_i]["name"])
                                    for pid_i in eng.patch_parcel_ids
                                    if 0 <= pid_i < len(fine_entry["parcels"])
                                ]
                                for oh in self.state.hemis:
                                    if oh == h:
                                        continue
                                    oeng = self.state.engines[oh]
                                    try:
                                        opayload = oeng.set_subpatch_parcels(
                                            parcellation_id=active_pid,
                                            parcel_names=sel_names,
                                            apply_cuts=(
                                                bool(msg["apply_cuts"])
                                                if "apply_cuts" in msg
                                                else None
                                            ),
                                            name=clean_pname,
                                        )
                                        self._emit_from_worker(
                                            {
                                                "type": "patch_updated",
                                                "hemi": oh,
                                                "patch": opayload,
                                                **oeng.get_history_payload(),
                                            }
                                        )
                                        updated_hemis.append(oh)
                                    except Exception as exc_other:
                                        self._emit_from_worker(
                                            {
                                                "type": "error",
                                                "message": (
                                                    f"Could not sync parcels to {oh.upper()}: "
                                                    f"{_safe_error_message(exc_other)}"
                                                ),
                                            }
                                        )

                        if auto_flatten:
                            for uh in updated_hemis:
                                seq_u = seqs.get(uh, seq)
                                if seq_u == self.state.current_seq(uh):
                                    self.state.engines[uh].flatten_streaming(
                                        warm_start=False,
                                        on_event=self._emit_from_worker,
                                        should_cancel=lambda hh=uh, ss=seq_u: (
                                            ss != self.state.current_seq(hh)
                                        ),
                                    )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task, bump_hemis=bump_list, sync_hemi=h)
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

            def task(seqs: dict[str, int]) -> None:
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
                                    **eng.get_history_payload(),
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

            self._submit_job(
                task,
                bump_hemis=target_hemis,
                sync_hemi=target_hemis[0] if len(target_hemis) == 1 else None,
            )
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

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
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
                                **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=[h], sync_hemi=h)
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

            def task(seqs: dict[str, int]) -> None:
                seq = seqs[h]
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
                                **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=[h], sync_hemi=h)
            return

        if mtype == "clear_cuts":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            auto_flatten = bool(msg.get("auto_flatten", False))

            def task(seqs: dict[str, int]) -> None:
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
                                    **eng.get_history_payload(),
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

            self._submit_job(task, bump_hemis=target_hemis)
            return

        if mtype == "flatten":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            warm_start = bool(msg.get("warm_start", False))

            def task(seqs: dict[str, int]) -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        for h in target_hemis:
                            seq_h = seqs[h]
                            if seq_h != self.state.current_seq(h):
                                self._emit_from_worker(
                                    {"type": "flatten_cancelled", "hemi": h}
                                )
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

            self._submit_job(task, bump_hemis=target_hemis)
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
                                payload = eng.load_parcellation(
                                    str(parc_name), allow_file_path=False
                                )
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

            self._submit_job(task)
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

            def task(seqs: dict[str, int]) -> None:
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

            self._submit_job(task, bump_hemis=target_hemis)
            return

        if mtype == "export":
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
                raw_suffix = (
                    msg["suffix"]
                    if "suffix" in msg
                    else self.state.default_export_suffix
                )
                clean_suffix = sanitize_export_suffix(
                    str(raw_suffix) if raw_suffix is not None else ""
                )
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            out_dir = self.state.export_dir
            save_cuts_json = bool(msg.get("save_cuts_json", True))
            overwrite = bool(msg.get("overwrite", False))

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        target_engines = [self.state.engines[h] for h in target_hemis]
                        if not overwrite:
                            existing: list[str] = []
                            for eng in target_engines:
                                existing.extend(
                                    eng.check_export_conflicts(
                                        out_dir,
                                        suffix=clean_suffix,
                                        include_flatmap=False,
                                        save_cuts_json=save_cuts_json,
                                    )
                                )
                            if existing:
                                suggested = suggest_next_suffix(
                                    out_dir,
                                    target_engines,
                                    clean_suffix,
                                    include_flatmap=False,
                                    save_cuts_json=save_cuts_json,
                                )
                                self._emit_from_worker(
                                    {
                                        "type": "export_conflict",
                                        "export_action": "export",
                                        "hemi": raw_hemi or self.state.default_hemi,
                                        "suffix": clean_suffix,
                                        "suggested_suffix": suggested,
                                        "existing_files": existing,
                                        "save_cuts_json": save_cuts_json,
                                    }
                                )
                                return

                        exports: list[dict[str, Any]] = []
                        patch_counts: dict[str, int] = {}
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            res = eng.export_patch_and_cuts(
                                out_dir,
                                suffix=clean_suffix,
                                save_cuts_json=save_cuts_json,
                            )
                            exports.append({"hemi": h, **res})
                            patch_counts[h] = len(
                                eng.list_available_patches([self.state.export_dir])
                            )
                        primary = exports[0]
                        self._emit_from_worker(
                            {
                                "type": "export_done",
                                **primary,
                                "exports": exports,
                                "available_patch_counts": patch_counts,
                            }
                        )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task)
            return

        if mtype in ("export_flatmap", "export_fullres"):
            try:
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=False)
                raw_suffix = (
                    msg["suffix"]
                    if "suffix" in msg
                    else self.state.default_export_suffix
                )
                clean_suffix = sanitize_export_suffix(
                    str(raw_suffix) if raw_suffix is not None else ""
                )
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            out_dir = self.state.export_dir
            fast = bool(msg.get("fast", False))
            save_cuts_json = bool(msg.get("save_cuts_json", True))
            overwrite = bool(msg.get("overwrite", False))

            def task(seqs: dict[str, int]) -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        target_engines = [self.state.engines[h] for h in target_hemis]
                        if not overwrite:
                            existing: list[str] = []
                            for eng in target_engines:
                                existing.extend(
                                    eng.check_export_conflicts(
                                        out_dir,
                                        suffix=clean_suffix,
                                        include_flatmap=True,
                                        save_cuts_json=save_cuts_json,
                                    )
                                )
                            if existing:
                                suggested = suggest_next_suffix(
                                    out_dir,
                                    target_engines,
                                    clean_suffix,
                                    include_flatmap=True,
                                    save_cuts_json=save_cuts_json,
                                )
                                self._emit_from_worker(
                                    {
                                        "type": "export_conflict",
                                        "export_action": "export_flatmap",
                                        "hemi": raw_hemi or self.state.default_hemi,
                                        "suffix": clean_suffix,
                                        "suggested_suffix": suggested,
                                        "existing_files": existing,
                                        "save_cuts_json": save_cuts_json,
                                        "fast": fast,
                                    }
                                )
                                return

                        exports: list[dict[str, Any]] = []
                        patch_counts: dict[str, int] = {}
                        for h in target_hemis:
                            seq_h = seqs[h]
                            if seq_h != self.state.current_seq(h):
                                self._emit_from_worker(
                                    {
                                        "type": "export_flatmap_cancelled",
                                        "hemi": h,
                                        "completed": exports,
                                        "available_patch_counts": patch_counts,
                                        "message": (
                                            f"Full-res export cancelled before {h.upper()} "
                                            "due to a newer edit."
                                        ),
                                    }
                                )
                                return
                            eng = self.state.engines[h]
                            res = eng.export_fullres_flatmap(
                                out_dir,
                                fast=fast,
                                suffix=clean_suffix,
                                save_cuts_json=save_cuts_json,
                                on_event=self._emit_from_worker,
                                should_cancel=lambda hh=h, ss=seq_h: (
                                    ss != self.state.current_seq(hh)
                                ),
                            )
                            if res.get("cancelled"):
                                self._emit_from_worker(
                                    {
                                        "type": "export_flatmap_cancelled",
                                        "hemi": h,
                                        "completed": exports,
                                        "available_patch_counts": patch_counts,
                                        "message": (
                                            f"Full-res export cancelled during {h.upper()} "
                                            "due to a newer edit."
                                        ),
                                    }
                                )
                                return
                            exports.append({"hemi": h, **res})
                            patch_counts[h] = len(
                                eng.list_available_patches([self.state.export_dir])
                            )
                        if not exports:
                            return
                        primary = exports[0]
                        self._emit_from_worker(
                            {
                                "type": "export_flatmap_done",
                                **primary,
                                "exports": exports,
                                "available_patch_counts": patch_counts,
                            }
                        )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task, bump_hemis=target_hemis)
            return

        if mtype == "load_saved_template":
            raw_tpl_name = msg.get("template_name") or msg.get("name")
            if not isinstance(raw_tpl_name, str) or not raw_tpl_name.strip():
                self._safe_write(
                    json.dumps(
                        {
                            "type": "error",
                            "message": "load_saved_template requires 'template_name'.",
                        }
                    )
                )
                return
            raw_source = msg.get("source")
            try:
                clean_tname = sanitize_template_name(raw_tpl_name)
                target_hemis = self.state.resolve_hemis(raw_hemi, default_all=True)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return
            auto_flatten = bool(msg.get("auto_flatten", True))

            def task(seqs: dict[str, int]) -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        avail = list_templates(self.state.templates_dir)
                        chosen = None
                        for entry in avail:
                            if entry["name"] == clean_tname and (
                                not raw_source or entry["source"] == raw_source
                            ):
                                chosen = entry
                                break
                        if chosen is None:
                            raise FileNotFoundError(
                                f"Template {clean_tname!r} not found in template library."
                            )
                        tpl_path = chosen["path"]
                        loaded_hemis: list[str] = []
                        last_err: Exception | None = None
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            try:
                                cuts = eng.load_template_cuts(template_path=tpl_path)
                                self._emit_from_worker(
                                    {
                                        "type": "cuts_updated",
                                        "hemi": h,
                                        "cuts": cuts,
                                        "mwall": eng.get_mwall_payload(),
                                        "patch": eng.get_patch_payload(),
                                        "cuts_source": "template",
                                        "template_name": clean_tname,
                                        "template_patch_name": chosen.get("patch_name")
                                        or "",
                                        **eng.get_history_payload(),
                                    }
                                )
                                loaded_hemis.append(h)
                            except ValueError as exc_h:
                                last_err = exc_h
                        if not loaded_hemis:
                            if last_err is not None:
                                raise last_err
                            raise ValueError(
                                f"Template {clean_tname!r} has no entries for the loaded hemisphere(s)."
                            )
                        if auto_flatten:
                            for h in loaded_hemis:
                                seq_h = seqs[h]
                                if seq_h == self.state.current_seq(h):
                                    self.state.engines[h].flatten_streaming(
                                        warm_start=False,
                                        on_event=self._emit_from_worker,
                                        should_cancel=lambda hh=h, ss=seq_h: (
                                            ss != self.state.current_seq(hh)
                                        ),
                                    )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task, bump_hemis=target_hemis)
            return

        if mtype == "save_template":
            raw_name = msg.get("name") or msg.get("template_name")
            try:
                clean_name = sanitize_template_name(str(raw_name or ""))
                clean_patch_name = sanitize_patch_name(
                    str(msg.get("patch_name") or clean_name)
                )
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return

            raw_hemis = msg.get("hemis")
            try:
                if isinstance(raw_hemis, list) and raw_hemis:
                    target_hemis = []
                    for rh in raw_hemis:
                        resolved_h = self.state.resolve_hemis(
                            str(rh), default_all=False
                        )[0]
                        if resolved_h not in target_hemis:
                            target_hemis.append(resolved_h)
                else:
                    target_hemis = self.state.resolve_hemis(raw_hemi, default_all=True)
            except ValueError as exc:
                self._safe_write(json.dumps({"type": "error", "message": str(exc)}))
                return

            save_to_library = bool(
                msg.get(
                    "save_to_library",
                    self.state.template_output_path is None,
                )
            )
            overwrite = bool(msg.get("overwrite", False))

            def task() -> None:
                with self.state.lock:
                    self.state.is_busy = True
                    try:
                        if save_to_library:
                            tpl_dir = get_templates_dir(self.state.templates_dir)
                            target_path = (tpl_dir / f"{clean_name}.json").resolve()
                        elif self.state.template_output_path:
                            out_spec = (
                                Path(self.state.template_output_path)
                                .expanduser()
                                .resolve()
                            )
                            if out_spec.suffix.lower() == ".json":
                                target_path = out_spec
                            else:
                                target_path = (
                                    out_spec / f"{clean_name}.json"
                                ).resolve()
                        else:
                            target_path = (
                                Path(self.state.export_dir).resolve()
                                / f"{clean_name}.json"
                            )

                        if target_path.exists() and not overwrite:
                            self._emit_from_worker(
                                {
                                    "type": "template_save_conflict",
                                    "name": clean_name,
                                    "patch_name": clean_patch_name or "",
                                    "target_path": str(target_path),
                                    "filename": target_path.name,
                                    "save_to_library": save_to_library,
                                    "hemis": target_hemis,
                                }
                            )
                            return

                        combined: dict[str, Any] = {
                            "patch_name": clean_patch_name or clean_name,
                            "source_subject": "fsaverage",
                        }
                        summaries: list[dict[str, Any]] = []
                        for h in target_hemis:
                            eng = self.state.engines[h]
                            h_dict, h_sum = eng.build_template_hemi_dict()
                            if not h_dict:
                                raise ValueError(
                                    f"{h.upper()} has no sub-patch, medial wall, or enabled cuts to save."
                                )
                            combined.update(h_dict)
                            summaries.append(h_sum)

                        saved_path = save_template_json(
                            combined, target_path, overwrite=overwrite
                        )

                        # Build copy-ready CLI command for applying to individual subjects
                        if save_to_library:
                            if self.state.templates_dir:
                                cli_cmd = (
                                    f"autoflatten <subject_dir> --template-file {clean_name} "
                                    f"--templates-dir {self.state.templates_dir}"
                                )
                            else:
                                cli_cmd = f"autoflatten <subject_dir> --template-file {clean_name}"
                        else:
                            cli_cmd = f"autoflatten <subject_dir> --template-file {saved_path}"

                        self._emit_from_worker(
                            {
                                "type": "template_saved",
                                "name": clean_name,
                                "patch_name": combined["patch_name"],
                                "path": str(saved_path),
                                "filename": saved_path.name,
                                "save_to_library": save_to_library,
                                "hemis": target_hemis,
                                "summaries": summaries,
                                "cli_command": cli_cmd,
                                "available_templates": list_templates(
                                    self.state.templates_dir
                                ),
                            }
                        )
                    finally:
                        self.state.is_busy = False

            self._submit_job(task)
            return

        self._safe_write(
            json.dumps({"type": "error", "message": f"Unknown message type: {mtype!r}"})
        )


def make_app(
    engine: RealtimeFlattenEngine | None = None,
    export_dir: str = "",
    static_dir: Path | None = None,
    engines: dict[str, RealtimeFlattenEngine] | None = None,
    bind_host: str = "127.0.0.1",
    auth_token: str | None = None,
    default_export_suffix: str = "",
    browser_launch_token: str | None = None,
    gui_mode: str = "edit",
    templates_dir: str | None = None,
    parcellations_dir: str | None = None,
    initial_template_name: str = "",
    template_output_path: str | None = None,
    has_explicit_template: bool = False,
) -> tuple[tornado.web.Application, ServerState]:
    """Create the Tornado web and WebSocket application for the interactive GUI.

    Parameters
    ----------
    engine : RealtimeFlattenEngine, optional
        Single-hemisphere engine instance (mutually exclusive with ``engines``).
    export_dir : str, default=""
        Output directory where exported ``.patch.3d``, ``.flat.patch.3d``, and
        ``_cuts.json`` files are written.
    static_dir : Path, optional
        Directory containing ``index.html`` and static assets (defaults to the
        bundled ``autoflatten/gui/static`` directory).
    engines : dict[str, RealtimeFlattenEngine], optional
        Mapping of hemisphere keys (``'lh'`` / ``'rh'``) to engine instances.
    bind_host : str, default="127.0.0.1"
        Host address used to derive Host/Origin security allowlists.
    auth_token : str, optional
        Bearer/cookie authentication token required on HTTP and WebSocket
        requests when set.
    default_export_suffix : str, default=""
        Default optional filename suffix prefilled in the GUI export controls.

    Returns
    -------
    app : tornado.web.Application
        Configured Tornado web application.
    state : ServerState
        Shared mutable server state and worker executors.
    """
    sdir = static_dir if static_dir is not None else (HERE / "static")
    state = ServerState(
        export_dir=export_dir,
        engine=engine,
        engines=engines,
        bind_host=bind_host,
        auth_token=auth_token,
        default_export_suffix=default_export_suffix,
        browser_launch_token=browser_launch_token,
        gui_mode=gui_mode,
        templates_dir=templates_dir,
        parcellations_dir=parcellations_dir,
        initial_template_name=initial_template_name,
        template_output_path=template_output_path,
        has_explicit_template=has_explicit_template,
    )
    app = tornado.web.Application(
        [
            (r"/", IndexHandler, {"static_dir": sdir, "state": state}),
            (r"/api/health", HealthHandler, {"state": state}),
            (r"/api/fine-mesh", FineMeshHandler, {"state": state}),
            (r"/api/bary-map", BaryMapHandler, {"state": state}),
            (r"/api/fullres-flatmap", FullresFlatmapHandler, {"state": state}),
            (r"/api/patches", PatchesListHandler, {"state": state}),
            (r"/api/load-patch", LoadPatchUploadHandler, {"state": state}),
            (r"/api/templates", TemplatesListHandler, {"state": state}),
            (
                r"/api/load-parcellation",
                LoadParcellationUploadHandler,
                {"state": state},
            ),
            (r"/api/load-template", LoadTemplateUploadHandler, {"state": state}),
            (r"/ws", FlattenWebSocketHandler, {"state": state}),
            (
                r"/static/(.*)",
                SafeStaticFileHandler,
                {"path": str(sdir), "state": state},
            ),
        ],
        websocket_max_message_size=2 * 1024 * 1024,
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
        "--patch",
        dest="patches",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Existing FreeSurfer .patch.3d (or _cuts.json) file to preload instead of "
            "template cuts. May be repeated (e.g. --patch lh.x.patch.3d --patch rh.x.patch.3d) "
            "or prefixed with lh:/rh:."
        ),
    )
    parser.add_argument(
        "--parcellation",
        default=None,
        help="FreeSurfer parcellation name (e.g. aparc, aparc.a2009s) or .annot path to preload",
    )
    parser.add_argument("--hemi", default="both", choices=["both", "lh", "rh"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP/WebSocket server port (default: 8765; auto-increments if busy)",
    )
    parser.add_argument("--target-faces", type=int, default=16000)
    parser.add_argument(
        "-o",
        "--output-dir",
        "--export-dir",
        dest="export_dir",
        default=None,
        help="Default output directory for exported patches and cuts JSON (default: <subject_dir>/surf)",
    )
    parser.add_argument(
        "--export-suffix",
        default="",
        help="Optional default filename suffix for exported patches and flatmaps (e.g. v2)",
    )
    parser.add_argument(
        "--backend",
        type=normalize_backend_name,
        choices=registered_backends(),
        default="riga",
        help="Flattening backend for interactive preview and full-res export (default: riga)",
    )
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    resolved = args.subject_dir_opt or args.subject_dir
    if not resolved:
        parser.error("subject_dir is required (positional or via --subject-dir)")
    args.subject_dir = resolved
    return args


def _resolve_parcellation_for_hemi(
    parcellation: str | None,
    hemi: str,
    *,
    require_hemi_prefix: bool = False,
) -> str | None:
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
    if require_hemi_prefix:
        raise ValueError(
            f"Cannot infer hemisphere from parcellation filename {cand.name!r} "
            "when loading both hemispheres. Prefix the filename with 'lh.' or 'rh.' "
            "or specify '--hemi lh' / '--hemi rh'."
        )
    return str(cand)


def _resolve_patches_for_hemis(
    patches: list[str] | str | None, target_hemis: list[str]
) -> dict[str, str]:
    """Map CLI ``--patch`` path(s) to target hemispheres."""
    if not patches:
        return {}
    patch_list = [patches] if isinstance(patches, str) else list(patches)
    resolved: dict[str, str] = {}
    for raw_spec in patch_list:
        spec = str(raw_spec).strip()
        if not spec:
            continue
        explicit_hemi: str | None = None
        if len(spec) > 3 and spec[:3].lower() in ("lh:", "rh:"):
            explicit_hemi = spec[:2].lower()
            path_part = spec[3:].strip()
        else:
            path_part = spec
        cand = Path(path_part).expanduser().resolve()
        if not cand.is_file():
            raise FileNotFoundError(f"Patch file not found: {path_part}")
        fname_l = cand.name.lower()
        if explicit_hemi is not None:
            hemi = explicit_hemi
        elif fname_l.startswith("lh."):
            hemi = "lh"
        elif fname_l.startswith("rh."):
            hemi = "rh"
        elif len(target_hemis) == 1:
            hemi = target_hemis[0]
        else:
            raise ValueError(
                f"Cannot infer hemisphere from patch filename {cand.name!r}. "
                "Prefix the filename with 'lh.' or 'rh.', pass 'lh:PATH'/'rh:PATH', "
                "or specify '--hemi lh' / '--hemi rh'."
            )
        if hemi not in target_hemis:
            raise ValueError(
                f"Patch {cand.name!r} targets hemisphere {hemi!r}, "
                f"which is not loaded (target hemis: {', '.join(target_hemis)})."
            )
        resolved[hemi] = str(cand)
    return resolved


def _resolve_target_hemis(subject_dir: str, hemi: str) -> list[str]:
    h = hemi.strip().lower()
    if h in ("lh", "rh"):
        return [h]
    surf_dir = Path(subject_dir) / "surf"
    present = [
        cand for cand in ("lh", "rh") if (surf_dir / f"{cand}.inflated").is_file()
    ]
    return present if present else ["lh", "rh"]


def _format_browser_url(host: str, port: int, auth_token: str | None = None) -> str:
    clean_host = host.strip().strip("[]")
    if clean_host in ("0.0.0.0", "::", ""):
        display_host = "127.0.0.1"
    elif ":" in clean_host:
        display_host = f"[{clean_host}]"
    else:
        display_host = clean_host
    base = f"http://{display_host}:{port}/"
    if auth_token:
        return f"{base}?token={urllib.parse.quote(auth_token, safe='')}"
    return base


def _bind_server_sockets(
    port: int, host: str, *, auto_port: bool = False, max_tries: int = 50
) -> tuple[list[Any], int]:
    """Bind Tornado listening sockets, auto-incrementing when ``auto_port`` is True."""
    start_port = int(port)
    attempts = max_tries if (auto_port and start_port > 0) else 1
    last_err: OSError | None = None
    for offset in range(attempts):
        cand = start_port + offset
        if cand > 65535:
            break
        try:
            sockets = tornado.netutil.bind_sockets(cand, address=host)
            actual_port = int(sockets[0].getsockname()[1]) if sockets else cand
            return sockets, actual_port
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE and offset < attempts - 1:
                last_err = exc
                continue
            raise
    if last_err is not None:
        raise last_err
    raise OSError(f"Could not bind any port starting from {start_port}.")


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
    patches: list[str] | str | None = None,
    export_suffix: str = "",
    auto_port: bool = False,
    backend: str = "riga",
    gui_mode: str = "edit",
    templates_dir: str | None = None,
    parcellations_dir: str | None = None,
    initial_template_name: str = "",
    template_output_path: str | None = None,
) -> None:
    if not (0 <= int(port) <= 65535):
        raise ValueError(f"port must be between 0 and 65535, got {port}.")
    if not (100 <= int(target_faces) <= 500_000):
        raise ValueError(
            f"target_faces must be between 100 and 500000, got {target_faces}."
        )
    clean_suffix = sanitize_export_suffix(export_suffix)

    target_hemis = _resolve_target_hemis(subject_dir, hemi)
    patch_map = _resolve_patches_for_hemis(patches, target_hemis)
    print(
        f"Initializing RealtimeFlattenEngine ({subject_dir}, "
        f"hemis={', '.join(target_hemis)}, mode={gui_mode})..."
    )
    engines: dict[str, RealtimeFlattenEngine] = {}
    multi_hemi = len(target_hemis) > 1
    for h in target_hemis:
        parc_h = _resolve_parcellation_for_hemi(
            parcellation, h, require_hemi_prefix=multi_hemi
        )
        engines[h] = RealtimeFlattenEngine(
            subject_dir=subject_dir,
            hemi=h,
            subjects_dir=subjects_dir,
            target_coarse_faces=target_faces,
            template_path=template_path,
            parcellation=parc_h,
            patch_path=patch_map.get(h),
            backend=backend,
            templates_dir=templates_dir,
            parcellations_dir=parcellations_dir,
        )

    first_eng = next(iter(engines.values()))
    surf_dir = first_eng.subject_dir / "surf"
    default_out_dir = (
        str(surf_dir)
        if surf_dir.is_dir()
        else tempfile.mkdtemp(prefix="autoflatten_realtime_")
    )
    out_dir = export_dir or default_out_dir

    # Always require a per-session random token (including on loopback) to protect
    # shared workstations / login nodes from unauthorized local clients.
    auth_token: str = secrets.token_urlsafe(24)
    browser_launch_token: str = secrets.token_urlsafe(24)
    if not _is_loopback_host(host):
        print(
            f"WARNING: Binding to non-loopback host {host!r}. "
            "Token authentication is enabled; use the tokenized URL below."
        )

    app, state = make_app(
        engines=engines,
        export_dir=out_dir,
        bind_host=host,
        auth_token=auth_token,
        default_export_suffix=clean_suffix,
        browser_launch_token=browser_launch_token,
        gui_mode=gui_mode,
        templates_dir=templates_dir,
        parcellations_dir=parcellations_dir,
        initial_template_name=initial_template_name,
        template_output_path=template_output_path,
        has_explicit_template=bool(template_path),
    )
    sockets, bound_port = _bind_server_sockets(port, host, auto_port=auto_port)
    http_server = tornado.httpserver.HTTPServer(
        app, max_body_size=_MAX_PATCH_UPLOAD_BYTES + 1024 * 1024
    )
    http_server.add_sockets(sockets)
    if auto_port and bound_port != port:
        print(f"Port {port} is in use; bound to port {bound_port} instead.")
    url = _format_browser_url(host, bound_port, auth_token=auth_token)
    launch_url = _format_browser_url(host, bound_port, auth_token=browser_launch_token)
    total_ms = sum(e.startup_ms for e in engines.values())
    stats_str = ", ".join(
        f"{h}: {e.v_max:,} coarse / {len(e.pts_inf):,} fine verts ({e.startup_ms:.0f} ms)"
        for h, e in engines.items()
    )
    print(f"Ready in {total_ms:.0f} ms [{stats_str}]. Serving {url}")
    if open_browser:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, webbrowser.open, launch_url)
    try:
        await asyncio.Event().wait()
    finally:
        http_server.stop()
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
    patches: list[str] | str | None = None,
    export_suffix: str = "",
    auto_port: bool = False,
    backend: str = "riga",
    gui_mode: str = "edit",
    templates_dir: str | None = None,
    parcellations_dir: str | None = None,
    initial_template_name: str = "",
    template_output_path: str | None = None,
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
                patches=patches,
                export_suffix=export_suffix,
                auto_port=auto_port,
                backend=backend,
                gui_mode=gui_mode,
                templates_dir=templates_dir,
                parcellations_dir=parcellations_dir,
                initial_template_name=initial_template_name,
                template_output_path=template_output_path,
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
        port=args.port if args.port is not None else 8765,
        target_faces=args.target_faces,
        export_dir=args.export_dir,
        open_browser=not args.no_browser,
        template_path=args.template_file,
        parcellation=args.parcellation,
        patches=args.patches,
        export_suffix=args.export_suffix,
        auto_port=args.port is None,
        backend=args.backend,
    )


if __name__ == "__main__":
    raise SystemExit(main())
