"""Real-time interactive cortical surface cut-and-flatten engine.

Provides a thread-safe backend engine powered by RIGA (Rapid Injective
Geodesic-ARAP) with zero JAX/XLA dependency:
- One-time subject loading, medial-wall resolution, cortical decimation, and
  cached Numba kernel warmup (zero XLA compilation latency).
- Interactive template-cut loading and sub-100ms CSR geodesic cut routing.
- Streaming flip-free RIGA optimization with warm-starting, instant
  cancellation, live UV frames, metric error, and per-vertex distortion maps.
- Native-resolution FreeSurfer ``.patch.3d``, cut JSON, and direct full-res
  ``.flat.patch.3d`` export.
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import stat
import struct
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import igl
import nibabel as nib
import numpy as np
from numba import njit
from scipy.sparse import csgraph, csr_matrix
from scipy.spatial import cKDTree

from autoflatten.backend import FlattenCancelledError, get_backend, get_backend_class
from autoflatten.io import (
    create_patch_file,
    extract_patch_faces,
    load_json,
    parse_patch_bytes,
    read_freesurfer_annot,
    read_freesurfer_label,
    read_freesurfer_lut,
    read_patch,
    read_surface,
    save_json,
)
from autoflatten.mesh import (
    TopologyError,
    count_boundary_loops,
    count_flipped_triangles_np,
    remove_isolated_vertices,
    remove_small_components,
)
from autoflatten.metrics import (
    compute_flatmap_metrics,
    compute_kring_distortion,
    write_metrics_sidecars,
)
from autoflatten.project import (
    _build_surface_csr,
    _shortest_path_csr,
    ensure_continuous_cuts,
    fill_holes_in_patch,
    fsaverage_cut_template,
    get_parcellations_dir,
    map_cuts_to_subject,
    map_label_surface,
    resolve_template_path,
    sanitize_patch_name,
    sanitize_template_name,
)

TEMPLATE_CUT_SPECS: list[tuple[str, str, str]] = [
    ("calcarine", "Calcarine", "#ef4444"),
    ("medial1", "Medial 1", "#f97316"),
    ("medial2", "Medial 2", "#eab308"),
    ("medial3", "Medial 3", "#22c55e"),
    ("temporal", "Temporal", "#06b6d4"),
]

CUSTOM_CUT_COLORS: list[str] = [
    "#a855f7",
    "#ec4899",
    "#3b82f6",
    "#14b8a6",
    "#f43f5e",
    "#8b5cf6",
]

PARCELLATION_DISPLAY_NAMES: dict[str, str] = {
    "aparc": "aparc (Desikan-Killiany)",
    "aparc.a2009s": "aparc.a2009s (Destrieux)",
    "aparc.DKTatlas": "aparc.DKTatlas (DKT)",
    "aparc.DKTatlas40": "aparc.DKTatlas40 (DKT40)",
    "aparc.pial": "aparc.pial",
    "BA_exvivo": "BA_exvivo (Brodmann)",
    "BA_exvivo.thresh": "BA_exvivo.thresh (Brodmann Thresh)",
    "PALS_B12_Brodmann": "PALS_B12_Brodmann",
    "PALS_B12_Lobes": "PALS_B12_Lobes",
    "PALS_B12_OrbitoFrontal": "PALS_B12_OrbitoFrontal",
    "PALS_B12_Visuotopic": "PALS_B12_Visuotopic",
    "Yeo2011_7Networks_N1000": "Yeo2011 (7 Networks)",
    "Yeo2011_17Networks_N1000": "Yeo2011 (17 Networks)",
}

_PARCELLATION_PRIORITY: dict[str, int] = {
    "aparc": 0,
    "aparc.DKTatlas": 1,
    "aparc.DKTatlas40": 2,
    "aparc.a2009s": 3,
}

_WARMED_BACKENDS: set[str] = set()

RESOLUTION_PRESETS: list[dict[str, Any]] = [
    {
        "id": "8k",
        "label": "8k Verts (Fast)",
        "approx_verts": 8000,
        "target_faces": 16000,
    },
    {
        "id": "16k",
        "label": "16k Verts (Precise)",
        "approx_verts": 16000,
        "target_faces": 32000,
    },
]

PATCH_PRESETS: list[dict[str, Any]] = [
    {
        "id": "full",
        "name": "Full Hemisphere",
        "radius_mm": 0.0,
    },
    {
        "id": "atl",
        "name": "Anterior Temporal Lobe",
        "radius_mm": 55.0,
        "lh_sphere": [-30.09, 43.95, -84.64],
        "rh_sphere": [22.83, 44.35, -86.67],
        "lh_pial": [-32.5, 18.9, -39.3],
        "rh_pial": [36.4, 19.9, -39.0],
    },
    {
        "id": "vtc",
        "name": "Ventral Temporal (VTC)",
        "radius_mm": 50.0,
        "lh_sphere": [-18.95, -34.05, -92.10],
        "rh_sphere": [-15.93, -22.20, -96.20],
        "lh_pial": [-41.2, -47.5, -20.7],
        "rh_pial": [36.4, -48.7, -22.4],
    },
    {
        "id": "occipital",
        "name": "Occipital / Early Visual",
        "radius_mm": 60.0,
        "lh_sphere": [6.51, -90.25, -42.56],
        "rh_sphere": [-34.86, -80.68, -47.70],
        "lh_pial": [-11.7, -104.8, 1.3],
        "rh_pial": [14.7, -103.7, 4.1],
    },
    {
        "id": "sensorimotor",
        "name": "Sensorimotor Cortex",
        "radius_mm": 55.0,
        "lh_sphere": [-7.00, -3.05, 99.71],
        "rh_sphere": [27.48, -14.94, 94.98],
        "lh_pial": [-39.2, -23.1, 56.1],
        "rh_pial": [38.8, -22.1, 56.2],
    },
    {
        "id": "frontal",
        "name": "Anterior Prefrontal",
        "radius_mm": 65.0,
        "lh_sphere": [42.76, 90.40, 0.00],
        "rh_sphere": [-21.95, 95.82, 18.38],
        "lh_pial": [-8.1, 69.0, -3.8],
        "rh_pial": [11.8, 69.3, 0.8],
    },
]


_MAX_RESOLUTION_CACHE: int = 2
_MAX_UNDO_HISTORY: int = 30
_MAX_PATCH_UPLOAD_BYTES: int = 32 * 1024 * 1024
_MAX_CUTS_JSON_BYTES: int = 32 * 1024 * 1024
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
_EXPORT_SUFFIX_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9_-]|\.(?!\.)){0,63}$")
_WINDOWS_RESERVED_STEMS: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_VALID_PATCH_PRESET_IDS: frozenset[str] = frozenset(p["id"] for p in PATCH_PRESETS)
_RESERVED_CUT_IDS: frozenset[str] = frozenset(
    {"mwall", "subpatch_excluded", "_hole_fill", "_disconnected_trim"}
)
_CUSTOM_CUT_ID_RE = re.compile(r"^custom_(\d+)$")
_UMASK_LOCK = threading.Lock()


def _apply_export_permissions(tmp_path: str | Path, target_path: str | Path) -> None:
    """Apply umask-respecting or existing-target permissions to an atomic temp file."""
    target = Path(target_path)
    mode: int | None = None
    try:
        if target.exists() and not target.is_symlink():
            mode = stat.S_IMODE(target.stat().st_mode)
    except OSError:
        mode = None
    if mode is None:
        with _UMASK_LOCK:
            cur_umask = os.umask(0o022)
            os.umask(cur_umask)
        mode = 0o666 & ~cur_umask
    try:
        os.chmod(tmp_path, mode)
    except OSError:
        pass


def sanitize_export_suffix(raw_suffix: str | None) -> str:
    """Validate and normalize an optional export filename suffix.

    Returns ``""`` when empty/None, or a validated safe token matching
    ``^[A-Za-z0-9](?:[A-Za-z0-9_-]|\\.(?!\\.)){0,63}$`` with no path separators,
    traversal sequences, whitespace, or reserved device names.
    """
    if raw_suffix is None:
        return ""
    if not isinstance(raw_suffix, str):
        raise ValueError("Export suffix must be a string.")
    s = raw_suffix.strip()
    if not s:
        return ""
    if any(ch in s for ch in ("/", "\\", "\x00", ":")) or ".." in s:
        raise ValueError(
            "Invalid export suffix: path separators, colons, and '..' are not allowed."
        )
    if any(ch.isspace() for ch in s):
        raise ValueError("Invalid export suffix: whitespace is not allowed.")
    # Allow users to type e.g. "_v2", "-v2", or ".v2" and normalize to "v2"
    cleaned = s.lstrip("._-")
    if not cleaned or cleaned.endswith("."):
        raise ValueError(
            "Invalid export suffix: must start with a letter or digit and not end with '.'."
        )
    if not _EXPORT_SUFFIX_RE.match(cleaned):
        raise ValueError(
            "Invalid export suffix: use only letters, digits, '_', '-', and single '.' "
            "(max 64 characters)."
        )
    if cleaned.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        raise ValueError(f"Invalid export suffix: {cleaned!r} is a reserved name.")
    return cleaned


def _safe_export_target(base_dir: Path, filename: str) -> Path:
    """Ensure ``base_dir / filename`` stays strictly inside ``base_dir`` and is not a symlink."""
    base_resolved = base_dir.resolve()
    if not filename or "/" in filename or "\\" in filename or "\x00" in filename:
        raise ValueError(f"Unsafe export filename: {filename!r}")
    raw_target = base_resolved / filename
    if raw_target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {filename}")
    resolved = raw_target.resolve()
    if resolved.parent != base_resolved:
        raise ValueError(f"Export path escapes output directory: {filename}")
    return resolved


def suggest_next_suffix(
    out_dir: str,
    engines: list[RealtimeFlattenEngine],
    suffix: str | None = None,
    *,
    include_flatmap: bool = False,
    save_cuts_json: bool = False,
) -> str:
    """Return the first non-conflicting export suffix (e.g. ``''`` -> ``'v2'``, ``'v2'`` -> ``'v3'``)."""
    clean = sanitize_export_suffix(suffix)
    out_path = Path(out_dir).resolve()
    if not clean:
        base, start_n = "v", 2
    else:
        m = re.match(r"^(.*?)(\d+)$", clean)
        if m and m.group(1):
            base, start_n = m.group(1), int(m.group(2)) + 1
        elif m:
            base, start_n = f"{clean}_v", 2
        else:
            base, start_n = f"{clean}_v", 2

    for n in range(start_n, start_n + 500):
        cand = f"{base}{n}"
        if len(cand) > 64:
            cand = f"v{n}"
        try:
            cand = sanitize_export_suffix(cand)
        except ValueError:
            cand = f"v{n}"
        has_conflict = False
        for eng in engines:
            for fname in eng.list_export_filenames(
                cand, include_flatmap=include_flatmap, save_cuts_json=save_cuts_json
            ):
                if (out_path / fname).exists():
                    has_conflict = True
                    break
            if has_conflict:
                break
        if not has_conflict:
            return cand
    return f"v{start_n + 500}"


@njit(cache=True)
def _dijkstra_plane_csr_nb(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    pts_inf: np.ndarray,
    blocked_mask: np.ndarray,
    src: int,
    dst: int,
    pa: np.ndarray,
    m_hat: np.ndarray,
    plane_weight: float,
) -> np.ndarray:
    """Plane-guided early-stopping Dijkstra on a CSR graph in inflated 3D space."""
    n = len(indptr) - 1
    dist = np.empty(n, dtype=np.float64)
    pred = np.empty(n, dtype=np.int64)
    closed = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        dist[i] = 1e300
        pred[i] = -1

    n_blk = len(blocked_mask)
    cap = 256
    heap_d = np.empty(cap, dtype=np.float64)
    heap_v = np.empty(cap, dtype=np.int64)
    heap_d[0] = 0.0
    heap_v[0] = src
    h_size = 1
    dist[src] = 0.0
    found = False

    while h_size > 0:
        d = heap_d[0]
        u = heap_v[0]
        h_size -= 1
        if h_size > 0:
            last_d = heap_d[h_size]
            last_v = heap_v[h_size]
            idx = 0
            while True:
                left = 2 * idx + 1
                if left >= h_size:
                    break
                right = left + 1
                smallest = left
                if right < h_size and heap_d[right] < heap_d[left]:
                    smallest = right
                if heap_d[smallest] < last_d:
                    heap_d[idx] = heap_d[smallest]
                    heap_v[idx] = heap_v[smallest]
                    idx = smallest
                else:
                    break
            heap_d[idx] = last_d
            heap_v[idx] = last_v

        if closed[u]:
            continue
        closed[u] = 1
        if u == dst:
            found = True
            break

        ux = pts_inf[u, 0]
        uy = pts_inf[u, 1]
        uz = pts_inf[u, 2]
        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if closed[v]:
                continue
            if n_blk > 0 and v != src and v != dst and blocked_mask[v]:
                continue
            mid_x = 0.5 * (ux + pts_inf[v, 0]) - pa[0]
            mid_y = 0.5 * (uy + pts_inf[v, 1]) - pa[1]
            mid_z = 0.5 * (uz + pts_inf[v, 2]) - pa[2]
            d_plane = abs(mid_x * m_hat[0] + mid_y * m_hat[1] + mid_z * m_hat[2])
            if d_plane > 20.0:
                d_plane = 20.0
            nd = d + data[k] * (1.0 + plane_weight * d_plane)
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                if h_size >= cap:
                    cap *= 2
                    new_d = np.empty(cap, dtype=np.float64)
                    new_v = np.empty(cap, dtype=np.int64)
                    new_d[:h_size] = heap_d[:h_size]
                    new_v[:h_size] = heap_v[:h_size]
                    heap_d = new_d
                    heap_v = new_v
                cur = h_size
                h_size += 1
                while cur > 0:
                    parent = (cur - 1) // 2
                    if heap_d[parent] > nd:
                        heap_d[cur] = heap_d[parent]
                        heap_v[cur] = heap_v[parent]
                        cur = parent
                    else:
                        break
                heap_d[cur] = nd
                heap_v[cur] = v

    if not found:
        return np.empty(0, dtype=np.int64)

    n_p = 1
    cur = dst
    while cur != src and cur >= 0:
        n_p += 1
        cur = pred[cur]
    if cur != src:
        return np.empty(0, dtype=np.int64)
    out = np.empty(n_p, dtype=np.int64)
    cur = dst
    for i in range(n_p - 1, -1, -1):
        out[i] = cur
        cur = pred[cur]
    return out


def _largest_face_component_verts(faces: np.ndarray, n_total_verts: int) -> np.ndarray:
    """Return boolean mask over ``n_total_verts`` for the single largest face component."""
    mask = np.zeros(n_total_verts, dtype=bool)
    if len(faces) == 0:
        return mask
    u_verts, inv = np.unique(faces, return_inverse=True)
    f_loc = inv.reshape(-1, 3)
    row = np.concatenate([f_loc[:, 0], f_loc[:, 1], f_loc[:, 2]])
    col = np.concatenate([f_loc[:, 1], f_loc[:, 2], f_loc[:, 0]])
    data = np.ones(len(row), dtype=np.int8)
    adj = csr_matrix((data, (row, col)), shape=(len(u_verts), len(u_verts)))
    adj = adj + adj.T
    n_comp, labels = csgraph.connected_components(adj, directed=False)
    if n_comp == 1:
        mask[u_verts] = True
        return mask
    largest_cid = int(np.argmax(np.bincount(labels)))
    mask[u_verts[labels == largest_cid]] = True
    return mask


def _make_chordless_simple_path(path: list[int], csr: Any) -> list[int]:
    """Erase any cycles and collapse chordal triangle detours on a single path segment."""
    if len(path) <= 1:
        return list(path)

    # 1. Loop-erased stack walk
    stack: list[int] = []
    pos: dict[int, int] = {}
    for v in path:
        vi = int(v)
        if vi in pos:
            keep_idx = pos[vi]
            for rem in stack[keep_idx + 1 :]:
                pos.pop(rem, None)
            del stack[keep_idx + 1 :]
        else:
            pos[vi] = len(stack)
            stack.append(vi)

    if len(stack) <= 2:
        return stack

    # 2. Chordless shortcut collapse: jump to farthest direct mesh neighbor along path
    out: list[int] = [stack[0]]
    i = 0
    n = len(stack)
    indptr = csr.indptr
    indices = csr.indices
    while i < n - 1:
        u = stack[i]
        nbs = set(indices[indptr[u] : indptr[u + 1]].tolist())
        nxt = i + 1
        for j in range(n - 1, i + 1, -1):
            if stack[j] in nbs:
                nxt = j
                break
        out.append(stack[nxt])
        i = nxt
    return out


def _compute_flip_stats(
    uv_sub: np.ndarray, f_sub: np.ndarray
) -> tuple[int, np.ndarray]:
    """Count minority-orientation triangles and return per-face 0/1 mask."""
    if len(f_sub) == 0:
        return 0, np.zeros(0, dtype=np.int32)
    v0 = uv_sub[f_sub[:, 0]]
    v1 = uv_sub[f_sub[:, 1]]
    v2 = uv_sub[f_sub[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    n_pos = int(np.sum(areas > 0))
    n_neg = int(np.sum(areas < 0))
    if n_pos >= n_neg:
        flipped = areas <= 0
    else:
        flipped = areas >= 0
    return int(np.sum(flipped)), flipped.astype(np.int32)


class RealtimeFlattenEngine:
    """Stateful real-time cortical flattening engine powered by RIGA.

    Parameters
    ----------
    subject_dir : str
        Path to the FreeSurfer subject directory containing ``surf/``.
    hemi : {'lh', 'rh'}, default='lh'
        Hemisphere to load.
    subjects_dir : str, optional
        FreeSurfer ``SUBJECTS_DIR`` containing ``fsaverage`` (defaults to
        ``Path(subject_dir).parent``).
    target_coarse_faces : int, default=16000
        Target face count for the interactive coarse solver mesh (e.g. ``16000``
        for 8k vertices or ``32000`` for 16k vertices).
    template_path : str, optional
        Path to a custom JSON cut template file (defaults to built-in
        ``fsaverage`` template).
    parcellation : str, optional
        FreeSurfer parcellation name (e.g. ``'aparc'``) or ``.annot`` file path
        to preload at startup.
    patch_path : str, optional
        Existing ``.patch.3d`` or ``_cuts.json`` file to preload instead of
        default template cuts.
    """

    def __init__(
        self,
        subject_dir: str,
        hemi: str = "lh",
        subjects_dir: str | None = None,
        target_coarse_faces: int = 16000,
        template_path: str | None = None,
        parcellation: str | None = None,
        patch_path: str | None = None,
        backend: str = "riga",
        templates_dir: str | None = None,
        parcellations_dir: str | None = None,
    ):
        if hemi not in ("lh", "rh"):
            raise ValueError(f"hemi must be 'lh' or 'rh', got {hemi!r}")

        backend_cls = get_backend_class(backend)
        if not backend_cls.supports_in_memory:
            raise ValueError(
                f"Backend {backend_cls.name!r} does not support interactive "
                "in-memory flattening."
            )
        self._backend = get_backend(backend)

        t0 = time.perf_counter()
        self._read_lock = threading.Lock()
        self.subject_dir = Path(subject_dir).resolve()
        if not self.subject_dir.exists():
            raise FileNotFoundError(f"Subject directory not found: {self.subject_dir}")
        self.subject = self.subject_dir.name
        self.hemi = hemi
        self.subjects_dir = (
            Path(subjects_dir).resolve() if subjects_dir else self.subject_dir.parent
        )
        self.target_coarse_faces = int(target_coarse_faces)
        self._templates_dir: str | None = templates_dir
        self._parcellations_dir: Path = get_parcellations_dir(parcellations_dir)
        self.template_path = (
            str(resolve_template_path(template_path, templates_dir=templates_dir))
            if template_path
            else str(fsaverage_cut_template)
        )

        surf_dir = self.subject_dir / "surf"
        inf_path = surf_dir / f"{hemi}.inflated"
        fid_path = surf_dir / f"{hemi}.fiducial"
        curv_path = surf_dir / f"{hemi}.curv"

        pts_inf, polys = read_surface(str(inf_path))
        self.pts_inf = np.asarray(pts_inf, dtype=np.float64)
        self.polys = np.asarray(polys, dtype=np.int32)

        if fid_path.exists():
            pts_fid, _ = read_surface(str(fid_path))
            self.pts_fid = np.asarray(pts_fid, dtype=np.float64)
            self.folded_surface_name = "fiducial"
        else:
            wm_path = surf_dir / f"{hemi}.smoothwm"
            pial_path = surf_dir / f"{hemi}.pial"
            pts_wm, _ = read_surface(str(wm_path))
            pts_pial, _ = read_surface(str(pial_path))
            self.pts_fid = (
                np.asarray(pts_wm, dtype=np.float64)
                + np.asarray(pts_pial, dtype=np.float64)
            ) * 0.5
            self.folded_surface_name = "mid-cortical"

        curv_loaded = False
        if curv_path.exists():
            raw_curv = np.asarray(
                nib.freesurfer.read_morph_data(str(curv_path)), dtype=np.float64
            )
            if len(raw_curv) == len(self.pts_inf):
                self.curv = raw_curv
                curv_loaded = True
            else:
                print(
                    f"Warning: {curv_path.name} has {len(raw_curv):,} vertices "
                    f"(expected {len(self.pts_inf):,}); estimating curvature from surface."
                )
        if not curv_loaded:
            wm_curv_src = surf_dir / f"{hemi}.smoothwm"
            if wm_curv_src.exists():
                pts_curv_src, _ = read_surface(str(wm_curv_src))
                pts_curv_arr = np.asarray(pts_curv_src, dtype=np.float64)
                if len(pts_curv_arr) != len(self.pts_inf):
                    pts_curv_arr = self.pts_fid
            else:
                pts_curv_arr = self.pts_fid
            self.curv = self._estimate_curvature_from_surface(pts_curv_arr, self.polys)

        # Resolve sphere.reg paths & medial wall vertices
        self._src_sphere: np.ndarray | None = None
        self._trg_sphere: np.ndarray | None = None
        self.mwall = self._resolve_medial_wall()
        self._default_mwall = self.mwall.copy()
        self._mwall_edited: bool = False
        self.mwall_loop_fine: np.ndarray = np.array([], dtype=np.int64)
        self.mwall_loop_coarse: np.ndarray = np.array([], dtype=np.int64)
        self.mwall_waypoints_fine: list[int] = []
        self.mwall_waypoints_coarse: list[int] = []

        # Persistent native CSR graphs: full mesh (cuts) and cortex-only (sub-patches)
        self.fine_csr = _build_surface_csr(self.pts_fid, self.polys)
        n_full = len(self.pts_fid)
        mwall_mask = np.zeros(n_full, dtype=bool)
        if len(self.mwall) > 0:
            mwall_mask[self.mwall] = True
        self._mwall_mask = mwall_mask
        self._full_inf_tree = cKDTree(self.pts_inf)
        self._full_fid_tree = cKDTree(self.pts_fid)
        keep_cort_f = ~np.any(mwall_mask[self.polys], axis=1)
        self.cortex_polys = np.ascontiguousarray(
            self.polys[keep_cort_f], dtype=np.int32
        )
        self.cortex_fine_csr: csr_matrix | None = None

        # Warm up Numba CSR Dijkstra kernel so interactive cut routing stays <20 ms
        if self.fine_csr.nnz > 0:
            src_w = 0
            for i in range(len(self.pts_fid)):
                if self.fine_csr.indptr[i + 1] > self.fine_csr.indptr[i]:
                    src_w = i
                    dst_w = int(self.fine_csr.indices[self.fine_csr.indptr[i]])
                    _shortest_path_csr(self.fine_csr, src_w, dst_w)
                    break

        # Non-medial-wall fine vertices immediately adjacent to mwall (for snapping)
        if len(self.mwall) > 0:
            face_touches_mwall = np.any(mwall_mask[self.polys], axis=1)
            cand_border = self.polys[face_touches_mwall].ravel()
            self.mwall_border_fine = np.unique(
                cand_border[~mwall_mask[cand_border]]
            ).astype(np.int64)
        else:
            self.mwall_border_fine = np.array([], dtype=np.int64)

        self._mwall_border_tree = (
            cKDTree(self.pts_inf[self.mwall_border_fine])
            if len(self.mwall_border_fine) > 0
            else None
        )

        self.exclude_mwall: bool = True
        self.fine_inf_csr = _build_surface_csr(self.pts_inf, self.polys)
        self.normals_fine_inf = self._compute_outward_normals(self.pts_inf, self.polys)

        # Per-resolution coarse mesh cache + one-time backend warmup
        self._resolution_cache: dict[int, dict[str, Any]] = {}
        if self._backend.name not in _WARMED_BACKENDS:
            self._backend.warmup()
            _WARMED_BACKENDS.add(self._backend.name)

        self._activate_coarse_level(self.target_coarse_faces)
        self._refresh_mwall_loop_and_waypoints(n_waypoints=12)

        self.cuts: list[dict[str, Any]] = []
        self._custom_cut_counter = 0
        self.last_uv: np.ndarray | None = None
        self._last_sub_to_base: np.ndarray | None = None
        self._last_flatten_cache: dict[str, Any] | None = None
        self._last_fullres_cache: dict[str, Any] | None = None
        self._cut_removed_since_flatten = False
        self.loaded_patch_name: str | None = None
        self.initial_patch_loaded: bool = False
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._suppress_undo: bool = False

        # Active sub-patch selection state (None = full hemisphere)
        self.patch_mode: str = "full"
        self.patch_preset_id: str | None = "full"
        self.patch_name: str = "Full Hemisphere"
        self.custom_patch_tag: str | None = None
        self.patch_seed_coarse: int | None = None
        self.patch_seed_fine: int | None = None
        self.patch_radius_mm: float | None = None
        self.patch_boundary_waypoints: list[int] = []
        self.patch_boundary_waypoints_fine: list[int] = []
        self.patch_boundary_path_coarse: np.ndarray = np.array([], dtype=np.int64)
        self.patch_boundary_path_fine: np.ndarray = np.array([], dtype=np.int64)
        self.patch_fence_to_mwall: bool = True
        self.patch_invert: bool = False
        self.patch_parcel_ids: list[int] = []
        self.patch_parcellation_id: str | None = None
        self.apply_cuts_in_subpatch: bool = False
        self.patch_fine_mask: np.ndarray | None = None
        self.patch_coarse_mask: np.ndarray | None = None
        self.patch_border_coarse: np.ndarray = np.array([], dtype=np.int64)
        self.patch_border_fine: np.ndarray = np.array([], dtype=np.int64)

        # Cortical parcellation (.annot) state & caches
        self._fs_lut: dict[str, tuple[int, int, int]] | None = None
        self._fsavg_to_subj_nn: np.ndarray | None = None
        self._custom_parcellations: dict[str, Path] = {}
        self._uploaded_parcellations: dict[str, str] = {}
        self._parcellation_fine_cache: dict[str, dict[str, Any]] = {}
        self._parcellation_cache: dict[str, dict[str, Any]] = {}
        self.active_parcellation_id: str | None = None
        self.parcellation_enabled: bool = False
        if parcellation:
            self.load_parcellation(parcellation, allow_file_path=True)
        if patch_path:
            self._suppress_undo = True
            try:
                self.load_patch_file(patch_path)
                self.initial_patch_loaded = True
            finally:
                self._suppress_undo = False

        self.startup_ms = (time.perf_counter() - t0) * 1000.0

    @staticmethod
    def _compute_outward_normals(pts: np.ndarray, tris: np.ndarray) -> np.ndarray:
        pts_f = np.ascontiguousarray(pts, dtype=np.float64)
        tris_i = np.ascontiguousarray(tris, dtype=np.int32)
        n_arr = np.asarray(igl.per_vertex_normals(pts_f, tris_i), dtype=np.float64)
        va = pts_f[tris_i[:, 0]]
        vb = pts_f[tris_i[:, 1]]
        vc = pts_f[tris_i[:, 2]]
        if float(np.sum(va * np.cross(vb, vc))) < 0.0:
            n_arr = -n_arr
        n_len = np.linalg.norm(n_arr, axis=1, keepdims=True)
        return np.where(n_len > 1e-12, n_arr / np.maximum(n_len, 1e-12), 0.0)

    @classmethod
    def _estimate_curvature_from_surface(
        cls, pts: np.ndarray, tris: np.ndarray
    ) -> np.ndarray:
        """Estimate FreeSurfer-convention sulcal/gyral curvature when ``.curv`` is absent."""
        n_v = len(pts)
        if n_v == 0 or len(tris) == 0:
            return np.zeros(n_v, dtype=np.float64)
        normals = cls._compute_outward_normals(pts, tris)
        e0 = tris[:, 0]
        e1 = tris[:, 1]
        e2 = tris[:, 2]
        src = np.concatenate([e0, e1, e1, e2, e2, e0])
        dst = np.concatenate([e1, e0, e2, e1, e0, e2])
        deg = np.maximum(np.bincount(src, minlength=n_v), 1).astype(np.float64)
        avg_nb = np.column_stack(
            [
                np.bincount(src, weights=pts[dst, k], minlength=n_v) / deg
                for k in range(3)
            ]
        )
        h = np.sum((avg_nb - pts) * normals, axis=1)
        for _ in range(8):
            h = 0.5 * h + 0.5 * (np.bincount(src, weights=h[dst], minlength=n_v) / deg)
        h = h - np.median(h)
        scale = float(np.percentile(np.abs(h), 90))
        if scale > 1e-9:
            h = np.clip(h * (0.24 / scale), -0.6, 0.6)
        return np.ascontiguousarray(h, dtype=np.float64)

    def _activate_coarse_level(self, target_coarse_faces: int) -> None:
        """Build or restore a cached decimated coarse mesh for interactive flattening."""
        tf = int(target_coarse_faces)
        self.target_coarse_faces = tf
        cached = self._resolution_cache.get(tf)
        if cached is not None:
            for attr, val in cached.items():
                if not attr.startswith("_fine_to_coarse_"):
                    setattr(self, attr, val)
            if cached.get("_fine_to_coarse_exclude_mwall") != self.exclude_mwall:
                self.fine_to_coarse_idx = self._query_active_coarse_inf(
                    self.pts_inf
                ).astype(np.int32)
                cached["fine_to_coarse_idx"] = self.fine_to_coarse_idx
                cached["_fine_to_coarse_exclude_mwall"] = self.exclude_mwall
            return

        if tf > 0 and len(self.polys) > tf:
            u_c, g_c, _, idx_i = igl.decimate(
                np.asfortranarray(self.pts_fid, dtype=np.float64),
                np.asfortranarray(self.polys, dtype=np.int32),
                tf,
            )
            u_c, g_c, c1 = remove_small_components(
                u_c, g_c, max_small_component_size=50, warn_medium_threshold=500
            )
            idx_i = idx_i[c1]
            u_c, g_c, c2 = remove_isolated_vertices(u_c, g_c)
            idx_i = idx_i[c2]
        else:
            u_c = self.pts_fid.copy()
            g_c = self.polys.copy()
            idx_i = np.arange(len(self.pts_fid), dtype=np.int64)

        self.v_base_fid = np.ascontiguousarray(u_c, dtype=np.float64)
        self.f_base = np.ascontiguousarray(g_c, dtype=np.int32)
        self.coarse_to_full_idx = idx_i.astype(np.int64)
        self._mwall_coarse_mask = self._mwall_mask[self.coarse_to_full_idx].copy()

        v_inf_raw = self.pts_inf[self.coarse_to_full_idx]
        self.inf_center = v_inf_raw.mean(axis=0)
        self.v_base_inf = np.ascontiguousarray(
            v_inf_raw - self.inf_center, dtype=np.float64
        )
        self.curv_coarse = np.ascontiguousarray(
            self.curv[self.coarse_to_full_idx], dtype=np.float64
        )
        if np.any(self._mwall_coarse_mask):
            touches_mw = np.any(self._mwall_coarse_mask[self.f_base], axis=1) & np.any(
                ~self._mwall_coarse_mask[self.f_base], axis=1
            )
            cand_c = self.f_base[touches_mw].ravel()
            self.mwall_border_coarse = np.unique(
                cand_c[~self._mwall_coarse_mask[cand_c]]
            ).astype(np.int64)
        else:
            self.mwall_border_coarse = np.array([], dtype=np.int64)
        self._cortex_coarse_indices = np.flatnonzero(~self._mwall_coarse_mask).astype(
            np.int64
        )
        self.coarse_inf_tree = cKDTree(self.v_base_inf)
        self._cortex_coarse_inf_tree = (
            cKDTree(self.v_base_inf[self._cortex_coarse_indices])
            if len(self._cortex_coarse_indices) > 0
            else self.coarse_inf_tree
        )
        self.coarse_csr = _build_surface_csr(self.v_base_fid, self.f_base)
        self.coarse_inf_csr = _build_surface_csr(self.v_base_inf, self.f_base)
        self.normals_base_inf = self._compute_outward_normals(
            self.v_base_inf, self.f_base
        )

        if self.coarse_inf_csr.nnz > 0 and len(self.v_base_fid) > 0:
            for i in range(len(self.v_base_fid)):
                if self.coarse_inf_csr.indptr[i + 1] > self.coarse_inf_csr.indptr[i]:
                    dw = int(self.coarse_inf_csr.indices[self.coarse_inf_csr.indptr[i]])
                    self._shortest_straight_path_inf(
                        i, dw, coarse=True, avoid_mwall=False
                    )
                    break

        self.v_max = len(self.v_base_fid)
        self.f_max = len(self.f_base)
        self.fine_to_coarse_idx = self._query_active_coarse_inf(self.pts_inf).astype(
            np.int32
        )
        self.bary_face_idx, self.bary_weights = self._compute_barycentric_lift_map()

        cache_keys = (
            "v_base_fid",
            "f_base",
            "coarse_to_full_idx",
            "fine_to_coarse_idx",
            "bary_face_idx",
            "bary_weights",
            "_mwall_coarse_mask",
            "inf_center",
            "v_base_inf",
            "curv_coarse",
            "mwall_border_coarse",
            "_cortex_coarse_indices",
            "coarse_inf_tree",
            "_cortex_coarse_inf_tree",
            "coarse_csr",
            "coarse_inf_csr",
            "normals_base_inf",
            "v_max",
            "f_max",
        )
        self._resolution_cache[tf] = {
            **{k: getattr(self, k) for k in cache_keys},
            "_fine_to_coarse_exclude_mwall": self.exclude_mwall,
        }
        while len(self._resolution_cache) > _MAX_RESOLUTION_CACHE:
            oldest_key = next(iter(self._resolution_cache))
            if oldest_key == tf:
                break
            self._resolution_cache.pop(oldest_key, None)

    def _compute_barycentric_lift_map(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute fine-to-coarse barycentric triangle coordinates in inflated space."""
        pts_inf_c = np.ascontiguousarray(
            self.pts_inf - self.inf_center, dtype=np.float64
        )
        v_c = np.ascontiguousarray(self.v_base_inf, dtype=np.float64)
        f_c = np.ascontiguousarray(self.f_base, dtype=np.int64)
        if len(pts_inf_c) == 0 or len(f_c) == 0:
            return np.zeros(len(pts_inf_c), dtype=np.uint32), np.zeros(
                (len(pts_inf_c), 2), dtype=np.float32
            )
        _, fi, closest = igl.point_mesh_squared_distance(pts_inf_c, v_c, f_c)
        fi_arr = np.asarray(fi, dtype=np.int64).ravel()
        closest_arr = np.asarray(closest, dtype=np.float64)
        a = v_c[f_c[fi_arr, 0]]
        b = v_c[f_c[fi_arr, 1]]
        c = v_c[f_c[fi_arr, 2]]
        v0 = b - a
        v1 = c - a
        v2 = closest_arr - a
        d00 = np.einsum("ij,ij->i", v0, v0)
        d01 = np.einsum("ij,ij->i", v0, v1)
        d11 = np.einsum("ij,ij->i", v1, v1)
        d20 = np.einsum("ij,ij->i", v2, v0)
        d21 = np.einsum("ij,ij->i", v2, v1)
        denom = np.maximum(d00 * d11 - d01 * d01, 1e-24)
        w1 = (d11 * d20 - d01 * d21) / denom
        w2 = (d00 * d21 - d01 * d20) / denom
        w0 = 1.0 - w1 - w2
        w_all = np.clip(np.column_stack([w0, w1, w2]), 0.0, 1.0)
        w_sum = np.maximum(w_all.sum(axis=1, keepdims=True), 1e-12)
        w_all /= w_sum
        return (
            np.ascontiguousarray(fi_arr, dtype=np.uint32),
            np.ascontiguousarray(w_all[:, :2], dtype=np.float32),
        )

    def _current_resolution_id(self) -> str:
        for preset in RESOLUTION_PRESETS:
            if abs(self.target_coarse_faces - int(preset["target_faces"])) <= 2000:
                return str(preset["id"])
        return "16k" if self.v_max >= 12000 else "8k"

    def set_coarse_resolution(self, target_coarse_faces: int | str) -> dict[str, Any]:
        """Switch interactive coarse mesh resolution (e.g. ``'8k'`` / ``16000`` or ``'16k'`` / ``32000``)."""
        t0 = time.perf_counter()
        if isinstance(target_coarse_faces, str):
            raw_s = target_coarse_faces.strip().lower()
            matched = next((p for p in RESOLUTION_PRESETS if p["id"] == raw_s), None)
            if matched is not None:
                tf = int(matched["target_faces"])
            else:
                tf = int(raw_s)
        else:
            tf = int(target_coarse_faces)

        if tf < 100 or tf > 500_000:
            raise ValueError(
                f"target_coarse_faces must be between 100 and 500000, got {tf}."
            )

        if tf == self.target_coarse_faces:
            return {
                **self.get_init_payload(),
                "type": "mesh_reloaded",
                "hemi": self.hemi,
                "switch_ms": 0.0,
            }

        old_c2f = self.coarse_to_full_idx
        old_v_max = self.v_max
        n_fine_total = len(self.pts_inf)
        saved_cut_wps_fine: list[list[int]] = []
        for cut in self.cuts:
            wps_f = cut.get("waypoints_fine")
            if isinstance(wps_f, list) and len(wps_f) >= 2:
                saved_cut_wps_fine.append(
                    [int(f) for f in wps_f if 0 <= int(f) < n_fine_total]
                )
            else:
                wps_c = cut.get("waypoints_coarse", [])
                saved_cut_wps_fine.append(
                    [int(old_c2f[int(w)]) for w in wps_c if 0 <= int(w) < old_v_max]
                )

        old_seed_fine = (
            int(self.patch_seed_fine)
            if (
                self.patch_seed_fine is not None
                and 0 <= int(self.patch_seed_fine) < n_fine_total
            )
            else (
                int(old_c2f[self.patch_seed_coarse])
                if (
                    self.patch_seed_coarse is not None
                    and 0 <= self.patch_seed_coarse < old_v_max
                )
                else None
            )
        )
        old_bnd_fine = (
            [
                int(f)
                for f in self.patch_boundary_waypoints_fine
                if 0 <= int(f) < n_fine_total
            ]
            if self.patch_boundary_waypoints_fine
            else [
                int(old_c2f[int(w)])
                for w in self.patch_boundary_waypoints
                if 0 <= int(w) < old_v_max
            ]
        )
        old_parc_id = self.active_parcellation_id
        old_parc_enabled = self.parcellation_enabled
        old_tf = self.target_coarse_faces
        rollback_snap = self._snapshot_edit_state()

        try:
            with self._read_lock:
                self._activate_coarse_level(tf)
                self.last_uv = None
                self._last_sub_to_base = None
                self._last_flatten_cache = None
                self._cut_removed_since_flatten = True
                self._parcellation_cache.clear()
                self._refresh_mwall_loop_and_waypoints(
                    waypoints_fine=(
                        list(self.mwall_waypoints_fine)
                        if len(self.mwall_waypoints_fine) >= 3
                        else None
                    ),
                    loop_fine=(
                        self.mwall_loop_fine if len(self.mwall_loop_fine) >= 3 else None
                    ),
                )

            if self.patch_fine_mask is not None:
                if old_seed_fine is not None:
                    self.patch_seed_fine = old_seed_fine
                    self.patch_seed_coarse = int(self.fine_to_coarse_idx[old_seed_fine])
                if old_bnd_fine:
                    self.patch_boundary_waypoints_fine = list(old_bnd_fine)
                    self.patch_boundary_waypoints = [
                        int(self.fine_to_coarse_idx[f]) for f in old_bnd_fine
                    ]
                fine_m, coarse_m, border_c, border_f = self._finalize_subpatch_masks(
                    self.patch_fine_mask,
                    seed_fine=old_seed_fine,
                    seed_coarse=self.patch_seed_coarse,
                )
                self.patch_fine_mask = fine_m
                self.patch_coarse_mask = coarse_m
                self.patch_border_coarse = border_c
                self.patch_border_fine = border_f
                if self.patch_boundary_path_coarse.size > 0 and len(border_f) > 0:
                    self.patch_boundary_path_coarse = border_c.copy()

            for cut, fine_wps in zip(self.cuts, saved_cut_wps_fine):
                rerouted = False
                if (cut["source"] == "custom" or cut.get("edited")) and len(
                    fine_wps
                ) >= 2:
                    try:
                        (
                            wp_clean,
                            wp_fine_clean,
                            fine_idx,
                            coarse_idx,
                            _,
                        ) = self._route_fine_waypoints(
                            waypoints_fine=fine_wps,
                            snap_to_mwall=bool(cut.get("snap_to_mwall", False)),
                        )
                        cut["waypoints_coarse"] = wp_clean
                        cut["waypoints_fine"] = wp_fine_clean
                        cut["fine_indices"] = fine_idx
                        cut["fine_path"] = fine_idx
                        cut["coarse_indices"] = coarse_idx
                        rerouted = True
                    except ValueError:
                        rerouted = False
                if not rerouted:
                    coarse_raw = self._project_unordered_cut_to_coarse(
                        cut["fine_indices"]
                    )
                    coarse_verts, wps, snap_mw = (
                        self._extract_ordered_coarse_spine_and_waypoints(coarse_raw)
                    )
                    cut["coarse_indices"] = coarse_verts
                    if "fine_path" not in cut or "waypoints_fine" not in cut:
                        f_spine, f_wps, _ = (
                            self._extract_ordered_fine_spine_and_waypoints(
                                cut["fine_indices"]
                            )
                        )
                        cut["fine_path"] = f_spine
                        cut["waypoints_fine"] = f_wps
                    f_wps_cur = cut.get("waypoints_fine") or []
                    if len(f_wps_cur) >= 2:
                        wps = [
                            int(self.fine_to_coarse_idx[int(fv)]) for fv in f_wps_cur
                        ]
                    cut["waypoints_coarse"] = wps
                    if not cut.get("edited") and cut["source"] != "custom":
                        cut["snap_to_mwall"] = snap_mw

            if old_parc_id is not None:
                self.load_parcellation(old_parc_id)
                self.parcellation_enabled = old_parc_enabled
        except Exception:
            with self._read_lock:
                self._activate_coarse_level(old_tf)
                self._parcellation_cache.clear()
            self._restore_edit_state(rollback_snap)
            if old_parc_id is not None:
                try:
                    self.load_parcellation(old_parc_id)
                    self.parcellation_enabled = old_parc_enabled
                except Exception:
                    pass
            raise

        switch_ms = (time.perf_counter() - t0) * 1000.0
        return {
            **self.get_init_payload(),
            "type": "mesh_reloaded",
            "hemi": self.hemi,
            "switch_ms": float(round(switch_ms, 2)),
        }

    def _find_fsaverage_sphere(self) -> Path | None:
        candidates: list[Path] = [self.subjects_dir, self.subject_dir.parent]
        env_sd = os.environ.get("SUBJECTS_DIR")
        if env_sd:
            candidates.append(Path(env_sd))
        fs_home = os.environ.get("FREESURFER_HOME")
        if fs_home:
            candidates.append(Path(fs_home) / "subjects")

        for cand in candidates:
            p = cand / "fsaverage" / "surf" / f"{self.hemi}.sphere.reg"
            if p.exists():
                return p
        return None

    def _resolve_medial_wall(self) -> np.ndarray:
        trg_sphere_path = self.subject_dir / "surf" / f"{self.hemi}.sphere.reg"
        src_sphere_path = self._find_fsaverage_sphere()

        if trg_sphere_path.exists() and src_sphere_path is not None:
            src_s, _ = read_surface(str(src_sphere_path))
            trg_s, _ = read_surface(str(trg_sphere_path))
            self._src_sphere = np.asarray(src_s, dtype=np.float64)
            self._trg_sphere = np.asarray(trg_s, dtype=np.float64)

            tpl = load_json(self.template_path)
            mwall_src_verts: list[int] | None = None
            mwall_key = f"{self.hemi}_mwall"
            excl_key = f"{self.hemi}_excluded"
            if mwall_key in tpl and len(tpl[mwall_key]) > 0:
                mwall_src_verts = tpl[mwall_key]
            elif excl_key in tpl and len(tpl[excl_key]) > 0:
                # If this is a regional sub-patch template (excluding a large portion of
                # the sphere), resolve the true anatomical medial wall from the default
                # fsaverage template when vertex counts are compatible.
                excl_vals = tpl[excl_key]
                use_default_mwall = False
                if (
                    len(excl_vals) > int(0.35 * len(self._src_sphere))
                    and fsaverage_cut_template.is_file()
                ):
                    try:
                        def_tpl = load_json(str(fsaverage_cut_template))
                        def_mw = def_tpl.get(mwall_key)
                        if (
                            isinstance(def_mw, list)
                            and len(def_mw) > 0
                            and max(def_mw) < len(self._src_sphere)
                        ):
                            mwall_src_verts = def_mw
                            use_default_mwall = True
                    except Exception:
                        use_default_mwall = False
                if not use_default_mwall:
                    mwall_src_verts = excl_vals
            elif fsaverage_cut_template.is_file():
                try:
                    def_tpl = load_json(str(fsaverage_cut_template))
                    def_mw = def_tpl.get(mwall_key)
                    if (
                        isinstance(def_mw, list)
                        and len(def_mw) > 0
                        and max(def_mw) < len(self._src_sphere)
                    ):
                        mwall_src_verts = def_mw
                except Exception:
                    pass
            if mwall_src_verts is not None:
                mapped = map_cuts_to_subject(
                    {"mwall": mwall_src_verts},
                    self.subject,
                    self.hemi,
                    subjects_dir=str(self.subjects_dir),
                    src_sphere=self._src_sphere,
                    trg_sphere=self._trg_sphere,
                )
                return np.asarray(mapped["mwall"], dtype=np.int64)
            return np.array([], dtype=np.int64)

        mwall_label = self.subject_dir / "label" / f"{self.hemi}.Medial_wall.label"
        if mwall_label.exists():
            return np.asarray(read_freesurfer_label(str(mwall_label)), dtype=np.int64)

        return np.array([], dtype=np.int64)

    def _make_interactive_config(self, warm_start: bool = False):
        """Return a tuned interactive backend config for the active coarse resolution."""
        return self._backend.interactive_config(
            n_vertices=self.v_max, warm_start=warm_start
        )

    def get_health_summary(self) -> dict[str, Any]:
        """Return a fast lock-safe health metadata summary without taking the job lock."""
        with self._read_lock:
            return {
                "hemi": self.hemi,
                "solver": self._backend.name,
                "n_fine_verts": int(len(self.pts_inf)),
                "n_fine_faces": int(len(self.polys)),
                "n_coarse_verts": int(self.v_max),
                "n_coarse_faces": int(self.f_max),
                "resolution_id": self._current_resolution_id(),
                "n_cuts": len(self.cuts),
                "parcellation": self.active_parcellation_id,
                "parcellation_enabled": bool(self.parcellation_enabled),
                "loaded_patch_name": self.loaded_patch_name,
            }

    def pack_fine_mesh_binary(self) -> bytes:
        """Pack native full-resolution 3D surface geometry and index maps into binary."""
        with self._read_lock:
            n_fine = int(len(self.pts_inf))
            n_faces = int(len(self.polys))
            n_coarse = int(self.v_max)
            n_mw_border = int(len(self.mwall_border_fine))
            hemi_code = 0 if self.hemi.lower().startswith("l") else 1

            header = struct.pack(
                "<4s7I",
                b"AFM1",
                n_fine,
                n_faces,
                n_coarse,
                n_mw_border,
                hemi_code,
                0,
                0,
            )
            verts_f32 = np.ascontiguousarray(
                self.pts_inf - self.inf_center, dtype="<f4"
            )
            faces_u32 = np.ascontiguousarray(self.polys, dtype="<u4")
            curv_f32 = np.ascontiguousarray(self.curv, dtype="<f4")
            f2c_i32 = np.ascontiguousarray(self.fine_to_coarse_idx, dtype="<i4")
            c2f_i32 = np.ascontiguousarray(self.coarse_to_full_idx, dtype="<i4")
            mwb_u32 = np.ascontiguousarray(self.mwall_border_fine, dtype="<u4")
            folded_center = 0.5 * (self.pts_fid.min(axis=0) + self.pts_fid.max(axis=0))
            folded_f32 = np.ascontiguousarray(self.pts_fid - folded_center, dtype="<f4")
            mwm_u8 = np.ascontiguousarray(self._mwall_mask, dtype=np.uint8)

        return b"".join(
            [
                header,
                verts_f32.tobytes(),
                faces_u32.tobytes(),
                curv_f32.tobytes(),
                f2c_i32.tobytes(),
                c2f_i32.tobytes(),
                mwb_u32.tobytes(),
                folded_f32.tobytes(),
                mwm_u8.tobytes(),
            ]
        )

    def pack_bary_map_binary(self) -> bytes:
        """Pack fine-to-coarse barycentric UV-lift map into compact binary (``AFB1``)."""
        with self._read_lock:
            n_fine = int(len(self.bary_face_idx))
            n_coarse_faces = int(self.f_max)
            hemi_code = 0 if self.hemi.lower().startswith("l") else 1
            header = struct.pack(
                "<4s3I",
                b"AFB1",
                n_fine,
                n_coarse_faces,
                hemi_code,
            )
            fi_u32 = np.ascontiguousarray(self.bary_face_idx, dtype="<u4")
            w0_f32 = np.ascontiguousarray(self.bary_weights[:, 0], dtype="<f4")
            w1_f32 = np.ascontiguousarray(self.bary_weights[:, 1], dtype="<f4")
        return b"".join([header, fi_u32.tobytes(), w0_f32.tobytes(), w1_f32.tobytes()])

    def pack_fullres_flatmap_binary(self) -> bytes | None:
        """Pack latest native full-resolution RIGA flatmap into binary (``AFF1``)."""
        with self._read_lock:
            cache = self._last_fullres_cache
            if cache is None:
                return None
            uv_arr = np.ascontiguousarray(cache["uv"], dtype="<f4")
            faces_arr = np.ascontiguousarray(cache["faces"], dtype="<u4")
            orig_arr = np.ascontiguousarray(cache["orig_indices"], dtype="<u4")
            dist_arr = np.ascontiguousarray(cache["vertex_distortion_pct"], dtype="<f4")
            hemi_code = 0 if self.hemi.lower().startswith("l") else 1
        header = struct.pack(
            "<4s4I",
            b"AFF1",
            int(len(uv_arr)),
            int(len(faces_arr)),
            hemi_code,
            0,
        )
        return b"".join(
            [
                header,
                uv_arr.tobytes(),
                faces_arr.tobytes(),
                orig_arr.tobytes(),
                dist_arr.tobytes(),
            ]
        )

    def _query_active_coarse_inf(self, pts_inf_sub: np.ndarray) -> np.ndarray:
        """Map fine inflated points to coarse vertex indices (avoiding excluded mwall)."""
        pts_c = pts_inf_sub - self.inf_center
        workers = -1 if len(pts_c) >= 4096 else 1
        if self.exclude_mwall and len(self._cortex_coarse_indices) > 0:
            _, nn = self._cortex_coarse_inf_tree.query(pts_c, workers=workers)
            return self._cortex_coarse_indices[np.asarray(nn, dtype=np.int64)]
        _, c_idx = self.coarse_inf_tree.query(pts_c, workers=workers)
        return np.asarray(c_idx, dtype=np.int64)

    def _project_unordered_cut_to_coarse(self, fine_indices: np.ndarray) -> np.ndarray:
        """Project an unordered fine vertex set to a connected coarse vertex array."""
        verts = np.asarray(fine_indices, dtype=np.int64)
        if len(verts) == 0:
            return np.array([], dtype=np.int64)
        c_idx = self._query_active_coarse_inf(self.pts_inf[verts])
        unique_c = np.unique(c_idx)
        if len(unique_c) <= 1:
            return unique_c

        sub_csr = self.coarse_csr[unique_c][:, unique_c]
        n_comp, labels = csgraph.connected_components(sub_csr, directed=False)
        if n_comp == 1:
            return unique_c

        # Bridge any disconnected coarse components using closest Euclidean pair + coarse CSR path
        comp_lists = [unique_c[labels == cid] for cid in range(n_comp)]
        merged = set(comp_lists[0].tolist())
        connected_verts = comp_lists[0]
        remaining = comp_lists[1:]
        while remaining:
            tree = cKDTree(self.v_base_inf[connected_verts])
            best_dist = float("inf")
            best_idx = 0
            best_pair = (int(connected_verts[0]), int(remaining[0][0]))
            for r_idx, comp in enumerate(remaining):
                dists, nn = tree.query(self.v_base_inf[comp])
                local_min = int(np.argmin(dists))
                if float(dists[local_min]) < best_dist:
                    best_dist = float(dists[local_min])
                    best_idx = r_idx
                    best_pair = (
                        int(connected_verts[int(nn[local_min])]),
                        int(comp[local_min]),
                    )

            bridge = _shortest_path_csr(self.coarse_csr, best_pair[0], best_pair[1])
            if bridge is not None:
                merged.update(bridge)
            merged.update(remaining[best_idx].tolist())
            connected_verts = np.fromiter(merged, dtype=np.int64)
            remaining.pop(best_idx)

        return np.array(sorted(merged), dtype=np.int64)

    def _project_ordered_path_to_coarse(self, fine_path: np.ndarray) -> np.ndarray:
        """Project an ordered fine geodesic path to a continuous coarse vertex list."""
        if len(fine_path) == 0:
            return np.array([], dtype=np.int64)
        c_raw = self._query_active_coarse_inf(self.pts_inf[fine_path])
        coarse_path: list[int] = []
        for c in np.asarray(c_raw, dtype=np.int64).tolist():
            if not coarse_path:
                coarse_path.append(c)
            elif c != coarse_path[-1]:
                if self.coarse_csr[coarse_path[-1], c] == 0.0:
                    bridge = _shortest_path_csr(self.coarse_csr, coarse_path[-1], c)
                    if bridge is not None and len(bridge) > 1:
                        coarse_path.extend(bridge[1:])
                    else:
                        coarse_path.append(c)
                else:
                    coarse_path.append(c)
        return np.asarray(coarse_path, dtype=np.int64)

    def _align_uv_to_lateral_view(
        self, uv_sub: np.ndarray, sub_to_base: np.ndarray
    ) -> np.ndarray:
        """Properly rotate 2D UV (SO(2), no reflection) to match the 3D Lateral View."""
        uv_arr = np.asarray(uv_sub, dtype=np.float64)
        if len(uv_arr) < 3:
            return uv_arr - uv_arr.mean(axis=0, keepdims=True)

        pts_inf = self.v_base_inf[sub_to_base]
        norms = self.normals_base_inf[sub_to_base]
        is_lh = self.hemi.lower().startswith("l")
        if is_lh:
            # 3D lh lateral camera: back=(-1,0,0), right=(0,-1,0), up=(0,0,1)
            ref = np.column_stack((-pts_inf[:, 1], pts_inf[:, 2]))
            vis = np.clip(-norms[:, 0], 0.0, 1.0)
        else:
            # 3D rh lateral camera: back=(+1,0,0), right=(0,+1,0), up=(0,0,1)
            ref = np.column_stack((pts_inf[:, 1], pts_inf[:, 2]))
            vis = np.clip(norms[:, 0], 0.0, 1.0)

        w = 0.15 + 0.85 * vis
        w /= max(float(np.sum(w)), 1e-12)
        uc = uv_arr - np.sum(uv_arr * w[:, None], axis=0, keepdims=True)
        rc = ref - np.sum(ref * w[:, None], axis=0, keepdims=True)
        H = (uc * w[:, None]).T @ rc
        a = float(H[0, 0] + H[1, 1])
        b = float(H[0, 1] - H[1, 0])
        hypot = float(np.hypot(a, b))
        if hypot > 1e-12:
            c = a / hypot
            s = b / hypot
            rot = np.array([[c, s], [-s, c]], dtype=np.float64)
            uv_rot = uv_arr @ rot
        else:
            uv_rot = uv_arr.copy()
        return uv_rot - uv_rot.mean(axis=0)

    def _align_uv_to_lateral_view_fine(
        self, uv_fine: np.ndarray, orig_indices: np.ndarray
    ) -> np.ndarray:
        """Properly rotate native full-res UV (SO(2)) to match the 3D Lateral View."""
        uv_arr = np.asarray(uv_fine, dtype=np.float64)
        if len(uv_arr) < 3:
            return uv_arr - uv_arr.mean(axis=0, keepdims=True)
        idx = np.asarray(orig_indices, dtype=np.int64)
        pts_inf = self.pts_inf[idx] - self.inf_center
        norms = self.normals_fine_inf[idx]
        is_lh = self.hemi.lower().startswith("l")
        if is_lh:
            ref = np.column_stack((-pts_inf[:, 1], pts_inf[:, 2]))
            vis = np.clip(-norms[:, 0], 0.0, 1.0)
        else:
            ref = np.column_stack((pts_inf[:, 1], pts_inf[:, 2]))
            vis = np.clip(norms[:, 0], 0.0, 1.0)
        w = 0.15 + 0.85 * vis
        w /= max(float(np.sum(w)), 1e-12)
        uc = uv_arr - np.sum(uv_arr * w[:, None], axis=0, keepdims=True)
        rc = ref - np.sum(ref * w[:, None], axis=0, keepdims=True)
        H = (uc * w[:, None]).T @ rc
        a = float(H[0, 0] + H[1, 1])
        b = float(H[0, 1] - H[1, 0])
        hypot = float(np.hypot(a, b))
        if hypot > 1e-12:
            c = a / hypot
            s = b / hypot
            rot = np.array([[c, s], [-s, c]], dtype=np.float64)
            uv_rot = uv_arr @ rot
        else:
            uv_rot = uv_arr.copy()
        return uv_rot - uv_rot.mean(axis=0)

    def _shortest_straight_path_inf(
        self,
        src: int,
        dst: int,
        coarse: bool = False,
        avoid_mwall: bool = True,
        plane_weight: float = 0.18,
        restrict_to_subpatch: bool = False,
    ) -> list[int] | None:
        """Route a straight, chordless, loop-free path along the inflated surface."""
        src_i = int(src)
        dst_i = int(dst)
        if src_i == dst_i:
            return [src_i]

        csr = self.coarse_inf_csr if coarse else self.fine_inf_csr
        pts = self.v_base_inf if coarse else self.pts_inf
        norms = self.normals_base_inf if coarse else self.normals_fine_inf
        mwall_block = (
            (self._mwall_coarse_mask if coarse else self._mwall_mask)
            if avoid_mwall
            else np.zeros(0, dtype=bool)
        )
        p_mask = (
            (self.patch_coarse_mask if coarse else self.patch_fine_mask)
            if restrict_to_subpatch
            else None
        )
        if p_mask is not None:
            blocked = (~p_mask) | mwall_block if len(mwall_block) > 0 else (~p_mask)
        else:
            blocked = mwall_block

        pa = pts[src_i]
        pb = pts[dst_i]
        chord = pb - pa
        avg_n = norms[src_i] + norms[dst_i]
        m_vec = np.cross(chord, avg_n)
        m_len = float(np.linalg.norm(m_vec))
        if m_len < 1e-6:
            m_vec = np.cross(chord, pa + pb)
            m_len = float(np.linalg.norm(m_vec))
        m_hat = (
            (m_vec / m_len).astype(np.float64)
            if m_len >= 1e-6
            else np.zeros(3, dtype=np.float64)
        )

        # Always invoke Numba JIT if enabled; falls back cleanly below if JIT disabled
        try:
            raw = _dijkstra_plane_csr_nb(
                csr.indptr,
                csr.indices,
                csr.data,
                pts,
                blocked,
                src_i,
                dst_i,
                np.ascontiguousarray(pa, dtype=np.float64),
                np.ascontiguousarray(m_hat, dtype=np.float64),
                float(plane_weight),
            )
            if len(raw) == 0 and p_mask is not None and len(mwall_block) > 0:
                raw = _dijkstra_plane_csr_nb(
                    csr.indptr,
                    csr.indices,
                    csr.data,
                    pts,
                    mwall_block,
                    src_i,
                    dst_i,
                    np.ascontiguousarray(pa, dtype=np.float64),
                    np.ascontiguousarray(m_hat, dtype=np.float64),
                    float(plane_weight),
                )
            if len(raw) == 0 and len(blocked) > 0:
                raw = _dijkstra_plane_csr_nb(
                    csr.indptr,
                    csr.indices,
                    csr.data,
                    pts,
                    np.zeros(0, dtype=bool),
                    src_i,
                    dst_i,
                    np.ascontiguousarray(pa, dtype=np.float64),
                    np.ascontiguousarray(m_hat, dtype=np.float64),
                    float(plane_weight),
                )
            if len(raw) > 0:
                return _make_chordless_simple_path(raw.tolist(), csr)
        except Exception:
            pass

        raw_fb = _shortest_path_csr(csr, src_i, dst_i)
        if raw_fb is None:
            return None
        return _make_chordless_simple_path([int(x) for x in raw_fb], csr)

    def _extract_ordered_coarse_spine_and_waypoints(
        self, coarse_verts: np.ndarray, n_waypoints: int = 5
    ) -> tuple[np.ndarray, list[int], bool]:
        """Extract a clean 1D chordless spine and editable control handles."""
        verts = np.asarray(coarse_verts, dtype=np.int64)
        if len(verts) == 0:
            return verts, [], False
        if len(verts) == 1:
            return verts, [int(verts[0])], False

        # Keep largest connected component on coarse_inf_csr so an isolated border
        # vertex never truncates the spine walk.
        sub_all = self.coarse_inf_csr[verts][:, verts]
        n_comp, comp_labels = csgraph.connected_components(sub_all, directed=False)
        if n_comp > 1:
            main_cid = int(np.argmax(np.bincount(comp_labels)))
            main_verts = verts[comp_labels == main_cid]
        else:
            main_verts = verts

        snap_to_mwall = False
        anchor_mwall = None
        if len(self.mwall_border_coarse) > 0:
            tree_mw = cKDTree(self.v_base_inf[self.mwall_border_coarse])
            dists_mw, nn_mw = tree_mw.query(self.v_base_inf[main_verts])
            start_local = int(np.argmin(dists_mw))
            if float(dists_mw[start_local]) <= 12.0:
                snap_to_mwall = True
                anchor_mwall = int(self.mwall_border_coarse[int(nn_mw[start_local])])
        else:
            start_local = int(np.argmax(self.v_base_inf[main_verts, 1]))

        sub_csr = self.coarse_inf_csr[main_verts][:, main_verts]
        dists, preds = csgraph.dijkstra(
            sub_csr, directed=False, indices=start_local, return_predecessors=True
        )
        finite = np.isfinite(dists)
        if not np.any(finite):
            w_idx = np.linspace(
                0, len(main_verts) - 1, min(n_waypoints, len(main_verts)), dtype=int
            )
            return main_verts, [int(main_verts[i]) for i in w_idx], snap_to_mwall

        end_local = int(np.argmax(np.where(finite, dists, -1.0)))
        spine_local: list[int] = []
        cur = end_local
        guard = 0
        while cur >= 0 and guard <= len(main_verts):
            spine_local.append(cur)
            if cur == start_local:
                break
            cur = int(preds[cur])
            guard += 1
        spine_local.reverse()

        spine = [int(main_verts[i]) for i in spine_local]
        if anchor_mwall is not None:
            if anchor_mwall == spine[-1] and len(spine) >= 2:
                spine.reverse()
            elif anchor_mwall not in set(spine):
                bridge = self._shortest_straight_path_inf(
                    anchor_mwall, spine[0], coarse=True, avoid_mwall=self.exclude_mwall
                )
                if bridge and len(bridge) >= 2:
                    spine_set = set(spine)
                    prefix = [v for v in bridge[:-1] if v not in spine_set]
                    spine = prefix + spine
        spine = _make_chordless_simple_path(spine, self.coarse_inf_csr)

        k = max(2, min(int(n_waypoints), len(spine)))
        if len(spine) == 1:
            waypoints = [spine[0], spine[0]]
        else:
            sample_pos = np.linspace(0, len(spine) - 1, k, dtype=int)
            waypoints = []
            for pos in sample_pos.tolist():
                cv = int(spine[pos])
                if not waypoints or waypoints[-1] != cv:
                    waypoints.append(cv)
            if len(waypoints) == 1:
                waypoints.append(int(spine[-1]))
        return np.asarray(spine, dtype=np.int64), waypoints, snap_to_mwall

    def _extract_ordered_fine_spine_and_waypoints(
        self, fine_verts: np.ndarray, n_waypoints: int = 5
    ) -> tuple[np.ndarray, list[int], bool]:
        """Extract a clean 1D chordless fine-mesh spine and editable control handles."""
        verts = np.unique(np.asarray(fine_verts, dtype=np.int64))
        if len(verts) == 0:
            return verts, [], False
        if len(verts) == 1:
            return verts, [int(verts[0])], False

        sub_all = self.fine_inf_csr[verts][:, verts]
        n_comp, comp_labels = csgraph.connected_components(sub_all, directed=False)
        if n_comp > 1:
            main_cid = int(np.argmax(np.bincount(comp_labels)))
            main_verts = verts[comp_labels == main_cid]
        else:
            main_verts = verts

        snap_to_mwall = False
        anchor_mwall = None
        if self._mwall_border_tree is not None and len(self.mwall_border_fine) > 0:
            dists_mw, nn_mw = self._mwall_border_tree.query(self.pts_inf[main_verts])
            start_local = int(np.argmin(dists_mw))
            if float(dists_mw[start_local]) <= 12.0:
                snap_to_mwall = True
                anchor_mwall = int(self.mwall_border_fine[int(nn_mw[start_local])])
        else:
            start_local = int(np.argmax(self.pts_inf[main_verts, 1]))

        sub_csr = self.fine_inf_csr[main_verts][:, main_verts]
        dists, preds = csgraph.dijkstra(
            sub_csr, directed=False, indices=start_local, return_predecessors=True
        )
        finite = np.isfinite(dists)
        if not np.any(finite):
            w_idx = np.linspace(
                0, len(main_verts) - 1, min(n_waypoints, len(main_verts)), dtype=int
            )
            return main_verts, [int(main_verts[i]) for i in w_idx], snap_to_mwall

        end_local = int(np.argmax(np.where(finite, dists, -1.0)))
        spine_local: list[int] = []
        cur = end_local
        guard = 0
        while cur >= 0 and guard <= len(main_verts):
            spine_local.append(cur)
            if cur == start_local:
                break
            cur = int(preds[cur])
            guard += 1
        spine_local.reverse()

        spine = [int(main_verts[i]) for i in spine_local]
        if anchor_mwall is not None:
            if anchor_mwall == spine[-1] and len(spine) >= 2:
                spine.reverse()
            elif anchor_mwall not in set(spine):
                bridge = self._shortest_straight_path_inf(
                    anchor_mwall, spine[0], coarse=False, avoid_mwall=self.exclude_mwall
                )
                if bridge and len(bridge) >= 2:
                    spine_set = set(spine)
                    prefix = [v for v in bridge[:-1] if v not in spine_set]
                    spine = prefix + spine
        spine = _make_chordless_simple_path(spine, self.fine_inf_csr)

        k = max(2, min(int(n_waypoints), len(spine)))
        if len(spine) == 1:
            waypoints = [spine[0], spine[0]]
        else:
            sample_pos = np.linspace(0, len(spine) - 1, k, dtype=int)
            waypoints = []
            for pos in sample_pos.tolist():
                fv = int(spine[pos])
                if not waypoints or waypoints[-1] != fv:
                    waypoints.append(fv)
            if len(waypoints) == 1:
                waypoints.append(int(spine[-1]))
        return np.asarray(spine, dtype=np.int64), waypoints, snap_to_mwall

    @staticmethod
    def _split_path_at_waypoints(
        fine_path: np.ndarray | list[int],
        waypoints_fine: list[int],
        closed: bool = False,
    ) -> list[np.ndarray | None]:
        """Split an ordered fine path into per-segment sub-paths between waypoints."""
        fp = np.asarray(fine_path, dtype=np.int64).ravel()
        wps = [int(w) for w in waypoints_fine]
        ring = fp[:-1] if (closed and len(fp) > 1 and fp[-1] == fp[0]) else fp
        min_wps = 3 if closed else 2
        if len(ring) < 2 or len(wps) < min_wps:
            return []

        pos: list[int] = []
        cur = 0
        for idx_w, w in enumerate(wps):
            found = -1
            for j in range(cur, len(ring)):
                if int(ring[j]) == w:
                    found = j
                    break
            if found < 0 and idx_w == 0:
                for j in range(len(ring)):
                    if int(ring[j]) == w:
                        found = j
                        break
            pos.append(found)
            if found >= 0:
                cur = found

        n_segs = len(wps) if closed else len(wps) - 1
        segs: list[np.ndarray | None] = []
        for i in range(n_segs):
            if not closed or i < len(wps) - 1:
                p0, p1 = pos[i], pos[i + 1]
                if 0 <= p0 < p1:
                    segs.append(ring[p0 : p1 + 1].copy())
                else:
                    segs.append(None)
            else:
                p0, p1 = pos[i], pos[0]
                if p0 >= 0 and p1 >= 0 and p0 > p1:
                    segs.append(
                        np.concatenate([ring[p0:], ring[: p1 + 1]]).astype(np.int64)
                    )
                else:
                    segs.append(None)
        return segs

    @staticmethod
    def _find_preserved_subsegment(
        prev_segments: list[np.ndarray | None], src_v: int, dst_v: int
    ) -> list[int] | None:
        """Return exact previous fine sub-path between ``src_v`` and ``dst_v`` if unchanged."""
        for seg in prev_segments:
            if seg is None or len(seg) < 2:
                continue
            if int(seg[0]) == src_v and int(seg[-1]) == dst_v:
                return seg.tolist()
            idx_src = np.flatnonzero(seg == src_v)
            if len(idx_src) > 0:
                p0 = int(idx_src[0])
                idx_dst = np.flatnonzero(seg[p0 + 1 :] == dst_v)
                if len(idx_dst) > 0:
                    p1 = p0 + 1 + int(idx_dst[0])
                    return seg[p0 : p1 + 1].tolist()
        return None

    def _route_fine_waypoints(
        self,
        waypoints_coarse: list[int] | None = None,
        snap_to_mwall: bool = True,
        waypoints_fine: list[int] | None = None,
        prev_segments: list[np.ndarray | None] | None = None,
    ) -> tuple[list[int], list[int], np.ndarray, np.ndarray, float]:
        """Route straight, chordless fine and coarse paths from fine or coarse waypoints."""
        t0 = time.perf_counter()
        n_fine_total = len(self.pts_inf)
        use_fine_input = waypoints_fine is not None and len(waypoints_fine) >= 2

        if use_fine_input:
            assert waypoints_fine is not None
            fine_waypoints = [int(f) for f in waypoints_fine]
            for fv in fine_waypoints:
                if fv < 0 or fv >= n_fine_total:
                    raise ValueError(
                        f"Fine waypoint {fv} out of bounds [0, {n_fine_total})."
                    )
            wp_clean = [int(self.fine_to_coarse_idx[fv]) for fv in fine_waypoints]
        else:
            if waypoints_coarse is None or len(waypoints_coarse) < 2:
                raise ValueError("At least 2 waypoints are required for a cut.")
            wp_clean = [int(w) for w in waypoints_coarse]
            for w in wp_clean:
                if w < 0 or w >= self.v_max:
                    raise ValueError(
                        f"Coarse waypoint {w} out of bounds [0, {self.v_max})."
                    )
            fine_waypoints = [int(self.coarse_to_full_idx[w]) for w in wp_clean]

        in_subpatch = (
            self.patch_coarse_mask is not None and self.patch_fine_mask is not None
        )
        if in_subpatch:
            assert self.patch_coarse_mask is not None
            assert self.patch_fine_mask is not None
            patch_c_idx = np.flatnonzero(self.patch_coarse_mask)
            patch_f_idx = np.flatnonzero(self.patch_fine_mask)
            for idx_w, w in enumerate(wp_clean):
                if not self.patch_coarse_mask[w] and len(patch_c_idx) > 0:
                    d_c = np.linalg.norm(
                        self.v_base_inf[patch_c_idx] - self.v_base_inf[w], axis=1
                    )
                    wp_clean[idx_w] = int(patch_c_idx[int(np.argmin(d_c))])

            if not use_fine_input:
                fine_waypoints = [int(self.coarse_to_full_idx[w]) for w in wp_clean]
            for idx_f, fv in enumerate(fine_waypoints):
                if not self.patch_fine_mask[fv] and len(patch_f_idx) > 0:
                    d_f = np.linalg.norm(
                        self.pts_inf[patch_f_idx] - self.pts_inf[fv], axis=1
                    )
                    fine_waypoints[idx_f] = int(patch_f_idx[int(np.argmin(d_f))])
            if use_fine_input:
                for idx_f, fv in enumerate(fine_waypoints):
                    c_cand = int(self.fine_to_coarse_idx[fv])
                    if self.patch_coarse_mask[c_cand]:
                        wp_clean[idx_f] = c_cand

            if snap_to_mwall:
                if len(self.patch_border_coarse) > 0:
                    d_bc = np.linalg.norm(
                        self.v_base_inf[self.patch_border_coarse]
                        - self.v_base_inf[wp_clean[0]],
                        axis=1,
                    )
                    order_c = np.argsort(d_bc)
                    chosen_c = int(self.patch_border_coarse[int(order_c[0])])
                    for pos in order_c:
                        cand_c = int(self.patch_border_coarse[int(pos)])
                        if cand_c != wp_clean[1]:
                            chosen_c = cand_c
                            break
                    wp_clean[0] = chosen_c

                anchor_pt = (
                    self.pts_inf[fine_waypoints[0]]
                    if use_fine_input
                    else self.pts_inf[int(self.coarse_to_full_idx[wp_clean[0]])]
                )
                if len(self.patch_border_fine) > 0:
                    d_bf = np.linalg.norm(
                        self.pts_inf[self.patch_border_fine] - anchor_pt, axis=1
                    )
                    order_f = np.argsort(d_bf)
                    chosen_f = int(self.patch_border_fine[int(order_f[0])])
                    for pos in order_f:
                        cand_f = int(self.patch_border_fine[int(pos)])
                        if cand_f != fine_waypoints[1]:
                            chosen_f = cand_f
                            break
                    fine_waypoints[0] = chosen_f
                elif not use_fine_input:
                    fine_waypoints[0] = int(self.coarse_to_full_idx[wp_clean[0]])
        elif snap_to_mwall and self._mwall_border_tree is not None:
            _, nn_idx = self._mwall_border_tree.query(self.pts_inf[fine_waypoints[0]])
            fine_waypoints[0] = int(self.mwall_border_fine[int(nn_idx)])
            c0 = int(
                self._query_active_coarse_inf(
                    self.pts_inf[fine_waypoints[0] : fine_waypoints[0] + 1]
                )[0]
            )
            wp_clean[0] = c0
            if not use_fine_input:
                fine_waypoints[0] = int(self.coarse_to_full_idx[c0])

        fine_path: list[int] = []
        for src_v, dst_v in zip(fine_waypoints[:-1], fine_waypoints[1:]):
            seg: list[int] | None = None
            if prev_segments:
                cand_seg = self._find_preserved_subsegment(prev_segments, src_v, dst_v)
                if cand_seg is not None:
                    interior = cand_seg[1:-1]
                    mwall_ok = not (
                        self.exclude_mwall
                        and len(interior) > 0
                        and bool(np.any(self._mwall_mask[interior]))
                    )
                    patch_ok = not (
                        in_subpatch
                        and self.patch_fine_mask is not None
                        and len(interior) > 0
                        and bool(np.any(~self.patch_fine_mask[interior]))
                    )
                    if mwall_ok and patch_ok:
                        seg = cand_seg
            if seg is None:
                seg = self._shortest_straight_path_inf(
                    src_v,
                    dst_v,
                    coarse=False,
                    avoid_mwall=self.exclude_mwall,
                    restrict_to_subpatch=in_subpatch,
                )
            if not seg:
                raise ValueError(
                    f"No geodesic path found between fine vertices {src_v} and {dst_v}"
                )
            if not fine_path:
                fine_path.extend(seg)
            else:
                fine_path.extend(seg[1:])

        if len(fine_waypoints) > 2:
            dedup_f: list[int] = []
            seen_f: dict[int, int] = {}
            for v in fine_path:
                if v in seen_f:
                    keep = seen_f[v]
                    for rem in dedup_f[keep + 1 :]:
                        seen_f.pop(rem, None)
                    del dedup_f[keep + 1 :]
                else:
                    seen_f[v] = len(dedup_f)
                    dedup_f.append(v)
            fine_path = dedup_f

        fine_indices = np.asarray(fine_path, dtype=np.int64)
        if use_fine_input:
            coarse_proj = self._project_ordered_path_to_coarse(fine_indices)
            coarse_path = _make_chordless_simple_path(
                coarse_proj.tolist(), self.coarse_inf_csr
            )
        else:
            coarse_path = []
            for src_c, dst_c in zip(wp_clean[:-1], wp_clean[1:]):
                seg_c = self._shortest_straight_path_inf(
                    src_c,
                    dst_c,
                    coarse=True,
                    avoid_mwall=self.exclude_mwall,
                    restrict_to_subpatch=in_subpatch,
                )
                if not seg_c:
                    raise ValueError(
                        f"No coarse path found between vertices {src_c} and {dst_c}"
                    )
                if not coarse_path:
                    coarse_path.extend(seg_c)
                else:
                    coarse_path.extend(seg_c[1:])

            if len(wp_clean) > 2:
                dedup_c: list[int] = []
                seen_c: dict[int, int] = {}
                for v in coarse_path:
                    if v in seen_c:
                        keep = seen_c[v]
                        for rem in dedup_c[keep + 1 :]:
                            seen_c.pop(rem, None)
                        del dedup_c[keep + 1 :]
                    else:
                        seen_c[v] = len(dedup_c)
                        dedup_c.append(v)
                coarse_path = dedup_c

        coarse_indices = np.asarray(coarse_path, dtype=np.int64)
        route_ms = (time.perf_counter() - t0) * 1000.0
        return wp_clean, fine_waypoints, fine_indices, coarse_indices, route_ms

    @staticmethod
    def _serialize_cut(cut: dict[str, Any]) -> dict[str, Any]:
        fine_path = cut.get("fine_path")
        if fine_path is None:
            fine_path = cut["fine_indices"]
        return {
            "id": cut["id"],
            "name": cut["name"],
            "color": cut["color"],
            "enabled": bool(cut["enabled"]),
            "source": cut["source"],
            "n_fine": int(len(cut["fine_indices"])),
            "coarse_indices": [int(x) for x in cut["coarse_indices"]],
            "waypoints_coarse": [int(x) for x in cut.get("waypoints_coarse", [])],
            "fine_path": [int(x) for x in fine_path],
            "waypoints_fine": [int(x) for x in cut.get("waypoints_fine", [])],
            "snap_to_mwall": bool(cut.get("snap_to_mwall", False)),
        }

    def get_cuts_payload(self) -> list[dict[str, Any]]:
        return [self._serialize_cut(c) for c in self.cuts]

    def _extract_ordered_mwall_loop_fine(self) -> np.ndarray:
        """Extract an ordered 1D cyclic boundary loop around the active medial wall."""
        if not np.any(self._mwall_mask):
            return np.array([], dtype=np.int64)
        cort_faces = self.polys[~np.any(self._mwall_mask[self.polys], axis=1)]
        if len(cort_faces) == 0:
            return np.array([], dtype=np.int64)
        main_v = _largest_face_component_verts(cort_faces, len(self.pts_inf))
        main_faces = cort_faces[
            main_v[cort_faces[:, 0]]
            & main_v[cort_faces[:, 1]]
            & main_v[cort_faces[:, 2]]
        ]
        if len(main_faces) == 0:
            main_faces = cort_faces
        loop = np.asarray(
            igl.boundary_loop(main_faces.astype(np.int64)), dtype=np.int64
        ).ravel()
        if len(loop) == 0:
            return self.mwall_border_fine.copy()
        top_idx = int(np.argmax(self.pts_inf[loop, 2]))
        loop = np.roll(loop, -top_idx)
        if len(loop) >= 4:
            step_chk = max(1, len(loop) // 8)
            if float(self.pts_inf[loop[step_chk], 1]) < float(
                self.pts_inf[loop[-step_chk], 1]
            ):
                loop = np.concatenate([loop[:1], loop[1:][::-1]])
        return loop

    def _refresh_mwall_loop_and_waypoints(
        self,
        waypoints_fine: list[int] | None = None,
        loop_fine: np.ndarray | None = None,
        n_waypoints: int = 12,
    ) -> None:
        """Update ordered medial wall boundary paths and editable control waypoints."""
        loop = (
            np.asarray(loop_fine, dtype=np.int64)
            if (loop_fine is not None and len(loop_fine) >= 3)
            else self._extract_ordered_mwall_loop_fine()
        )
        self.mwall_loop_fine = loop
        if len(loop) >= 3:
            if waypoints_fine is not None and len(waypoints_fine) >= 3:
                self.mwall_waypoints_fine = [int(x) for x in waypoints_fine]
            else:
                k = max(3, min(int(n_waypoints), len(loop)))
                sample_idx = np.linspace(0, len(loop), k, endpoint=False, dtype=int)
                self.mwall_waypoints_fine = [int(loop[i]) for i in sample_idx.tolist()]
            self.mwall_waypoints_coarse = [
                int(self.fine_to_coarse_idx[fv]) for fv in self.mwall_waypoints_fine
            ]
            closed_fine = np.append(loop, int(loop[0]))
            self.mwall_loop_coarse = self._project_ordered_path_to_coarse(closed_fine)
        else:
            self.mwall_waypoints_fine = []
            self.mwall_waypoints_coarse = []
            self.mwall_loop_coarse = self.mwall_border_coarse.copy()

    def _reanchor_cuts_to_mwall(self) -> None:
        """Re-anchor any ``snap_to_mwall`` cuts after the medial wall boundary moves."""
        if self._mwall_border_tree is None or len(self.mwall_border_fine) == 0:
            return
        for cut in self.cuts:
            if not cut.get("snap_to_mwall", False):
                continue
            if cut["source"] == "custom" or cut.get("edited"):
                wps_f = [int(x) for x in cut.get("waypoints_fine", [])]
                if len(wps_f) < 2:
                    continue
                kept_tail = [fv for fv in wps_f[1:] if not self._mwall_mask[fv]]
                if not kept_tail:
                    _, nn_tip = self._mwall_border_tree.query(self.pts_inf[wps_f[-1]])
                    kept_tail = [int(self.mwall_border_fine[int(nn_tip)])]
                try:
                    (
                        wp_clean,
                        wp_fine_clean,
                        fine_idx,
                        coarse_idx,
                        _,
                    ) = self._route_fine_waypoints(
                        waypoints_fine=[wps_f[0], *kept_tail],
                        snap_to_mwall=True,
                    )
                    cut["waypoints_coarse"] = wp_clean
                    cut["waypoints_fine"] = wp_fine_clean
                    cut["fine_indices"] = fine_idx
                    cut["fine_path"] = fine_idx
                    cut["coarse_indices"] = coarse_idx
                except ValueError:
                    pass
            else:
                orig_spine = cut.get("_orig_fine_path")
                if orig_spine is None:
                    orig_spine = np.asarray(
                        cut.get("fine_path", cut["fine_indices"]), dtype=np.int64
                    ).copy()
                    cut["_orig_fine_path"] = orig_spine
                cort_spine = [
                    int(v) for v in orig_spine.tolist() if not self._mwall_mask[int(v)]
                ]
                if not cort_spine:
                    continue
                _, nn_mw = self._mwall_border_tree.query(self.pts_inf[cort_spine[0]])
                anchor_mw = int(self.mwall_border_fine[int(nn_mw)])
                if anchor_mw != cort_spine[0]:
                    bridge = self._shortest_straight_path_inf(
                        anchor_mw,
                        cort_spine[0],
                        coarse=False,
                        avoid_mwall=self.exclude_mwall,
                    )
                    if bridge and len(bridge) >= 2:
                        spine_set = set(cort_spine)
                        prefix = [v for v in bridge[:-1] if v not in spine_set]
                        cort_spine = prefix + cort_spine
                new_spine = np.asarray(
                    _make_chordless_simple_path(cort_spine, self.fine_inf_csr),
                    dtype=np.int64,
                )
                if len(new_spine) < 2:
                    continue
                cut["fine_indices"] = new_spine
                cut["fine_path"] = new_spine
                coarse_proj = self._project_ordered_path_to_coarse(new_spine)
                coarse_spine = np.asarray(
                    _make_chordless_simple_path(
                        coarse_proj.tolist(), self.coarse_inf_csr
                    ),
                    dtype=np.int64,
                )
                cut["coarse_indices"] = coarse_spine
                k_wp = max(2, min(5, len(new_spine)))
                sample_pos = np.linspace(0, len(new_spine) - 1, k_wp, dtype=int)
                f_wps: list[int] = []
                for pos in sample_pos.tolist():
                    fv = int(new_spine[pos])
                    if not f_wps or f_wps[-1] != fv:
                        f_wps.append(fv)
                if len(f_wps) == 1:
                    f_wps.append(int(new_spine[-1]))
                cut["waypoints_fine"] = f_wps
                cut["waypoints_coarse"] = [
                    int(self.fine_to_coarse_idx[fv]) for fv in f_wps
                ]

    def _apply_mwall_mask(
        self,
        new_mask: np.ndarray,
        waypoints_fine: list[int] | None = None,
        loop_fine: np.ndarray | None = None,
        edited: bool = True,
    ) -> None:
        """Apply a new native medial wall mask and refresh coarse/fine topology."""
        self._mwall_mask = np.asarray(new_mask, dtype=bool).copy()
        self.mwall = np.flatnonzero(self._mwall_mask).astype(np.int64)
        self._mwall_edited = bool(edited)

        keep_cort_f = ~np.any(self._mwall_mask[self.polys], axis=1)
        self.cortex_polys = np.ascontiguousarray(
            self.polys[keep_cort_f], dtype=np.int32
        )
        self.cortex_fine_csr = None

        if len(self.mwall) > 0:
            face_touches_mwall = np.any(self._mwall_mask[self.polys], axis=1)
            cand_border = self.polys[face_touches_mwall].ravel()
            self.mwall_border_fine = np.unique(
                cand_border[~self._mwall_mask[cand_border]]
            ).astype(np.int64)
        else:
            self.mwall_border_fine = np.array([], dtype=np.int64)
        self._mwall_border_tree = (
            cKDTree(self.pts_inf[self.mwall_border_fine])
            if len(self.mwall_border_fine) > 0
            else None
        )

        self._mwall_coarse_mask = self._mwall_mask[self.coarse_to_full_idx].copy()
        if np.any(self._mwall_mask) and not np.any(self._mwall_coarse_mask):
            _, nearest_c = self.coarse_inf_tree.query(
                self.pts_inf[self.mwall].mean(axis=0) - self.inf_center
            )
            self._mwall_coarse_mask[int(nearest_c)] = True

        if np.any(self._mwall_coarse_mask):
            touches_mw = np.any(self._mwall_coarse_mask[self.f_base], axis=1) & np.any(
                ~self._mwall_coarse_mask[self.f_base], axis=1
            )
            cand_c = self.f_base[touches_mw].ravel()
            self.mwall_border_coarse = np.unique(
                cand_c[~self._mwall_coarse_mask[cand_c]]
            ).astype(np.int64)
        else:
            self.mwall_border_coarse = np.array([], dtype=np.int64)

        self._cortex_coarse_indices = np.flatnonzero(~self._mwall_coarse_mask).astype(
            np.int64
        )
        self._cortex_coarse_inf_tree = (
            cKDTree(self.v_base_inf[self._cortex_coarse_indices])
            if len(self._cortex_coarse_indices) > 0
            else self.coarse_inf_tree
        )
        self.fine_to_coarse_idx = self._query_active_coarse_inf(self.pts_inf).astype(
            np.int32
        )

        for tf_key in list(self._resolution_cache.keys()):
            if tf_key != self.target_coarse_faces:
                del self._resolution_cache[tf_key]
        if self.target_coarse_faces in self._resolution_cache:
            cur_entry = self._resolution_cache[self.target_coarse_faces]
            cur_entry["_mwall_coarse_mask"] = self._mwall_coarse_mask
            cur_entry["mwall_border_coarse"] = self.mwall_border_coarse
            cur_entry["_cortex_coarse_indices"] = self._cortex_coarse_indices
            cur_entry["_cortex_coarse_inf_tree"] = self._cortex_coarse_inf_tree
            cur_entry["fine_to_coarse_idx"] = self.fine_to_coarse_idx

        self._refresh_mwall_loop_and_waypoints(
            waypoints_fine=waypoints_fine, loop_fine=loop_fine
        )
        self._reanchor_cuts_to_mwall()

        if self.patch_fine_mask is not None:
            try:
                fine_m, coarse_m, border_c, border_f = self._finalize_subpatch_masks(
                    self.patch_fine_mask,
                    seed_fine=self.patch_seed_fine,
                    seed_coarse=self.patch_seed_coarse,
                )
                self.patch_fine_mask = fine_m
                self.patch_coarse_mask = coarse_m
                self.patch_border_coarse = border_c
                self.patch_border_fine = border_f
            except ValueError:
                pass

    def update_medial_wall(
        self,
        waypoints_coarse: list[int] | None = None,
        waypoints_fine: list[int] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """Route a closed geodesic medial wall loop from control handles and update its mask."""
        t0 = time.perf_counter()
        n_fine_total = len(self.pts_inf)
        if waypoints_fine is not None and len(waypoints_fine) >= 3:
            raw_fine = [int(f) for f in waypoints_fine]
            for fv in raw_fine:
                if fv < 0 or fv >= n_fine_total:
                    raise ValueError(
                        f"Medial wall fine waypoint {fv} out of bounds [0, {n_fine_total})."
                    )
        elif waypoints_coarse is not None and len(waypoints_coarse) >= 3:
            raw_fine = []
            for w in waypoints_coarse:
                cw = int(w)
                if cw < 0 or cw >= self.v_max:
                    raise ValueError(
                        f"Medial wall coarse waypoint {cw} out of bounds [0, {self.v_max})."
                    )
                raw_fine.append(int(self.coarse_to_full_idx[cw]))
        else:
            raise ValueError("Medial wall loop requires at least 3 waypoints.")

        fine_wps: list[int] = []
        for fv in raw_fine:
            if not fine_wps or fine_wps[-1] != fv:
                fine_wps.append(fv)
        if len(fine_wps) > 3 and fine_wps[-1] == fine_wps[0]:
            fine_wps.pop()
        if len(fine_wps) < 3:
            raise ValueError("Medial wall loop requires at least 3 distinct waypoints.")

        prev_mw_segments = (
            self._split_path_at_waypoints(
                np.append(self.mwall_loop_fine, int(self.mwall_loop_fine[0])),
                self.mwall_waypoints_fine,
                closed=True,
            )
            if len(self.mwall_loop_fine) >= 3 and len(self.mwall_waypoints_fine) >= 3
            else []
        )

        loop_pts: list[int] = []
        n_wp = len(fine_wps)
        for idx_s in range(n_wp):
            src_v = fine_wps[idx_s]
            dst_v = fine_wps[(idx_s + 1) % n_wp]
            seg = (
                self._find_preserved_subsegment(prev_mw_segments, src_v, dst_v)
                if prev_mw_segments
                else None
            )
            if seg is None:
                seg = self._shortest_straight_path_inf(
                    src_v, dst_v, coarse=False, avoid_mwall=False
                )
            if not seg:
                raise ValueError(
                    f"No medial wall boundary path found between vertices {src_v} and {dst_v}."
                )
            if len(seg) > 1:
                loop_pts.extend(seg[:-1])
            elif not loop_pts or loop_pts[-1] != src_v:
                loop_pts.append(src_v)

        loop_arr = np.asarray(loop_pts, dtype=np.int64)
        if len(loop_arr) < 3:
            raise ValueError("Medial wall boundary loop is too short.")

        fence_mask = np.zeros(n_fine_total, dtype=bool)
        fence_mask[loop_arr] = True
        rem_verts = np.flatnonzero(~fence_mask)
        if len(rem_verts) < 2:
            raise ValueError("Medial wall boundary loop leaves no cortical vertices.")
        rem_csr = self.fine_csr[rem_verts][:, rem_verts]
        n_comp, labels = csgraph.connected_components(rem_csr, directed=False)
        if n_comp < 2:
            raise ValueError(
                "Medial wall boundary loop did not enclose an interior region."
            )

        cortex_cid = int(np.argmax(np.bincount(labels)))
        cortex_mask = np.zeros(n_fine_total, dtype=bool)
        cortex_mask[rem_verts[labels == cortex_cid]] = True
        cortex_mask[loop_arr] = True
        new_mwall_mask = ~cortex_mask

        cort_f = self.polys[~np.any(new_mwall_mask[self.polys], axis=1)]
        if len(cort_f) == 0:
            raise ValueError("Medial wall boundary loop leaves no cortical faces.")
        main_cort_v = _largest_face_component_verts(cort_f, n_fine_total)
        new_mwall_mask |= ~main_cort_v
        if not np.any(new_mwall_mask):
            raise ValueError("Medial wall boundary loop enclosed zero vertices.")

        self._push_undo_snapshot()
        self.exclude_mwall = True
        self._apply_mwall_mask(
            new_mwall_mask,
            waypoints_fine=fine_wps,
            loop_fine=loop_arr,
            edited=True,
        )
        self._last_flatten_cache = None
        route_ms = (time.perf_counter() - t0) * 1000.0
        return {"id": "mwall", "mwall": self.get_mwall_payload()}, route_ms

    def _snapshot_edit_state(self) -> dict[str, Any]:
        """Capture an in-memory snapshot of cuts, medial wall, and sub-patch state."""
        cuts_copy: list[dict[str, Any]] = []
        for c in self.cuts:
            cc: dict[str, Any] = {
                "id": c["id"],
                "name": c["name"],
                "color": c["color"],
                "enabled": bool(c["enabled"]),
                "source": c["source"],
                "fine_indices": np.asarray(c["fine_indices"], dtype=np.int64).copy(),
                "fine_path": np.asarray(
                    c.get("fine_path", c["fine_indices"]), dtype=np.int64
                ).copy(),
                "coarse_indices": np.asarray(
                    c["coarse_indices"], dtype=np.int64
                ).copy(),
                "waypoints_coarse": [int(x) for x in c.get("waypoints_coarse", [])],
                "waypoints_fine": [int(x) for x in c.get("waypoints_fine", [])],
                "snap_to_mwall": bool(c.get("snap_to_mwall", False)),
                "edited": bool(c.get("edited", False)),
            }
            if "_orig_fine_path" in c:
                cc["_orig_fine_path"] = np.asarray(
                    c["_orig_fine_path"], dtype=np.int64
                ).copy()
            cuts_copy.append(cc)

        return {
            "target_coarse_faces": int(self.target_coarse_faces),
            "cuts": cuts_copy,
            "custom_cut_counter": int(self._custom_cut_counter),
            "loaded_patch_name": self.loaded_patch_name,
            "exclude_mwall": bool(self.exclude_mwall),
            "mwall_edited": bool(self._mwall_edited),
            "mwall_mask": self._mwall_mask.copy(),
            "mwall_waypoints_fine": list(self.mwall_waypoints_fine),
            "mwall_loop_fine": self.mwall_loop_fine.copy(),
            "patch_mode": self.patch_mode,
            "patch_preset_id": self.patch_preset_id,
            "patch_name": self.patch_name,
            "custom_patch_tag": self.custom_patch_tag,
            "patch_seed_coarse": self.patch_seed_coarse,
            "patch_seed_fine": self.patch_seed_fine,
            "patch_radius_mm": self.patch_radius_mm,
            "patch_boundary_waypoints": list(self.patch_boundary_waypoints),
            "patch_boundary_waypoints_fine": list(self.patch_boundary_waypoints_fine),
            "patch_boundary_path_coarse": self.patch_boundary_path_coarse.copy(),
            "patch_boundary_path_fine": self.patch_boundary_path_fine.copy(),
            "patch_fence_to_mwall": bool(self.patch_fence_to_mwall),
            "patch_invert": bool(self.patch_invert),
            "patch_parcel_ids": list(self.patch_parcel_ids),
            "patch_parcellation_id": self.patch_parcellation_id,
            "apply_cuts_in_subpatch": bool(self.apply_cuts_in_subpatch),
            "patch_fine_mask": (
                self.patch_fine_mask.copy()
                if self.patch_fine_mask is not None
                else None
            ),
            "patch_coarse_mask": (
                self.patch_coarse_mask.copy()
                if self.patch_coarse_mask is not None
                else None
            ),
            "patch_border_coarse": self.patch_border_coarse.copy(),
            "patch_border_fine": self.patch_border_fine.copy(),
        }

    def _push_undo_snapshot(self) -> None:
        """Record the current state on the undo stack and clear redo."""
        if self._suppress_undo:
            return
        self._undo_stack.append(self._snapshot_edit_state())
        if len(self._undo_stack) > _MAX_UNDO_HISTORY:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def _restore_edit_state(self, snap: dict[str, Any]) -> None:
        """Restore cuts, medial wall, and sub-patch state from a snapshot."""
        same_res = int(snap["target_coarse_faces"]) == int(self.target_coarse_faces)

        # 1. Medial wall state
        prev_exclude_mwall = self.exclude_mwall
        self.exclude_mwall = bool(snap["exclude_mwall"])
        if not same_res or prev_exclude_mwall != self.exclude_mwall:
            with self._read_lock:
                self.fine_to_coarse_idx = self._query_active_coarse_inf(
                    self.pts_inf
                ).astype(np.int32)
                if self.target_coarse_faces in self._resolution_cache:
                    self._resolution_cache[self.target_coarse_faces][
                        "fine_to_coarse_idx"
                    ] = self.fine_to_coarse_idx
                    self._resolution_cache[self.target_coarse_faces][
                        "_fine_to_coarse_exclude_mwall"
                    ] = self.exclude_mwall
        if (
            not same_res
            or not np.array_equal(self._mwall_mask, snap["mwall_mask"])
            or (bool(self._mwall_edited) != bool(snap["mwall_edited"]))
        ):
            self._apply_mwall_mask(
                snap["mwall_mask"].copy(),
                waypoints_fine=list(snap["mwall_waypoints_fine"]) or None,
                loop_fine=(
                    snap["mwall_loop_fine"].copy()
                    if len(snap["mwall_loop_fine"]) >= 3
                    else None
                ),
                edited=bool(snap["mwall_edited"]),
            )

        # 2. Sub-patch state
        self.patch_mode = snap["patch_mode"]
        self.patch_preset_id = snap["patch_preset_id"]
        self.patch_name = snap["patch_name"]
        self.custom_patch_tag = snap.get("custom_patch_tag")
        self.patch_seed_fine = snap["patch_seed_fine"]
        self.patch_radius_mm = snap["patch_radius_mm"]
        self.patch_boundary_waypoints_fine = list(snap["patch_boundary_waypoints_fine"])
        self.patch_boundary_path_fine = snap["patch_boundary_path_fine"].copy()
        self.patch_fence_to_mwall = bool(snap["patch_fence_to_mwall"])
        self.patch_invert = bool(snap["patch_invert"])
        self.patch_parcel_ids = list(snap.get("patch_parcel_ids", []))
        self.patch_parcellation_id = snap.get("patch_parcellation_id")
        self.apply_cuts_in_subpatch = bool(snap["apply_cuts_in_subpatch"])
        if snap["patch_fine_mask"] is None:
            self.patch_fine_mask = None
            self.patch_coarse_mask = None
            self.patch_border_coarse = np.array([], dtype=np.int64)
            self.patch_border_fine = np.array([], dtype=np.int64)
            self.patch_seed_coarse = None
            self.patch_boundary_waypoints = []
            self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
        elif same_res and snap["patch_coarse_mask"] is not None:
            self.patch_fine_mask = snap["patch_fine_mask"].copy()
            self.patch_coarse_mask = snap["patch_coarse_mask"].copy()
            self.patch_border_coarse = snap["patch_border_coarse"].copy()
            self.patch_border_fine = snap["patch_border_fine"].copy()
            self.patch_seed_coarse = snap["patch_seed_coarse"]
            self.patch_boundary_waypoints = list(snap["patch_boundary_waypoints"])
            self.patch_boundary_path_coarse = snap["patch_boundary_path_coarse"].copy()
        else:
            seed_c = (
                int(self.fine_to_coarse_idx[self.patch_seed_fine])
                if self.patch_seed_fine is not None
                else None
            )
            self.patch_seed_coarse = seed_c
            self.patch_boundary_waypoints = [
                int(self.fine_to_coarse_idx[f])
                for f in self.patch_boundary_waypoints_fine
            ]
            fine_m, coarse_m, border_c, border_f = self._finalize_subpatch_masks(
                snap["patch_fine_mask"],
                seed_fine=self.patch_seed_fine,
                seed_coarse=seed_c,
            )
            self.patch_fine_mask = fine_m
            self.patch_coarse_mask = coarse_m
            self.patch_border_coarse = border_c
            self.patch_border_fine = border_f
            self.patch_boundary_path_coarse = (
                border_c.copy()
                if len(self.patch_boundary_path_fine) > 0
                else np.array([], dtype=np.int64)
            )

        # 3. Cuts list
        restored_cuts: list[dict[str, Any]] = []
        for c in snap["cuts"]:
            cc = {
                "id": c["id"],
                "name": c["name"],
                "color": c["color"],
                "enabled": bool(c["enabled"]),
                "source": c["source"],
                "fine_indices": c["fine_indices"].copy(),
                "fine_path": c["fine_path"].copy(),
                "waypoints_fine": list(c["waypoints_fine"]),
                "snap_to_mwall": bool(c["snap_to_mwall"]),
                "edited": bool(c.get("edited", False)),
            }
            if "_orig_fine_path" in c:
                cc["_orig_fine_path"] = c["_orig_fine_path"].copy()
            if same_res:
                cc["coarse_indices"] = c["coarse_indices"].copy()
                cc["waypoints_coarse"] = list(c["waypoints_coarse"])
            else:
                coarse_raw = self._project_unordered_cut_to_coarse(cc["fine_indices"])
                coarse_verts, wps_c, _ = (
                    self._extract_ordered_coarse_spine_and_waypoints(coarse_raw)
                )
                cc["coarse_indices"] = coarse_verts
                if len(cc["waypoints_fine"]) >= 2:
                    cc["waypoints_coarse"] = [
                        int(self.fine_to_coarse_idx[int(fv)])
                        for fv in cc["waypoints_fine"]
                    ]
                else:
                    cc["waypoints_coarse"] = wps_c
            restored_cuts.append(cc)

        self.cuts = restored_cuts
        self._custom_cut_counter = int(snap["custom_cut_counter"])
        self.loaded_patch_name = snap["loaded_patch_name"]
        self._last_flatten_cache = None
        self._last_fullres_cache = None
        self._cut_removed_since_flatten = True

    def get_history_payload(self) -> dict[str, bool]:
        return {
            "can_undo": len(self._undo_stack) > 0,
            "can_redo": len(self._redo_stack) > 0,
        }

    def undo(self) -> dict[str, Any]:
        """Undo the most recent cut, medial-wall, or sub-patch edit."""
        if not self._undo_stack:
            return {
                "changed": False,
                "cuts": self.get_cuts_payload(),
                "mwall": self.get_mwall_payload(),
                "patch": self.get_patch_payload(),
                **self.get_history_payload(),
            }
        cur_snap = self._snapshot_edit_state()
        prev = self._undo_stack[-1]
        try:
            self._restore_edit_state(prev)
        except Exception:
            self._restore_edit_state(cur_snap)
            raise
        self._undo_stack.pop()
        self._redo_stack.append(cur_snap)
        if len(self._redo_stack) > _MAX_UNDO_HISTORY:
            self._redo_stack.pop(0)
        return {
            "changed": True,
            "cuts": self.get_cuts_payload(),
            "mwall": self.get_mwall_payload(),
            "patch": self.get_patch_payload(),
            "loaded_patch_name": self.loaded_patch_name,
            **self.get_history_payload(),
        }

    def redo(self) -> dict[str, Any]:
        """Redo the most recently undone edit."""
        if not self._redo_stack:
            return {
                "changed": False,
                "cuts": self.get_cuts_payload(),
                "mwall": self.get_mwall_payload(),
                "patch": self.get_patch_payload(),
                **self.get_history_payload(),
            }
        cur_snap = self._snapshot_edit_state()
        nxt = self._redo_stack[-1]
        try:
            self._restore_edit_state(nxt)
        except Exception:
            self._restore_edit_state(cur_snap)
            raise
        self._redo_stack.pop()
        self._undo_stack.append(cur_snap)
        if len(self._undo_stack) > _MAX_UNDO_HISTORY:
            self._undo_stack.pop(0)
        return {
            "changed": True,
            "cuts": self.get_cuts_payload(),
            "mwall": self.get_mwall_payload(),
            "patch": self.get_patch_payload(),
            "loaded_patch_name": self.loaded_patch_name,
            **self.get_history_payload(),
        }

    def get_mwall_payload(self) -> dict[str, Any]:
        """Serialize medial wall status, editable boundary loop, and vertex counts."""
        closed_fine = (
            [*self.mwall_loop_fine.astype(int).tolist(), int(self.mwall_loop_fine[0])]
            if len(self.mwall_loop_fine) >= 3
            else self.mwall_border_fine.astype(int).tolist()
        )
        closed_coarse = (
            self.mwall_loop_coarse.astype(int).tolist()
            if len(self.mwall_loop_coarse) >= 3
            else self.mwall_border_coarse.astype(int).tolist()
        )
        fine_mask_b64 = base64.b64encode(
            np.packbits(self._mwall_mask.astype(np.uint8)).tobytes()
        ).decode("ascii")
        return {
            "available": bool(len(self.mwall) > 0 or len(self._default_mwall) > 0),
            "excluded": bool(self.exclude_mwall),
            "edited": bool(self._mwall_edited),
            "closed": True,
            "n_fine": int(len(self.mwall)),
            "n_fine_total": int(len(self.pts_inf)),
            "n_coarse": int(np.sum(self._mwall_coarse_mask)),
            "coarse_indices": np.flatnonzero(self._mwall_coarse_mask)
            .astype(int)
            .tolist(),
            "border_coarse": self.mwall_border_coarse.astype(int).tolist(),
            "border_fine": self.mwall_border_fine.astype(int).tolist(),
            "fine_path": closed_fine,
            "coarse_path": closed_coarse,
            "waypoints_fine": [int(x) for x in self.mwall_waypoints_fine],
            "waypoints_coarse": [int(x) for x in self.mwall_waypoints_coarse],
            "fine_mask_b64": fine_mask_b64,
        }

    def set_medial_wall(self, excluded: bool) -> dict[str, Any]:
        """Toggle whether the FreeSurfer medial wall is excluded or included."""
        new_val = bool(excluded)
        if self.exclude_mwall != new_val:
            rollback_snap = self._snapshot_edit_state()
            prev_sup = self._suppress_undo
            self._suppress_undo = True
            try:
                self.exclude_mwall = new_val
                with self._read_lock:
                    self.fine_to_coarse_idx = self._query_active_coarse_inf(
                        self.pts_inf
                    ).astype(np.int32)
                    if self.target_coarse_faces in self._resolution_cache:
                        self._resolution_cache[self.target_coarse_faces][
                            "fine_to_coarse_idx"
                        ] = self.fine_to_coarse_idx
                        self._resolution_cache[self.target_coarse_faces][
                            "_fine_to_coarse_exclude_mwall"
                        ] = self.exclude_mwall
                self._last_flatten_cache = None
                self._cut_removed_since_flatten = True
                # Re-evaluate active sub-patch mask under updated medial-wall exclusion
                if self.patch_mode == "preset" and self.patch_preset_id:
                    self.set_subpatch_preset(
                        self.patch_preset_id,
                        radius_mm=self.patch_radius_mm,
                    )
                elif self.patch_mode == "radius" and (
                    self.patch_seed_fine is not None
                    or self.patch_seed_coarse is not None
                ):
                    self.set_subpatch_geodesic(
                        seed_coarse=self.patch_seed_coarse,
                        seed_fine=self.patch_seed_fine,
                        radius_mm=self.patch_radius_mm or 55.0,
                        preset_id=self.patch_preset_id,
                        name=self.patch_name,
                    )
                elif self.patch_mode == "boundary" and (
                    len(self.patch_boundary_waypoints_fine) >= 2
                    or len(self.patch_boundary_waypoints) >= 2
                ):
                    self.set_subpatch_boundary(
                        waypoints_coarse=self.patch_boundary_waypoints,
                        waypoints_fine=(
                            self.patch_boundary_waypoints_fine
                            if len(self.patch_boundary_waypoints_fine) >= 2
                            else None
                        ),
                        fence_to_mwall=self.patch_fence_to_mwall,
                        invert=self.patch_invert,
                        name=self.patch_name,
                    )
            except Exception:
                self._restore_edit_state(rollback_snap)
                raise
            finally:
                self._suppress_undo = prev_sup
            if not self._suppress_undo:
                self._undo_stack.append(rollback_snap)
                if len(self._undo_stack) > _MAX_UNDO_HISTORY:
                    self._undo_stack.pop(0)
                self._redo_stack.clear()
        return {"mwall": self.get_mwall_payload(), "patch": self.get_patch_payload()}

    def get_patch_payload(self) -> dict[str, Any]:
        """Serialize the active region / sub-patch configuration and masks."""
        is_subpatch = self.patch_coarse_mask is not None
        n_fine_total = int(len(self.pts_inf))
        if is_subpatch:
            disp_mask = self.patch_coarse_mask.astype(int).tolist()
            n_coarse = int(np.sum(self.patch_coarse_mask))
            fine_bool = (
                self.patch_fine_mask
                if self.patch_fine_mask is not None
                else np.ones(n_fine_total, dtype=bool)
            )
            n_fine = int(np.sum(fine_bool))
            border_c = self.patch_border_coarse.astype(int).tolist()
            border_f = self.patch_border_fine.astype(int).tolist()
            fine_mask_b64: str | None = base64.b64encode(
                np.packbits(fine_bool.astype(np.uint8)).tobytes()
            ).decode("ascii")
        else:
            if self.exclude_mwall and np.any(self._mwall_coarse_mask):
                disp_mask = (~self._mwall_coarse_mask).astype(int).tolist()
                n_coarse = int(np.sum(~self._mwall_coarse_mask))
                n_fine = int(n_fine_total - len(self.mwall))
            else:
                disp_mask = np.ones(self.v_max, dtype=int).tolist()
                n_coarse = int(self.v_max)
                n_fine = n_fine_total
            border_c = []
            border_f = []
            fine_mask_b64 = None
        return {
            "mode": self.patch_mode,
            "preset_id": self.patch_preset_id,
            "name": self.patch_name,
            "is_subpatch": bool(is_subpatch),
            "exclude_mwall": bool(self.exclude_mwall),
            "seed_coarse": (
                int(self.patch_seed_coarse)
                if self.patch_seed_coarse is not None
                else None
            ),
            "seed_fine": (
                int(self.patch_seed_fine) if self.patch_seed_fine is not None else None
            ),
            "radius_mm": (
                float(round(self.patch_radius_mm, 1))
                if self.patch_radius_mm is not None
                else None
            ),
            "boundary_waypoints": [int(x) for x in self.patch_boundary_waypoints],
            "boundary_waypoints_fine": [
                int(x) for x in self.patch_boundary_waypoints_fine
            ],
            "boundary_path_coarse": [int(x) for x in self.patch_boundary_path_coarse],
            "boundary_path_fine": [int(x) for x in self.patch_boundary_path_fine],
            "fence_to_mwall": bool(self.patch_fence_to_mwall),
            "invert": bool(self.patch_invert),
            "parcel_ids": [int(x) for x in self.patch_parcel_ids],
            "parcellation_id": self.patch_parcellation_id,
            "patch_tag": self.custom_patch_tag,
            "apply_cuts": bool(self.apply_cuts_in_subpatch),
            "n_coarse": n_coarse,
            "n_fine": n_fine,
            "n_fine_total": n_fine_total,
            "coarse_mask": disp_mask,
            "border_coarse": border_c,
            "border_fine": border_f,
            "fine_mask_b64": fine_mask_b64,
        }

    def get_init_payload(self) -> dict[str, Any]:
        return {
            "type": "init_mesh",
            "solver": self._backend.name,
            "subject": self.subject,
            "hemi": self.hemi,
            "folded_surface": self.folded_surface_name,
            "n_fine_verts": int(len(self.pts_inf)),
            "n_coarse_verts": int(self.v_max),
            "n_coarse_faces": int(self.f_max),
            "target_coarse_faces": int(self.target_coarse_faces),
            "resolution_id": self._current_resolution_id(),
            "resolution_presets": RESOLUTION_PRESETS,
            "can_autoload_cuts": self.can_autoload_cuts(),
            "startup_ms": float(round(self.startup_ms, 2)),
            "vertices_inf": np.round(self.v_base_inf, 3).tolist(),
            "faces": self.f_base.astype(int).tolist(),
            "curv": np.round(self.curv_coarse, 4).tolist(),
            "mwall_border_coarse": self.mwall_border_coarse.astype(int).tolist(),
            "mwall": self.get_mwall_payload(),
            "cuts": self.get_cuts_payload(),
            "patch": self.get_patch_payload(),
            "patch_presets": [
                {"id": p["id"], "name": p["name"], "radius_mm": p["radius_mm"]}
                for p in PATCH_PRESETS
            ],
            "parcellations": self.list_parcellations(),
            "parcellation": self.get_parcellation_payload(),
            "patch_loaded": bool(self.initial_patch_loaded),
            "loaded_patch_name": self.loaded_patch_name,
            "can_undo": len(self._undo_stack) > 0,
            "can_redo": len(self._redo_stack) > 0,
            "last_flatten": self._last_flatten_cache,
        }

    def _get_freesurfer_lut(self) -> dict[str, tuple[int, int, int]]:
        if self._fs_lut is None:
            self._fs_lut = read_freesurfer_lut()
        return self._fs_lut

    def _get_fsavg_to_subj_nn(self) -> np.ndarray:
        if self._fsavg_to_subj_nn is None:
            if self._src_sphere is None or self._trg_sphere is None:
                raise RuntimeError(
                    f"Cannot project fsaverage parcellation: {self.hemi}.sphere.reg "
                    f"missing for {self.subject} or fsaverage."
                )
            src_norm = np.linalg.norm(self._src_sphere, axis=1, keepdims=True)
            trg_norm = np.linalg.norm(self._trg_sphere, axis=1, keepdims=True)
            src_u = self._src_sphere / np.maximum(src_norm, 1e-12)
            trg_u = self._trg_sphere / np.maximum(trg_norm, 1e-12)
            _, nn = cKDTree(src_u).query(trg_u)
            self._fsavg_to_subj_nn = np.asarray(nn, dtype=np.int64)
        return self._fsavg_to_subj_nn

    def _discover_parcellation_sources(
        self,
    ) -> dict[str, tuple[Path, str, str]]:
        """Return ``{parc_id: (annot_path, source, display_label)}``."""
        prefix = f"{self.hemi}."
        suffix = ".annot"
        found: dict[str, tuple[Path, str, str]] = {}

        for pid, cpath in self._custom_parcellations.items():
            if cpath.is_file():
                base_lbl = PARCELLATION_DISPLAY_NAMES.get(pid, pid)
                found[pid] = (cpath, "file", base_lbl)

        if self._parcellations_dir.is_dir():
            for p in sorted(self._parcellations_dir.glob(f"{prefix}*{suffix}")):
                if not p.is_file():
                    continue
                pid = p.name[len(prefix) : -len(suffix)]
                if not pid or pid in found:
                    continue
                base_lbl = PARCELLATION_DISPLAY_NAMES.get(pid, pid)
                found[pid] = (p, "library", f"{base_lbl} [library]")

        subj_label_dir = self.subject_dir / "label"
        if subj_label_dir.is_dir():
            for p in sorted(subj_label_dir.glob(f"{prefix}*{suffix}")):
                if not p.is_file():
                    continue
                pid = p.name[len(prefix) : -len(suffix)]
                if not pid or pid in found:
                    continue
                lbl = PARCELLATION_DISPLAY_NAMES.get(pid, pid)
                found[pid] = (p, "subject", lbl)

        if self._src_sphere is not None and self._trg_sphere is not None:
            src_sphere_path = self._find_fsaverage_sphere()
            if src_sphere_path is not None:
                fsavg_label_dir = src_sphere_path.parent.parent / "label"
                if fsavg_label_dir.is_dir():
                    for p in sorted(fsavg_label_dir.glob(f"{prefix}*{suffix}")):
                        if not p.is_file():
                            continue
                        pid = p.name[len(prefix) : -len(suffix)]
                        if not pid or pid in found:
                            continue
                        base_lbl = PARCELLATION_DISPLAY_NAMES.get(pid, pid)
                        found[pid] = (p, "fsaverage", f"{base_lbl} [fsaverage]")

        return found

    def list_parcellations(self) -> list[dict[str, Any]]:
        """List available cortical parcellations (``.annot``) for this hemisphere."""
        sources = self._discover_parcellation_sources()
        source_rank = {
            "uploaded": 0,
            "file": 1,
            "library": 2,
            "subject": 3,
            "fsaverage": 4,
        }
        items: list[tuple[str, str, str]] = [
            (pid, src, lbl) for pid, (_, src, lbl) in sources.items()
        ]
        for pid, lbl in self._uploaded_parcellations.items():
            if pid not in sources and pid in self._parcellation_fine_cache:
                items.append((pid, "uploaded", lbl))
        ordered = sorted(
            items,
            key=lambda it: (
                source_rank.get(it[1], 9),
                _PARCELLATION_PRIORITY.get(it[0], 50),
                it[0].lower(),
            ),
        )
        return [
            {
                "id": pid,
                "label": lbl,
                "source": src,
            }
            for pid, src, lbl in ordered
        ]

    def _project_fine_labels_to_coarse(
        self, labels_fine: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Project native-mesh parcel labels onto coarse vertices and triangles."""
        vertex_labels = np.asarray(labels_fine[self.coarse_to_full_idx], dtype=np.int32)
        if self.f_max == 0:
            return vertex_labels, np.empty(0, dtype=np.int32)

        l0 = vertex_labels[self.f_base[:, 0]]
        l1 = vertex_labels[self.f_base[:, 1]]
        l2 = vertex_labels[self.f_base[:, 2]]
        face_labels = l0.copy()

        unanimous = (l0 == l1) & (l1 == l2)
        diff_idx = np.flatnonzero(~unanimous)
        if len(diff_idx) > 0:
            f_diff = self.f_base[diff_idx]
            centroids_inf = (
                self.v_base_inf[f_diff[:, 0]]
                + self.v_base_inf[f_diff[:, 1]]
                + self.v_base_inf[f_diff[:, 2]]
            ) / 3.0 + self.inf_center
            _, nn_fine = self._full_inf_tree.query(centroids_inf)
            lc = np.asarray(
                labels_fine[np.asarray(nn_fine, dtype=np.int64)], dtype=np.int32
            )

            a = l0[diff_idx]
            b = l1[diff_idx]
            c = l2[diff_idx]

            # Fallback order:
            # 1) Fine-mesh centroid label when valid and agreeing with >=1 corner
            # 2) Valid 2-of-3 corner majority
            # 3) Valid fine-mesh centroid label (e.g. 3-way junction or narrow sulcus)
            # 4) First valid corner label (or -1 if all unlabeled)
            resolved = np.where(a >= 0, a, np.where(b >= 0, b, c))
            resolved = np.where(lc >= 0, lc, resolved)
            maj_ab = (a == b) & (a >= 0)
            maj_ac = (a == c) & (a >= 0)
            maj_bc = (b == c) & (b >= 0)
            resolved = np.where(maj_bc, b, resolved)
            resolved = np.where(maj_ac, a, resolved)
            resolved = np.where(maj_ab, a, resolved)
            center_supported = (lc >= 0) & ((lc == a) | (lc == b) | (lc == c))
            resolved = np.where(center_supported, lc, resolved)
            face_labels[diff_idx] = resolved.astype(np.int32)

        return vertex_labels, face_labels

    def _normalize_parcellation_id(
        self, name_or_path: str, *, allow_file_path: bool = True
    ) -> str:
        raw = str(name_or_path).strip()
        if not raw:
            raise ValueError("Parcellation identifier cannot be empty.")

        if allow_file_path:
            cand_path = Path(raw).expanduser()
            if cand_path.is_file():
                resolved = cand_path.resolve()
                fname = resolved.name
                prefix = f"{self.hemi}."
                if fname.startswith(prefix) and fname.endswith(".annot"):
                    pid = fname[len(prefix) : -len(".annot")]
                elif fname.endswith(".annot"):
                    pid = fname[: -len(".annot")]
                else:
                    pid = fname
                prev = self._custom_parcellations.get(pid)
                if prev != resolved:
                    self._custom_parcellations[pid] = resolved
                    self._parcellation_cache.pop(pid, None)
                    self._parcellation_fine_cache.pop(pid, None)
                return pid
        else:
            if (
                len(raw) > 256
                or "/" in raw
                or "\\" in raw
                or "\x00" in raw
                or ".." in raw
            ):
                raise ValueError("Invalid parcellation identifier.")

        cleaned = raw
        prefix = f"{self.hemi}."
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
        if cleaned.endswith(".annot"):
            cleaned = cleaned[: -len(".annot")]
        return cleaned

    def load_parcellation(
        self, parcellation: str, *, allow_file_path: bool = True
    ) -> dict[str, Any]:
        """Load a FreeSurfer parcellation (e.g. ``'aparc'``) and enable display."""
        pid = self._normalize_parcellation_id(
            parcellation, allow_file_path=allow_file_path
        )
        sources = self._discover_parcellation_sources()
        if pid not in sources and pid not in self._parcellation_fine_cache:
            avail = ", ".join(sorted(sources.keys())) or "none"
            raise FileNotFoundError(
                f"Parcellation {parcellation!r} not found for {self.subject} "
                f"({self.hemi}). Available: {avail}"
            )

        if pid not in self._parcellation_cache:
            if pid in self._parcellation_fine_cache:
                fine_entry = self._parcellation_fine_cache[pid]
                labels_fine = fine_entry["labels_fine"]
                parcels = fine_entry["parcels"]
                source = fine_entry["source"]
                display_label = fine_entry["label"]
            else:
                annot_path, source, display_label = sources[pid]
                labels_raw, parcels = read_freesurfer_annot(
                    str(annot_path),
                    hemi=self.hemi,
                    lut=self._get_freesurfer_lut(),
                )
                n_fine = len(self.pts_inf)
                if source == "fsaverage":
                    if self._src_sphere is None or len(labels_raw) != len(
                        self._src_sphere
                    ):
                        raise ValueError(
                            f"fsaverage annotation {annot_path.name} has "
                            f"{len(labels_raw)} vertices, expected "
                            f"{len(self._src_sphere) if self._src_sphere is not None else 0}."
                        )
                    labels_fine = labels_raw[self._get_fsavg_to_subj_nn()]
                elif len(labels_raw) == n_fine:
                    labels_fine = labels_raw
                elif (
                    self._src_sphere is not None
                    and self._trg_sphere is not None
                    and len(labels_raw) == len(self._src_sphere)
                ):
                    labels_fine = labels_raw[self._get_fsavg_to_subj_nn()]
                    source = "fsaverage"
                else:
                    raise ValueError(
                        f"Annotation {annot_path.name} vertex count ({len(labels_raw)}) "
                        f"does not match {self.hemi} surface ({n_fine})."
                    )
                self._parcellation_fine_cache[pid] = {
                    "labels_fine": labels_fine,
                    "parcels": parcels,
                    "source": source,
                    "label": display_label,
                }

            vertex_labels, face_labels = self._project_fine_labels_to_coarse(
                labels_fine
            )
            fine_labels_b64 = base64.b64encode(
                np.ascontiguousarray(labels_fine, dtype="<i2").tobytes()
            ).decode("ascii")
            self._parcellation_cache[pid] = {
                "id": pid,
                "label": display_label,
                "source": source,
                "n_parcels": int(len(parcels)),
                "parcels": parcels,
                "vertex_labels": vertex_labels.astype(int).tolist(),
                "face_labels": face_labels.astype(int).tolist(),
                "fine_vertex_labels_b64": fine_labels_b64,
            }

        self.active_parcellation_id = pid
        self.parcellation_enabled = True
        return self.get_parcellation_payload()  # type: ignore[return-value]

    def load_parcellation_bytes(
        self,
        raw_bytes: bytes,
        filename: str = "uploaded.annot",
        *,
        save_to_library: bool = False,
    ) -> dict[str, Any]:
        """Validate and load a FreeSurfer ``.annot`` file from raw bytes.

        Supports both native-resolution annotations and ``fsaverage``-resolution
        annotations (automatically projected via ``sphere.reg``). When
        ``save_to_library`` is True, atomically copies the validated file into
        ``self._parcellations_dir`` as ``{hemi}.{pid}.annot``.
        """
        if not raw_bytes:
            raise ValueError("Uploaded parcellation file is empty.")
        if len(raw_bytes) > _MAX_PATCH_UPLOAD_BYTES:
            raise ValueError(
                f"Uploaded parcellation exceeds maximum size "
                f"({_MAX_PATCH_UPLOAD_BYTES // (1024 * 1024)} MB)."
            )

        base_name = Path(str(filename or "uploaded.annot")).name
        stem = base_name
        if stem.lower().endswith(".annot"):
            stem = stem[:-6]
        for hemi_pref in ("lh.", "rh."):
            if stem.lower().startswith(hemi_pref):
                stem = stem[3:]
                break
        pid = sanitize_template_name(stem or "custom_parc")

        tmp_fd, tmp_path = tempfile.mkstemp(prefix=".af_annot_", suffix=".annot")
        try:
            with os.fdopen(tmp_fd, "wb") as fp:
                fp.write(raw_bytes)
            try:
                labels_raw, parcels = read_freesurfer_annot(
                    tmp_path,
                    hemi=self.hemi,
                    lut=self._get_freesurfer_lut(),
                )
            except Exception as exc:
                raise ValueError(
                    f"Could not parse FreeSurfer .annot file {base_name!r}: {exc}"
                ) from exc
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        n_fine = len(self.pts_inf)
        source = "uploaded"
        if len(labels_raw) == n_fine:
            labels_fine = labels_raw
        elif (
            self._src_sphere is not None
            and self._trg_sphere is not None
            and len(labels_raw) == len(self._src_sphere)
        ):
            labels_fine = labels_raw[self._get_fsavg_to_subj_nn()]
        else:
            raise ValueError(
                f"Annotation {base_name!r} has {len(labels_raw):,} vertices, which "
                f"matches neither {self.subject} ({n_fine:,}) nor fsaverage"
                + (
                    f" ({len(self._src_sphere):,})."
                    if self._src_sphere is not None
                    else "."
                )
            )

        saved_path: str | None = None
        base_lbl = PARCELLATION_DISPLAY_NAMES.get(pid, pid)
        if save_to_library:
            self._parcellations_dir.mkdir(parents=True, exist_ok=True)
            dst_path = _safe_export_target(
                self._parcellations_dir, f"{self.hemi}.{pid}.annot"
            )
            lib_fd, lib_tmp = tempfile.mkstemp(
                dir=str(self._parcellations_dir),
                prefix=f".af_lib_{self.hemi}_",
                suffix=".annot",
            )
            try:
                with os.fdopen(lib_fd, "wb") as fp:
                    fp.write(raw_bytes)
                _apply_export_permissions(lib_tmp, dst_path)
                os.replace(lib_tmp, dst_path)
            except Exception:
                if os.path.exists(lib_tmp):
                    try:
                        os.unlink(lib_tmp)
                    except OSError:
                        pass
                raise
            source = "library"
            display_label = f"{base_lbl} [library]"
            saved_path = str(dst_path)
            self._uploaded_parcellations.pop(pid, None)
        else:
            display_label = f"{base_lbl} [uploaded]"
            self._uploaded_parcellations[pid] = display_label

        self._parcellation_fine_cache[pid] = {
            "labels_fine": labels_fine,
            "parcels": parcels,
            "source": source,
            "label": display_label,
        }
        self._parcellation_cache.pop(pid, None)
        payload = self.load_parcellation(pid, allow_file_path=False)
        return {
            "parcellation": payload,
            "parcellations": self.list_parcellations(),
            "saved_path": saved_path,
        }

    def set_parcellation_enabled(self, enabled: bool) -> dict[str, Any]:
        """Toggle parcellation overlay visibility on or off."""
        new_enabled = bool(enabled)
        if new_enabled and self.active_parcellation_id is None:
            avail = self.list_parcellations()
            if not avail:
                raise FileNotFoundError(
                    f"No FreeSurfer parcellations (.annot) available for "
                    f"{self.subject} ({self.hemi})."
                )
            return self.load_parcellation(avail[0]["id"])
        self.parcellation_enabled = new_enabled
        payload = self.get_parcellation_payload()
        if payload is not None:
            return payload
        return {"enabled": False, "id": None}

    def get_parcellation_payload(self) -> dict[str, Any] | None:
        """Serialize the active parcellation state, or None if none loaded."""
        if (
            self.active_parcellation_id is None
            or self.active_parcellation_id not in self._parcellation_cache
        ):
            return None
        cached = self._parcellation_cache[self.active_parcellation_id]
        return {
            **cached,
            "enabled": bool(self.parcellation_enabled),
        }

    def _load_template_dict(
        self,
        tpl: dict[str, Any],
        *,
        fallback_name: str | None = None,
    ) -> dict[str, Any]:
        """Apply a template JSON dictionary (full-hemisphere cuts or regional sub-patch)."""
        if not isinstance(tpl, dict):
            raise ValueError("Template JSON must be a JSON object.")
        if self._src_sphere is None or self._trg_sphere is None:
            raise RuntimeError(
                f"Cannot map template cuts: {self.hemi}.sphere.reg missing for "
                f"{self.subject} or fsaverage."
            )

        prefix = f"{self.hemi}_"
        solid_suffixes = {"mwall", "excluded"}
        has_hemi_entries = any(
            isinstance(k, str) and k.startswith(prefix) and isinstance(v, list)
            for k, v in tpl.items()
        )
        if not has_hemi_entries:
            raise ValueError(
                f"Template contains no '{prefix}*' vertex entries for {self.hemi.upper()}."
            )

        raw_tpl_pname = tpl.get("patch_name")
        tpl_patch_tag = (
            sanitize_patch_name(raw_tpl_pname)
            if isinstance(raw_tpl_pname, str) and raw_tpl_pname.strip()
            else None
        )
        source_subject = (
            str(tpl.get("source_subject")).strip()
            if isinstance(tpl.get("source_subject"), str)
            and str(tpl.get("source_subject")).strip()
            else "fsaverage"
        )

        self._push_undo_snapshot()
        prev_sup = self._suppress_undo
        self._suppress_undo = True
        try:
            if self._mwall_edited:
                default_mask = np.zeros(len(self.pts_inf), dtype=bool)
                if len(self._default_mwall) > 0:
                    default_mask[self._default_mwall] = True
                self.exclude_mwall = True
                self._apply_mwall_mask(default_mask, edited=False)
                self._cut_removed_since_flatten = True

            # Handle optional custom medial wall in full-hemisphere templates
            mwall_key = f"{prefix}mwall"
            excl_key = f"{prefix}excluded"
            has_excluded = (
                excl_key in tpl
                and isinstance(tpl[excl_key], list)
                and len(tpl[excl_key]) > 0
            )
            has_mwall = (
                mwall_key in tpl
                and isinstance(tpl[mwall_key], list)
                and len(tpl[mwall_key]) > 0
            )

            ordered_specs: list[tuple[str, str, str]] = [
                (key, display_name, color)
                for key, display_name, color in TEMPLATE_CUT_SPECS
                if f"{prefix}{key}" in tpl and isinstance(tpl[f"{prefix}{key}"], list)
            ]
            known_keys = {key for key, _, _ in ordered_specs}
            extra_idx = 0
            for raw_k, raw_v in tpl.items():
                if (
                    not isinstance(raw_k, str)
                    or not raw_k.startswith(prefix)
                    or not isinstance(raw_v, list)
                ):
                    continue
                suffix = raw_k[len(prefix) :]
                if (
                    not suffix
                    or suffix in solid_suffixes
                    or suffix in known_keys
                    or suffix.startswith("_")
                ):
                    continue
                disp = suffix.replace("_", " ").replace("-", " ").title()
                col = CUSTOM_CUT_COLORS[extra_idx % len(CUSTOM_CUT_COLORS)]
                extra_idx += 1
                ordered_specs.append((suffix, disp, col))

            vdict = {
                key: np.asarray(tpl[f"{prefix}{key}"], dtype=np.int64)
                for key, _, _ in ordered_specs
            }
            if has_excluded:
                vdict["excluded"] = np.asarray(tpl[excl_key], dtype=np.int64)
            elif has_mwall:
                vdict["mwall"] = np.asarray(tpl[mwall_key], dtype=np.int64)

            mapped = (
                map_cuts_to_subject(
                    vdict,
                    self.subject,
                    self.hemi,
                    source_subject=source_subject,
                    subjects_dir=str(self.subjects_dir),
                    src_sphere=self._src_sphere,
                    trg_sphere=self._trg_sphere,
                )
                if vdict
                else {}
            )
            cut_only_mapped = {
                k: v for k, v in mapped.items() if k not in solid_suffixes
            }
            fixed = (
                ensure_continuous_cuts(
                    cut_only_mapped,
                    self.subject,
                    self.hemi,
                    solid_keys={"mwall", "excluded"},
                    subjects_dir=str(self.subjects_dir),
                    pts_inflated=self.pts_inf,
                    polys=self.polys,
                    pts_fiducial=self.pts_fid,
                )
                if cut_only_mapped
                else {}
            )

            # Apply solid excluded region as a sub-patch if it is distinct from mwall
            loaded_as_subpatch = False
            if has_excluded:
                mapped_excl = np.asarray(mapped["excluded"], dtype=np.int64)
                same_as_mwall = len(self.mwall) > 0 and np.array_equal(
                    np.unique(mapped_excl), np.unique(self.mwall)
                )
                if not same_as_mwall:
                    raw_keep = np.ones(len(self.pts_inf), dtype=bool)
                    valid_e = mapped_excl[
                        (mapped_excl >= 0) & (mapped_excl < len(self.pts_inf))
                    ]
                    raw_keep[valid_e] = False
                    fine_mask, coarse_mask, border_c, border_f = (
                        self._finalize_subpatch_masks(raw_keep)
                    )
                    self.patch_mode = "template"
                    self.patch_preset_id = None
                    self.patch_name = (
                        str(raw_tpl_pname).strip()
                        if isinstance(raw_tpl_pname, str) and raw_tpl_pname.strip()
                        else (fallback_name or "Template Patch")
                    )
                    self.custom_patch_tag = tpl_patch_tag
                    self.patch_seed_coarse = None
                    self.patch_seed_fine = None
                    self.patch_radius_mm = None
                    self.patch_boundary_waypoints = []
                    self.patch_boundary_waypoints_fine = []
                    self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
                    self.patch_boundary_path_fine = np.array([], dtype=np.int64)
                    self.patch_fence_to_mwall = True
                    self.patch_invert = False
                    self.patch_parcel_ids = []
                    self.patch_parcellation_id = None
                    self.apply_cuts_in_subpatch = len(ordered_specs) > 0
                    self.patch_fine_mask = fine_mask
                    self.patch_coarse_mask = coarse_mask
                    self.patch_border_coarse = border_c
                    self.patch_border_fine = border_f
                    loaded_as_subpatch = True
            elif has_mwall:
                mapped_mw = np.asarray(mapped["mwall"], dtype=np.int64)
                if not np.array_equal(np.unique(mapped_mw), np.unique(self.mwall)):
                    mw_mask = np.zeros(len(self.pts_inf), dtype=bool)
                    valid_m = mapped_mw[
                        (mapped_mw >= 0) & (mapped_mw < len(self.pts_inf))
                    ]
                    mw_mask[valid_m] = True
                    self.exclude_mwall = True
                    self._apply_mwall_mask(mw_mask, edited=True)

            if not loaded_as_subpatch:
                if self.patch_mode in ("loaded", "template"):
                    self.clear_subpatch()
                self.custom_patch_tag = tpl_patch_tag

            had_enabled_template = any(
                c["source"] == "template" and c["enabled"] for c in self.cuts
            )
            if had_enabled_template or loaded_as_subpatch:
                self._cut_removed_since_flatten = True

            custom_cuts = (
                []
                if loaded_as_subpatch
                else [c for c in self.cuts if c["source"] == "custom"]
            )
            template_cuts: list[dict[str, Any]] = []
            for key, display_name, color in ordered_specs:
                fine_verts = np.asarray(fixed.get(key, []), dtype=np.int64)
                coarse_raw = self._project_unordered_cut_to_coarse(fine_verts)
                coarse_verts, waypoints, snap_mw = (
                    self._extract_ordered_coarse_spine_and_waypoints(coarse_raw)
                )
                fine_spine, waypoints_fine, _ = (
                    self._extract_ordered_fine_spine_and_waypoints(fine_verts)
                )
                template_cuts.append(
                    {
                        "id": f"template_{key}",
                        "name": display_name,
                        "color": color,
                        "enabled": True,
                        "source": "template",
                        "fine_indices": fine_verts,
                        "fine_path": fine_spine,
                        "_orig_fine_path": fine_spine.copy(),
                        "coarse_indices": coarse_verts,
                        "waypoints_coarse": waypoints,
                        "waypoints_fine": waypoints_fine,
                        "snap_to_mwall": snap_mw,
                    }
                )

            self.cuts = template_cuts + custom_cuts
            self.loaded_patch_name = None
            self._last_flatten_cache = None
            self._last_fullres_cache = None
        finally:
            self._suppress_undo = prev_sup

        return {
            "cuts": self.get_cuts_payload(),
            "mwall": self.get_mwall_payload(),
            "patch": self.get_patch_payload(),
            "template_patch_name": tpl_patch_tag or "",
        }

    def load_template_cuts(
        self, template_path: str | Path | None = None
    ) -> list[dict[str, Any]]:
        """Load cuts (or a regional sub-patch) from ``template_path`` or ``self.template_path``."""
        target_path = (
            str(resolve_template_path(template_path, templates_dir=self._templates_dir))
            if template_path is not None
            else self.template_path
        )
        tpl = load_json(target_path)
        if template_path is not None:
            self.template_path = target_path
        res = self._load_template_dict(tpl, fallback_name=Path(target_path).stem)
        return res["cuts"]

    def load_template_bytes(
        self, raw_bytes: bytes, label: str = "uploaded_template.json"
    ) -> dict[str, Any]:
        """Parse and load a template JSON file from raw uploaded bytes."""
        if not raw_bytes:
            raise ValueError("Uploaded template JSON is empty.")
        if len(raw_bytes) > _MAX_CUTS_JSON_BYTES:
            raise ValueError("Uploaded template JSON exceeds maximum allowed size.")
        try:
            tpl = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid template JSON: {exc}") from exc
        return self._load_template_dict(tpl, fallback_name=Path(label).stem)

    def _discover_patch_sources(
        self, extra_dirs: list[str | Path] | None = None
    ) -> dict[str, tuple[Path, str, str]]:
        """Return allowlisted ``{patch_id: (path, source_label, kind)}`` for this hemi."""
        sources: dict[str, tuple[Path, str, str]] = {}
        try:
            surf_dir = (self.subject_dir / "surf").resolve()
        except OSError:
            surf_dir = self.subject_dir / "surf"
        search_entries: list[tuple[str, Path]] = []
        seen_dirs: set[Path] = set()
        if extra_dirs:
            for d in extra_dirs:
                if d:
                    try:
                        p = Path(d).resolve()
                        if p.is_dir() and p not in seen_dirs:
                            tag = "surf" if p == surf_dir else "export"
                            search_entries.append((tag, p))
                            seen_dirs.add(p)
                    except OSError:
                        continue
        try:
            if surf_dir.is_dir() and surf_dir not in seen_dirs:
                search_entries.append(("surf", surf_dir))
                seen_dirs.add(surf_dir)
        except OSError:
            pass

        prefix = f"{self.hemi}."
        for tag, base_dir in search_entries:
            try:
                children = sorted(base_dir.iterdir(), key=lambda x: x.name.lower())
            except OSError:
                continue
            for p in children:
                name = p.name
                if not name.startswith(prefix):
                    continue
                if name.endswith(".flat.patch.3d"):
                    kind = "flat_patch"
                elif name.endswith(".patch.3d"):
                    kind = "patch"
                elif name.endswith("_cuts.json"):
                    kind = "cuts_json"
                else:
                    continue
                try:
                    if p.is_symlink():
                        resolved = p.resolve()
                        if not resolved.is_file():
                            continue
                    elif not p.is_file():
                        continue
                    st = p.stat()
                    if (
                        not stat.S_ISREG(st.st_mode)
                        or st.st_size > _MAX_PATCH_UPLOAD_BYTES
                    ):
                        continue
                except OSError:
                    continue
                pid = f"{tag}:{name}"
                if pid not in sources:
                    sources[pid] = (p, tag, kind)
        return sources

    def list_available_patches(
        self, extra_dirs: list[str | Path] | None = None
    ) -> list[dict[str, Any]]:
        """List allowlisted ``.patch.3d`` / ``_cuts.json`` files in export and surf dirs."""
        sources = self._discover_patch_sources(extra_dirs)
        kind_rank = {"patch": 0, "cuts_json": 1, "flat_patch": 2}
        items: list[dict[str, Any]] = []
        for pid, (path, source_tag, kind) in sources.items():
            try:
                st = path.stat()
            except OSError:
                continue
            items.append(
                {
                    "id": pid,
                    "name": path.name,
                    "source": source_tag,
                    "kind": kind,
                    "size_bytes": int(st.st_size),
                    "mtime": float(st.st_mtime),
                }
            )
        items.sort(
            key=lambda it: (
                kind_rank.get(it["kind"], 9),
                -it["mtime"],
                it["name"].lower(),
            )
        )
        return items

    def load_discovered_patch(
        self,
        patch_id: str,
        extra_dirs: list[str | Path] | None = None,
    ) -> dict[str, Any]:
        """Load an allowlisted patch discovered in ``export_dir`` or ``<subject>/surf``."""
        pid = str(patch_id or "").strip()
        sources = self._discover_patch_sources(extra_dirs)
        if pid not in sources:
            raise FileNotFoundError(
                f"Patch {pid!r} not found in available patches for {self.hemi}."
            )
        path, _, _ = sources[pid]
        return self.load_patch_file(path, label=path.name)

    def _extract_cuts_from_mask(
        self,
        cut_mask: np.ndarray,
        *,
        id_prefix: str = "patch_cut",
        name_prefix: str = "Patch Cut",
    ) -> list[dict[str, Any]]:
        """Decompose a boolean fine-mesh cut mask into editable geodesic cuts."""
        n_fine = len(self.pts_inf)
        min_comp_size = 2 if n_fine < 5000 else 4
        cut_verts = np.flatnonzero(cut_mask).astype(np.int64)
        if len(cut_verts) == 0:
            return []
        sub_csr = self.fine_csr[cut_verts][:, cut_verts]
        _, comp_labels = csgraph.connected_components(sub_csr, directed=False)
        comp_sizes = np.bincount(comp_labels)
        order = np.argsort(-comp_sizes)
        patch_cuts: list[dict[str, Any]] = []
        for cid in order.tolist():
            if int(comp_sizes[cid]) < min_comp_size:
                continue
            f_verts = cut_verts[comp_labels == cid]
            coarse_raw = self._project_unordered_cut_to_coarse(f_verts)
            if len(coarse_raw) < 2:
                continue
            coarse_verts, wps, snap_mw = (
                self._extract_ordered_coarse_spine_and_waypoints(coarse_raw)
            )
            f_spine, f_wps, _ = self._extract_ordered_fine_spine_and_waypoints(f_verts)
            k = len(patch_cuts)
            color = (
                TEMPLATE_CUT_SPECS[k][2]
                if k < len(TEMPLATE_CUT_SPECS)
                else CUSTOM_CUT_COLORS[k % len(CUSTOM_CUT_COLORS)]
            )
            patch_cuts.append(
                {
                    "id": f"{id_prefix}_{k + 1}",
                    "name": f"{name_prefix} {k + 1}",
                    "color": color,
                    "enabled": True,
                    "source": "patch",
                    "fine_indices": f_verts,
                    "fine_path": f_spine,
                    "_orig_fine_path": f_spine.copy(),
                    "coarse_indices": coarse_verts,
                    "waypoints_coarse": wps,
                    "waypoints_fine": f_wps,
                    "snap_to_mwall": snap_mw,
                }
            )
        return patch_cuts

    def _reset_mwall_to_default(self) -> None:
        if self._mwall_edited:
            default_mask = np.zeros(len(self.pts_inf), dtype=bool)
            if len(self._default_mwall) > 0:
                default_mask[self._default_mwall] = True
            self._apply_mwall_mask(default_mask, edited=False)

    def load_cuts_json_bytes(
        self, raw_bytes: bytes, label: str = "cuts.json"
    ) -> dict[str, Any]:
        """Load and strictly validate a saved GUI ``_cuts.json`` payload."""
        if len(raw_bytes) > _MAX_CUTS_JSON_BYTES:
            raise ValueError(
                f"Cuts JSON file too large ({len(raw_bytes)} bytes; "
                f"max {_MAX_CUTS_JSON_BYTES})."
            )
        try:
            saved = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid cuts JSON file: {exc}") from exc
        if not isinstance(saved, dict):
            raise ValueError("Cuts JSON root must be an object.")

        n_fine = len(self.pts_inf)
        if saved.get("n_fine_verts") != n_fine:
            raise ValueError(
                f"Cuts JSON vertex count ({saved.get('n_fine_verts')}) does not match "
                f"{self.hemi} surface ({n_fine})."
            )
        raw_cuts = saved.get("cuts")
        if not isinstance(raw_cuts, list):
            raise ValueError("Cuts JSON missing 'cuts' list.")

        clean_label = Path(str(label or "cuts.json")).name[:96]
        rollback_snap = self._snapshot_edit_state()
        prev_sup = self._suppress_undo
        self._suppress_undo = True
        try:
            # Apply saved medial wall & exclusion FIRST so cut projections/snapping match it
            if (
                saved.get("mwall_edited")
                and isinstance(saved.get("mwall_fine_indices"), list)
                and len(saved["mwall_fine_indices"]) > 0
            ):
                mw_idx = np.asarray(saved["mwall_fine_indices"], dtype=np.int64)
                valid_mw = mw_idx[(mw_idx >= 0) & (mw_idx < n_fine)]
                if len(valid_mw) > 0:
                    mw_mask = np.zeros(n_fine, dtype=bool)
                    mw_mask[valid_mw] = True
                    raw_mw_wps = saved.get("mwall_waypoints_fine")
                    mw_wps = (
                        [int(x) for x in raw_mw_wps[:256] if 0 <= int(x) < n_fine]
                        if isinstance(raw_mw_wps, list) and len(raw_mw_wps) >= 3
                        else None
                    )
                    self._apply_mwall_mask(mw_mask, waypoints_fine=mw_wps, edited=True)
            else:
                self._reset_mwall_to_default()

            if "mwall_excluded" in saved:
                self.exclude_mwall = bool(saved["mwall_excluded"])

            restored: list[dict[str, Any]] = []
            seen_ids: set[str] = set()
            max_custom_num = self._custom_cut_counter
            for idx_c, raw_c in enumerate(raw_cuts[:128]):
                if not isinstance(raw_c, dict):
                    continue
                raw_fi = raw_c.get("fine_indices", [])
                if not isinstance(raw_fi, list) or len(raw_fi) == 0:
                    continue
                try:
                    f_idx = np.asarray(raw_fi, dtype=np.int64)
                except (TypeError, ValueError):
                    continue
                if (
                    f_idx.ndim != 1
                    or len(f_idx) == 0
                    or np.any((f_idx < 0) | (f_idx >= n_fine))
                ):
                    continue
                coarse_raw = self._project_unordered_cut_to_coarse(f_idx)
                coarse_verts, wps, snap_mw = (
                    self._extract_ordered_coarse_spine_and_waypoints(coarse_raw)
                )
                raw_f_path = raw_c.get("fine_path")
                raw_f_wps = raw_c.get("waypoints_fine")
                use_saved_spine = False
                if (
                    isinstance(raw_f_path, list)
                    and 2 <= len(raw_f_path) <= n_fine
                    and isinstance(raw_f_wps, list)
                    and 2 <= len(raw_f_wps) <= 256
                ):
                    try:
                        f_spine_cand = np.asarray(raw_f_path, dtype=np.int64)
                        f_wps_cand = [int(x) for x in raw_f_wps]
                        if (
                            f_spine_cand.ndim == 1
                            and np.all((f_spine_cand >= 0) & (f_spine_cand < n_fine))
                            and all(0 <= w < n_fine for w in f_wps_cand)
                        ):
                            f_spine = f_spine_cand
                            f_wps = f_wps_cand
                            use_saved_spine = True
                    except (TypeError, ValueError):
                        use_saved_spine = False
                if not use_saved_spine:
                    f_spine, f_wps, _ = self._extract_ordered_fine_spine_and_waypoints(
                        f_idx
                    )
                if len(f_wps) >= 2:
                    wps = [int(self.fine_to_coarse_idx[int(fv)]) for fv in f_wps]

                raw_cid = str(raw_c.get("id") or f"saved_{idx_c + 1}").strip()[:64]
                cid = re.sub(r"[^A-Za-z0-9_.-]", "_", raw_cid) or f"saved_{idx_c + 1}"
                if cid in _RESERVED_CUT_IDS:
                    cid = f"saved_{cid}"
                base_cid = cid
                dup_i = 2
                while cid in seen_ids:
                    cid = f"{base_cid}_{dup_i}"
                    dup_i += 1
                seen_ids.add(cid)
                m_cust = _CUSTOM_CUT_ID_RE.match(cid)
                if m_cust:
                    max_custom_num = max(max_custom_num, int(m_cust.group(1)))

                cname = str(raw_c.get("name") or cid).strip()[:96] or cid
                raw_color = str(raw_c.get("color") or "").strip()
                color = (
                    raw_color
                    if _HEX_COLOR_RE.match(raw_color)
                    else CUSTOM_CUT_COLORS[idx_c % len(CUSTOM_CUT_COLORS)]
                )
                raw_src = str(raw_c.get("source") or "saved").strip()[:32]
                source = (
                    raw_src
                    if raw_src in ("template", "custom", "patch", "saved")
                    else "saved"
                )
                restored.append(
                    {
                        "id": cid,
                        "name": cname,
                        "color": color,
                        "enabled": bool(raw_c.get("enabled", True)),
                        "source": source,
                        "fine_indices": f_idx,
                        "fine_path": f_spine,
                        "coarse_indices": coarse_verts,
                        "waypoints_coarse": wps,
                        "waypoints_fine": f_wps,
                        "snap_to_mwall": bool(raw_c.get("snap_to_mwall", snap_mw)),
                    }
                )

            if not restored and len(raw_cuts) > 0:
                raise ValueError(
                    "Cuts JSON contained no valid cuts for this hemisphere."
                )

            # Restore saved sub-patch configuration if present
            saved_patch = saved.get("patch")
            self.clear_subpatch()
            if isinstance(saved_patch, dict) and saved_patch.get("is_subpatch"):
                p_mode = str(saved_patch.get("mode") or "full").strip().lower()
                p_apply_cuts = bool(saved_patch.get("apply_cuts", False))
                p_name = str(saved_patch.get("name") or "").strip()[:96] or None
                if (
                    p_mode == "preset"
                    and saved_patch.get("preset_id") in _VALID_PATCH_PRESET_IDS
                ):
                    rad = saved_patch.get("radius_mm")
                    rad_val = (
                        float(rad)
                        if isinstance(rad, (int, float)) and math.isfinite(float(rad))
                        else None
                    )
                    self.set_subpatch_preset(
                        str(saved_patch["preset_id"]),
                        radius_mm=rad_val,
                        apply_cuts=p_apply_cuts,
                    )
                elif p_mode == "radius" and (
                    saved_patch.get("seed_fine") is not None
                    or saved_patch.get("seed_coarse") is not None
                ):
                    rad = saved_patch.get("radius_mm", 55.0)
                    rad_val = (
                        float(rad)
                        if isinstance(rad, (int, float)) and math.isfinite(float(rad))
                        else 55.0
                    )
                    sf = saved_patch.get("seed_fine")
                    sc = saved_patch.get("seed_coarse")
                    self.set_subpatch_geodesic(
                        seed_fine=int(sf) if sf is not None else None,
                        seed_coarse=int(sc) if sc is not None else None,
                        radius_mm=rad_val,
                        preset_id=saved_patch.get("preset_id"),
                        name=p_name,
                        apply_cuts=p_apply_cuts,
                    )
                elif p_mode == "boundary" and (
                    isinstance(saved_patch.get("boundary_waypoints_fine"), list)
                    or isinstance(saved_patch.get("boundary_waypoints"), list)
                ):
                    bw_f = saved_patch.get("boundary_waypoints_fine")
                    bw_c = saved_patch.get("boundary_waypoints")
                    self.set_subpatch_boundary(
                        waypoints_fine=(
                            [int(x) for x in bw_f[:256]]
                            if isinstance(bw_f, list) and len(bw_f) >= 2
                            else None
                        ),
                        waypoints_coarse=(
                            [int(x) for x in bw_c[:256]]
                            if isinstance(bw_c, list) and len(bw_c) >= 2
                            else None
                        ),
                        fence_to_mwall=bool(saved_patch.get("fence_to_mwall", True)),
                        invert=bool(saved_patch.get("invert", False)),
                        apply_cuts=p_apply_cuts,
                        name=p_name,
                    )
                elif p_mode == "loaded" and isinstance(
                    saved_patch.get("fine_mask_b64"), str
                ):
                    try:
                        packed = base64.b64decode(
                            saved_patch["fine_mask_b64"].encode("ascii"),
                            validate=True,
                        )
                        raw_keep = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[
                            :n_fine
                        ].astype(bool)
                    except (ValueError, TypeError) as exc:
                        raise ValueError(
                            "Invalid loaded sub-patch mask in JSON."
                        ) from exc
                    if len(raw_keep) != n_fine or not np.any(raw_keep):
                        raise ValueError("Loaded sub-patch mask in JSON is empty.")
                    fine_m, coarse_m, border_c, border_f = (
                        self._finalize_subpatch_masks(raw_keep)
                    )
                    self.patch_mode = "loaded"
                    self.patch_preset_id = None
                    self.patch_name = p_name or "Loaded Regional Patch"
                    self.patch_seed_coarse = None
                    self.patch_seed_fine = None
                    self.patch_radius_mm = None
                    self.patch_boundary_waypoints = []
                    self.patch_boundary_waypoints_fine = []
                    self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
                    self.patch_boundary_path_fine = np.array([], dtype=np.int64)
                    self.apply_cuts_in_subpatch = p_apply_cuts
                    self.patch_fine_mask = fine_m
                    self.patch_coarse_mask = coarse_m
                    self.patch_border_coarse = border_c
                    self.patch_border_fine = border_f
                else:
                    self.apply_cuts_in_subpatch = p_apply_cuts
            elif isinstance(saved_patch, dict) and "apply_cuts" in saved_patch:
                self.apply_cuts_in_subpatch = bool(saved_patch["apply_cuts"])

            self._custom_cut_counter = max_custom_num
            self.cuts = restored
            self.loaded_patch_name = clean_label
            self._last_flatten_cache = None
            with self._read_lock:
                self._last_fullres_cache = None
            self._cut_removed_since_flatten = True
        except Exception:
            self._restore_edit_state(rollback_snap)
            raise
        finally:
            self._suppress_undo = prev_sup
        if not self._suppress_undo:
            self._undo_stack.append(rollback_snap)
            if len(self._undo_stack) > _MAX_UNDO_HISTORY:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
        return {
            "cuts": self.get_cuts_payload(),
            "mwall": self.get_mwall_payload(),
            "patch": self.get_patch_payload(),
            "cuts_source": "saved_json",
            "loaded_patch_name": clean_label,
        }

    def load_patch_bytes(
        self, raw_bytes: bytes, label: str = "uploaded.patch.3d"
    ) -> dict[str, Any]:
        """Parse a FreeSurfer ``.patch.3d`` binary buffer and load its cuts or sub-patch."""
        if len(raw_bytes) > _MAX_PATCH_UPLOAD_BYTES:
            raise ValueError(
                f"Patch file too large ({len(raw_bytes)} bytes; "
                f"max {_MAX_PATCH_UPLOAD_BYTES})."
            )
        clean_label = Path(str(label or "patch.3d")).name[:96]
        n_fine = len(self.pts_inf)
        _, orig_idx, _ = parse_patch_bytes(raw_bytes, max_vertices=n_fine)
        if len(orig_idx) == 0:
            raise ValueError("Patch file contains zero vertices.")
        if int(orig_idx.min()) < 0 or int(orig_idx.max()) >= n_fine:
            raise ValueError(
                f"Patch vertex indices [{int(orig_idx.min())}, {int(orig_idx.max())}] "
                f"are out of range for {self.hemi} surface ({n_fine} vertices). "
                "Check that the patch matches this subject and hemisphere."
            )
        if len(np.unique(orig_idx)) != len(orig_idx):
            raise ValueError("Patch file contains duplicate vertex indices.")

        keep_mask = np.zeros(n_fine, dtype=bool)
        keep_mask[orig_idx] = True

        def_mw_mask = np.zeros(n_fine, dtype=bool)
        if len(self._default_mwall) > 0:
            def_mw_mask[self._default_mwall] = True
        n_def_mw = int(np.sum(def_mw_mask))
        mw_kept = int(np.sum(keep_mask & def_mw_mask)) if n_def_mw > 0 else 0
        cortex_mask = ~def_mw_mask
        n_cortex = max(int(np.sum(cortex_mask)), 1)
        kept_cortex_frac = float(np.sum(keep_mask & cortex_mask)) / n_cortex

        rollback_snap = self._snapshot_edit_state()
        prev_sup = self._suppress_undo
        self._suppress_undo = True
        try:
            self._reset_mwall_to_default()

            if kept_cortex_frac < 0.65:
                # Regional / sub-patch file
                include_mw = n_def_mw > 0 and mw_kept > 0.2 * n_def_mw
                self.exclude_mwall = not include_mw
                fine_m, coarse_m, border_c, border_f = self._finalize_subpatch_masks(
                    keep_mask
                )
                self.cuts = []
                self.patch_mode = "loaded"
                self.patch_preset_id = None
                self.patch_name = clean_label
                self.patch_seed_coarse = None
                self.patch_seed_fine = None
                self.patch_radius_mm = None
                self.patch_boundary_waypoints = []
                self.patch_boundary_waypoints_fine = []
                self.patch_boundary_path_coarse = border_c.copy()
                self.patch_boundary_path_fine = border_f.copy()
                self.patch_fence_to_mwall = False
                self.patch_invert = False
                self.apply_cuts_in_subpatch = False
                self.patch_fine_mask = fine_m
                self.patch_coarse_mask = coarse_m
                self.patch_border_coarse = border_c
                self.patch_border_fine = border_f
                self.loaded_patch_name = clean_label
                self._last_flatten_cache = None
                with self._read_lock:
                    self._last_fullres_cache = None
                self._cut_removed_since_flatten = True
                result_payload = {
                    "cuts": self.get_cuts_payload(),
                    "mwall": self.get_mwall_payload(),
                    "patch": self.get_patch_payload(),
                    "cuts_source": "patch_subpatch",
                    "loaded_patch_name": clean_label,
                    "n_patch_vertices": int(len(orig_idx)),
                }
            else:
                # Full-hemisphere cut patch
                self.clear_subpatch()
                if n_def_mw > 0 and mw_kept > 0.85 * n_def_mw:
                    self.exclude_mwall = False
                    cut_mask = ~keep_mask
                else:
                    self.exclude_mwall = True
                    cut_mask = (~keep_mask) & (~self._mwall_mask)

                patch_cuts = self._extract_cuts_from_mask(
                    cut_mask, id_prefix="patch_cut", name_prefix="Patch Cut"
                )
                self.cuts = patch_cuts
                self.loaded_patch_name = clean_label
                self._last_flatten_cache = None
                with self._read_lock:
                    self._last_fullres_cache = None
                self._cut_removed_since_flatten = True
                result_payload = {
                    "cuts": self.get_cuts_payload(),
                    "mwall": self.get_mwall_payload(),
                    "patch": self.get_patch_payload(),
                    "cuts_source": "patch_file",
                    "loaded_patch_name": clean_label,
                    "n_patch_vertices": int(len(orig_idx)),
                }
        except Exception:
            self._restore_edit_state(rollback_snap)
            raise
        finally:
            self._suppress_undo = prev_sup
        if not self._suppress_undo:
            self._undo_stack.append(rollback_snap)
            if len(self._undo_stack) > _MAX_UNDO_HISTORY:
                self._undo_stack.pop(0)
            self._redo_stack.clear()
        return result_payload

    def load_patch_file(
        self, patch_path: str | Path, label: str | None = None
    ) -> dict[str, Any]:
        """Load an existing FreeSurfer ``.patch.3d`` or GUI ``_cuts.json`` file from disk."""
        p = Path(patch_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Patch file not found: {p.name}")
        st = p.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Patch path must be a regular file.")
        if st.st_size > _MAX_PATCH_UPLOAD_BYTES:
            raise ValueError(
                f"Patch file too large ({st.st_size} bytes; "
                f"max {_MAX_PATCH_UPLOAD_BYTES})."
            )
        raw_bytes = p.read_bytes()
        disp_label = label or p.name
        if p.name.lower().endswith(".json"):
            return self.load_cuts_json_bytes(raw_bytes, label=disp_label)
        return self.load_patch_bytes(raw_bytes, label=disp_label)

    def _candidate_cut_search_dirs(
        self, extra_dirs: list[str | Path] | None = None
    ) -> list[Path]:
        dirs: list[Path] = []
        if extra_dirs:
            for d in extra_dirs:
                if d:
                    try:
                        p = Path(d).resolve()
                        if p.is_dir() and p not in dirs:
                            dirs.append(p)
                    except OSError:
                        continue
        surf_dir = self.subject_dir / "surf"
        try:
            if surf_dir.is_dir() and surf_dir not in dirs:
                dirs.append(surf_dir)
        except OSError:
            pass
        return dirs

    def can_autoload_cuts(self, extra_dirs: list[str | Path] | None = None) -> bool:
        """Return True if saved cuts, template cuts, or an AutoFlatten patch exist."""
        if self._src_sphere is not None and self._trg_sphere is not None:
            return True
        for d in self._candidate_cut_search_dirs(extra_dirs):
            for name in (
                f"{self.hemi}.realtime_cuts.json",
                f"{self.hemi}.autoflatten_cuts.json",
                f"{self.hemi}.autoflatten.patch.3d",
            ):
                try:
                    if (d / name).is_file():
                        return True
                except OSError:
                    continue
        return False

    def load_default_cuts(
        self,
        extra_dirs: list[str | Path] | None = None,
        *,
        record_undo: bool = False,
    ) -> dict[str, Any]:
        """Start clean with AutoFlatten template cuts; fall back to existing patch/JSON only if sphere.reg is absent."""
        dirs = self._candidate_cut_search_dirs(extra_dirs)
        prev_sup = self._suppress_undo
        if not record_undo:
            self._suppress_undo = True
        try:
            # 1. Standard AutoFlatten 5 template cuts via sphere.reg (clean ephemeral start)
            if self._src_sphere is not None and self._trg_sphere is not None:
                return {
                    "cuts": self.load_template_cuts(),
                    "cuts_source": "template",
                }

            # 2. Fallback when sphere.reg is absent: existing {hemi}.autoflatten.patch.3d
            for d in dirs:
                ppath = d / f"{self.hemi}.autoflatten.patch.3d"
                if not ppath.is_file():
                    continue
                snap = self._snapshot_edit_state()
                try:
                    res = self.load_patch_file(ppath, label=ppath.name)
                except Exception:
                    self._restore_edit_state(snap)
                    continue
                if res.get("cuts"):
                    return {
                        "cuts": res["cuts"],
                        "cuts_source": "patch_file",
                    }
                self._restore_edit_state(snap)

            # 3. Final fallback: saved cuts JSON when neither sphere.reg nor patch exists
            for d in dirs:
                for jname in (
                    f"{self.hemi}.autoflatten_cuts.json",
                    f"{self.hemi}.realtime_cuts.json",
                ):
                    jpath = d / jname
                    if not jpath.is_file():
                        continue
                    snap = self._snapshot_edit_state()
                    try:
                        st = jpath.stat()
                        if (
                            not stat.S_ISREG(st.st_mode)
                            or st.st_size > _MAX_CUTS_JSON_BYTES
                        ):
                            continue
                        res = self.load_cuts_json_bytes(jpath.read_bytes(), label=jname)
                    except Exception:
                        self._restore_edit_state(snap)
                        continue
                    if res.get("cuts"):
                        return {
                            "cuts": res["cuts"],
                            "cuts_source": "saved_json",
                        }
                    self._restore_edit_state(snap)
        finally:
            self._suppress_undo = prev_sup

        raise RuntimeError(
            f"No sphere.reg template cuts, {self.hemi}.autoflatten.patch.3d, or saved "
            f"cuts available for {self.subject}."
        )

    def add_geodesic_cut(
        self,
        waypoints_coarse: list[int] | None = None,
        snap_to_mwall: bool = True,
        name: str | None = None,
        waypoints_fine: list[int] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """Route a new geodesic cut along the native fine mesh from fine or coarse waypoints."""
        (
            wp_clean,
            wp_fine_clean,
            fine_indices,
            coarse_indices,
            route_ms,
        ) = self._route_fine_waypoints(
            waypoints_coarse=waypoints_coarse,
            snap_to_mwall=snap_to_mwall,
            waypoints_fine=waypoints_fine,
        )

        self._push_undo_snapshot()
        self._custom_cut_counter += 1
        cut_id = f"custom_{self._custom_cut_counter}"
        cut_name = name or f"Custom Cut {self._custom_cut_counter}"
        color = CUSTOM_CUT_COLORS[
            (self._custom_cut_counter - 1) % len(CUSTOM_CUT_COLORS)
        ]

        cut_dict: dict[str, Any] = {
            "id": cut_id,
            "name": cut_name,
            "color": color,
            "enabled": True,
            "source": "custom",
            "fine_indices": fine_indices,
            "fine_path": fine_indices,
            "coarse_indices": coarse_indices,
            "waypoints_coarse": wp_clean,
            "waypoints_fine": wp_fine_clean,
            "snap_to_mwall": bool(snap_to_mwall),
        }
        self.cuts.append(cut_dict)
        self._last_flatten_cache = None
        if self.patch_coarse_mask is not None and not self.apply_cuts_in_subpatch:
            self.apply_cuts_in_subpatch = True
            self._cut_removed_since_flatten = True
        return cut_dict, route_ms

    def update_geodesic_cut(
        self,
        cut_id: str,
        waypoints_coarse: list[int] | None = None,
        snap_to_mwall: bool | None = None,
        name: str | None = None,
        waypoints_fine: list[int] | None = None,
    ) -> tuple[dict[str, Any], float]:
        """Update waypoints of an existing cut (or ``'mwall'``) and re-route its geodesic path."""
        if cut_id == "mwall":
            return self.update_medial_wall(
                waypoints_coarse=waypoints_coarse,
                waypoints_fine=waypoints_fine,
            )
        for cut in self.cuts:
            if cut["id"] == cut_id:
                snap = (
                    bool(cut.get("snap_to_mwall", False))
                    if snap_to_mwall is None
                    else bool(snap_to_mwall)
                )
                prev_cut_segs = self._split_path_at_waypoints(
                    cut.get("fine_path", cut["fine_indices"]),
                    cut.get("waypoints_fine", []),
                    closed=False,
                )
                (
                    wp_clean,
                    wp_fine_clean,
                    fine_indices,
                    coarse_indices,
                    route_ms,
                ) = self._route_fine_waypoints(
                    waypoints_coarse=waypoints_coarse,
                    snap_to_mwall=snap,
                    waypoints_fine=waypoints_fine,
                    prev_segments=prev_cut_segs,
                )
                self._push_undo_snapshot()
                cut["fine_indices"] = fine_indices
                cut["fine_path"] = fine_indices
                cut["coarse_indices"] = coarse_indices
                cut["waypoints_coarse"] = wp_clean
                cut["waypoints_fine"] = wp_fine_clean
                cut["snap_to_mwall"] = snap
                cut["edited"] = True
                self._last_flatten_cache = None
                if name is not None and str(name).strip():
                    cut["name"] = str(name).strip()
                if (
                    self.patch_coarse_mask is not None
                    and not self.apply_cuts_in_subpatch
                ):
                    self.apply_cuts_in_subpatch = True
                    self._cut_removed_since_flatten = True
                return cut, route_ms
        raise KeyError(f"Cut not found: {cut_id!r}")

    def toggle_cut(self, cut_id: str, enabled: bool) -> None:
        if cut_id == "mwall":
            self.set_medial_wall(bool(enabled))
            return
        for cut in self.cuts:
            if cut["id"] == cut_id:
                new_enabled = bool(enabled)
                if cut["enabled"] != new_enabled:
                    self._push_undo_snapshot()
                    self._last_flatten_cache = None
                if cut["enabled"] and not new_enabled:
                    self._cut_removed_since_flatten = True
                cut["enabled"] = new_enabled
                if (
                    new_enabled
                    and self.patch_coarse_mask is not None
                    and not self.apply_cuts_in_subpatch
                ):
                    self.apply_cuts_in_subpatch = True
                    self._cut_removed_since_flatten = True
                return
        raise KeyError(f"Cut not found: {cut_id!r}")

    def delete_cut(self, cut_id: str) -> None:
        for idx, cut in enumerate(self.cuts):
            if cut["id"] == cut_id:
                self._push_undo_snapshot()
                if cut["enabled"]:
                    self._last_flatten_cache = None
                    self._cut_removed_since_flatten = True
                self.cuts.pop(idx)
                return
        raise KeyError(f"Cut not found: {cut_id!r}")

    def clear_cuts(self) -> None:
        if not self.cuts:
            return
        self._push_undo_snapshot()
        if any(c["enabled"] for c in self.cuts):
            self._last_flatten_cache = None
            self._cut_removed_since_flatten = True
        self.cuts.clear()

    def clear_subpatch(self) -> dict[str, Any]:
        """Reset active patch selection back to the full cortical hemisphere."""
        was_subpatch = self.patch_coarse_mask is not None
        if was_subpatch:
            self._push_undo_snapshot()
        self.patch_mode = "full"
        self.patch_preset_id = "full"
        self.patch_name = "Full Hemisphere"
        self.custom_patch_tag = None
        self.patch_seed_coarse = None
        self.patch_seed_fine = None
        self.patch_radius_mm = None
        self.patch_boundary_waypoints = []
        self.patch_boundary_waypoints_fine = []
        self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
        self.patch_boundary_path_fine = np.array([], dtype=np.int64)
        self.patch_fence_to_mwall = True
        self.patch_invert = False
        self.patch_parcel_ids = []
        self.patch_parcellation_id = None
        self.patch_fine_mask = None
        self.patch_coarse_mask = None
        self.patch_border_coarse = np.array([], dtype=np.int64)
        self.patch_border_fine = np.array([], dtype=np.int64)
        if was_subpatch:
            self._last_flatten_cache = None
            self._cut_removed_since_flatten = True
        return self.get_patch_payload()

    def _finalize_subpatch_masks(
        self,
        raw_fine_keep: np.ndarray,
        seed_fine: int | None = None,
        seed_coarse: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Clean fine and coarse sub-patch masks into a single simply connected disk."""
        keep_fine = np.asarray(raw_fine_keep, dtype=bool)
        if self.exclude_mwall:
            keep_fine = keep_fine & (~self._mwall_mask)
        if not np.any(keep_fine):
            raise ValueError("Selected sub-patch contains no vertices.")

        # 1. Keep single face-connected component on fine mesh
        active_polys = self.cortex_polys if self.exclude_mwall else self.polys
        patch_faces_f = active_polys[np.all(keep_fine[active_polys], axis=1)]
        if len(patch_faces_f) == 0:
            raise ValueError("Selected sub-patch contains no triangles.")
        u_verts = np.unique(patch_faces_f)
        sub_csr_f = _build_surface_csr(self.pts_fid, patch_faces_f)[u_verts][:, u_verts]
        n_comp, labels = csgraph.connected_components(sub_csr_f, directed=False)
        if n_comp > 1:
            keep_cid = None
            if seed_fine is not None:
                pos = int(np.searchsorted(u_verts, seed_fine))
                if pos < len(u_verts) and int(u_verts[pos]) == int(seed_fine):
                    keep_cid = int(labels[pos])
            if keep_cid is None:
                counts = np.bincount(labels)
                keep_cid = int(np.argmax(counts))
            u_keep = u_verts[labels == keep_cid]
        else:
            u_keep = u_verts
        clean_fine = np.zeros(len(self.pts_fid), dtype=bool)
        clean_fine[u_keep] = True

        # 2. Fill enclosed internal pockets of ~clean_fine on closed full mesh
        out_v = np.flatnonzero(~clean_fine)
        if len(out_v) > 0:
            out_csr = self.fine_csr[out_v][:, out_v]
            n_out, out_labels = csgraph.connected_components(out_csr, directed=False)
            if n_out > 1:
                outside_cid = None
                if self.exclude_mwall and len(self.mwall) > 0:
                    for mw in self.mwall:
                        pos = int(np.searchsorted(out_v, mw))
                        if pos < len(out_v) and int(out_v[pos]) == int(mw):
                            outside_cid = int(out_labels[pos])
                            break
                if outside_cid is None:
                    outside_cid = int(np.argmax(np.bincount(out_labels)))
                pockets = out_v[out_labels != outside_cid]
                clean_fine[pockets] = True
        if self.exclude_mwall:
            clean_fine &= ~self._mwall_mask

        # 3. Project to coarse mesh and ensure single simply connected coarse patch
        coarse_keep = clean_fine[self.coarse_to_full_idx]
        if self.exclude_mwall:
            coarse_keep &= ~self._mwall_coarse_mask
        sub_faces_c = self.f_base[np.all(coarse_keep[self.f_base], axis=1)]
        if len(sub_faces_c) == 0:
            raise ValueError(
                "Selected sub-patch has zero triangles on the coarse mesh."
            )
        uc = np.unique(sub_faces_c)
        sub_csr_c = _build_surface_csr(self.v_base_fid, sub_faces_c)[uc][:, uc]
        nc_comp, c_labels = csgraph.connected_components(sub_csr_c, directed=False)
        if nc_comp > 1:
            keep_cid_c = None
            if seed_coarse is not None:
                pos = int(np.searchsorted(uc, seed_coarse))
                if pos < len(uc) and int(uc[pos]) == int(seed_coarse):
                    keep_cid_c = int(c_labels[pos])
            if keep_cid_c is None:
                keep_cid_c = int(np.argmax(np.bincount(c_labels)))
            uc_keep = uc[c_labels == keep_cid_c]
        else:
            uc_keep = uc
        clean_coarse = np.zeros(self.v_max, dtype=bool)
        clean_coarse[uc_keep] = True

        # Fill coarse enclosed pockets on the closed coarse sphere
        out_vc = np.flatnonzero(~clean_coarse)
        if len(out_vc) > 0:
            out_csr_c = self.coarse_csr[out_vc][:, out_vc]
            n_oc, oc_labels = csgraph.connected_components(out_csr_c, directed=False)
            if n_oc > 1:
                counts_oc = np.bincount(oc_labels)
                outside_oc = None
                if self.exclude_mwall and np.any(self._mwall_coarse_mask):
                    mw_v = np.flatnonzero(self._mwall_coarse_mask)
                    for mw in mw_v:
                        pos = int(np.searchsorted(out_vc, mw))
                        if pos < len(out_vc) and int(out_vc[pos]) == int(mw):
                            outside_oc = int(oc_labels[pos])
                            break
                if outside_oc is None:
                    outside_oc = int(np.argmax(counts_oc))
                pockets_c = out_vc[oc_labels != outside_oc]
                clean_coarse[pockets_c] = True
        if self.exclude_mwall:
            clean_coarse &= ~self._mwall_coarse_mask

        # 4. Coarse & fine boundary rings (vertices of patch touching excluded vertices)
        touches_out = np.any(~clean_coarse[self.f_base], axis=1) & np.any(
            clean_coarse[self.f_base], axis=1
        )
        b_cand = self.f_base[touches_out].ravel()
        border_coarse = np.unique(b_cand[clean_coarse[b_cand]]).astype(np.int64)

        touches_out_f = np.any(~clean_fine[self.polys], axis=1) & np.any(
            clean_fine[self.polys], axis=1
        )
        bf_cand = self.polys[touches_out_f].ravel()
        border_fine = np.unique(bf_cand[clean_fine[bf_cand]]).astype(np.int64)
        return clean_fine, clean_coarse, border_coarse, border_fine

    def set_subpatch_geodesic(
        self,
        seed_coarse: int | None = None,
        radius_mm: float = 55.0,
        preset_id: str | None = None,
        name: str | None = None,
        apply_cuts: bool | None = None,
        seed_fine: int | None = None,
    ) -> dict[str, Any]:
        """Select a regional cortical patch within geodesic ``radius_mm`` of a seed."""
        n_fine_total = len(self.pts_inf)
        raw_rad = float(radius_mm)
        if not math.isfinite(raw_rad):
            raise ValueError("radius_mm must be a finite number.")
        rad = float(np.clip(raw_rad, 15.0, 140.0))
        validated_preset_id: str | None = None
        if preset_id is not None and str(preset_id).strip() != "":
            cand_pid = str(preset_id).strip().lower()
            if cand_pid not in _VALID_PATCH_PRESET_IDS:
                raise ValueError(f"Unknown patch preset: {preset_id!r}")
            validated_preset_id = cand_pid
        if seed_fine is not None:
            seed_f = int(seed_fine)
            if seed_f < 0 or seed_f >= n_fine_total:
                raise ValueError(
                    f"Seed fine vertex {seed_f} out of bounds [0, {n_fine_total})."
                )
            seed_c = int(self.fine_to_coarse_idx[seed_f])
        else:
            if seed_coarse is None:
                raise ValueError(
                    "set_subpatch_geodesic requires seed_coarse or seed_fine."
                )
            seed_c = int(seed_coarse)
            if seed_c < 0 or seed_c >= self.v_max:
                raise ValueError(
                    f"Seed coarse vertex {seed_c} out of bounds [0, {self.v_max})."
                )
            seed_f = int(self.coarse_to_full_idx[seed_c])

        if (
            self.exclude_mwall
            and self._mwall_mask[seed_f]
            and self._mwall_border_tree is not None
        ):
            _, nn_mw = self._mwall_border_tree.query(self.pts_inf[seed_f])
            seed_f = int(self.mwall_border_fine[int(nn_mw)])
            seed_c = int(self.fine_to_coarse_idx[seed_f])

        if self.exclude_mwall:
            if self.cortex_fine_csr is None:
                self.cortex_fine_csr = _build_surface_csr(
                    self.pts_fid, self.cortex_polys
                )
            csr_graph = self.cortex_fine_csr
        else:
            csr_graph = self.fine_csr
        dists = csgraph.dijkstra(csr_graph, directed=False, indices=seed_f, limit=rad)
        raw_keep = np.isfinite(dists) & (dists <= rad)
        fine_mask, coarse_mask, border_coarse, border_fine = (
            self._finalize_subpatch_masks(
                raw_keep, seed_fine=seed_f, seed_coarse=seed_c
            )
        )

        self._push_undo_snapshot()
        self.patch_mode = "preset" if validated_preset_id else "radius"
        self.patch_preset_id = validated_preset_id
        clean_name = str(name).strip()[:128] if name else ""
        self.patch_name = clean_name or f"Geodesic Patch (r={rad:.0f} mm)"
        self.patch_seed_coarse = seed_c
        self.patch_seed_fine = seed_f
        self.patch_radius_mm = rad
        self.patch_boundary_waypoints = []
        self.patch_boundary_waypoints_fine = []
        self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
        self.patch_boundary_path_fine = np.array([], dtype=np.int64)
        self.patch_fence_to_mwall = True
        self.patch_invert = False
        self.patch_parcel_ids = []
        self.patch_parcellation_id = None
        self.custom_patch_tag = None
        if apply_cuts is not None:
            self.apply_cuts_in_subpatch = bool(apply_cuts)
        self.patch_fine_mask = fine_mask
        self.patch_coarse_mask = coarse_mask
        self.patch_border_coarse = border_coarse
        self.patch_border_fine = border_fine
        self._last_flatten_cache = None
        self._cut_removed_since_flatten = True
        return self.get_patch_payload()

    def set_subpatch_parcels(
        self,
        parcellation_id: str | None = None,
        parcel_ids: list[int] | None = None,
        parcel_names: list[str] | None = None,
        *,
        apply_cuts: bool | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """Build a regional sub-patch from the union of selected parcellation parcels."""
        pid = parcellation_id or self.active_parcellation_id
        if not pid:
            avail = self.list_parcellations()
            if not avail:
                raise FileNotFoundError(
                    f"No FreeSurfer parcellations (.annot) available for {self.subject} ({self.hemi})."
                )
            pid = avail[0]["id"]
        if pid not in self._parcellation_fine_cache:
            self.load_parcellation(pid, allow_file_path=False)
            pid = self.active_parcellation_id or pid

        fine_entry = self._parcellation_fine_cache[pid]
        labels_fine = np.asarray(fine_entry["labels_fine"], dtype=np.int32)
        parcels = fine_entry["parcels"]

        selected_ids: set[int] = set()
        if parcel_ids:
            for raw_id in parcel_ids:
                iv = int(raw_id)
                if 0 <= iv < len(parcels):
                    selected_ids.add(iv)
        if parcel_names:
            wanted_names = {
                str(nm).strip().lower() for nm in parcel_names if str(nm).strip()
            }
            for p_info in parcels:
                if str(p_info.get("name", "")).strip().lower() in wanted_names:
                    selected_ids.add(int(p_info["id"]))

        if not selected_ids:
            raise ValueError(
                "Select at least one cortical parcel to create a parcel-based patch."
            )

        sorted_ids = sorted(selected_ids)
        raw_keep = np.isin(labels_fine, np.asarray(sorted_ids, dtype=np.int32))
        if self.exclude_mwall:
            raw_keep = raw_keep & (~self._mwall_mask)

        # Bridge 1-vertex unlabeled seams between adjacent selected parcels
        # without absorbing vertices belonging to other named parcels.
        unknown_ids = {
            int(p_info["id"])
            for p_info in parcels
            if str(p_info.get("name", "")).strip().lower()
            in ("unknown", "corpuscallosum", "medial_wall", "???")
        }
        unlabeled = (labels_fine < 0) | np.isin(
            labels_fine, np.asarray(sorted(unknown_ids), dtype=np.int32)
        )
        if self.exclude_mwall:
            unlabeled &= ~self._mwall_mask
        cand_unlabeled = np.flatnonzero(unlabeled & (~raw_keep))
        if len(cand_unlabeled) > 0:
            indptr = self.fine_csr.indptr
            indices = self.fine_csr.indices
            for uv in cand_unlabeled:
                nbs = indices[indptr[uv] : indptr[uv + 1]]
                if int(np.sum(raw_keep[nbs])) >= 2:
                    raw_keep[uv] = True

        fine_mask, coarse_mask, border_coarse, border_fine = (
            self._finalize_subpatch_masks(raw_keep)
        )

        # Build concise display name from selected parcel names
        chosen_names = [
            str(parcels[i]["name"]) for i in sorted_ids if 0 <= i < len(parcels)
        ]
        clean_name = str(name).strip()[:128] if name else ""
        if not clean_name:
            if len(chosen_names) == 1:
                clean_name = chosen_names[0]
            elif len(chosen_names) <= 3:
                clean_name = " + ".join(chosen_names)
            else:
                clean_name = f"{chosen_names[0]} + {len(chosen_names) - 1} parcels"

        self._push_undo_snapshot()
        self.patch_mode = "parcels"
        self.patch_preset_id = None
        self.patch_name = clean_name
        self.custom_patch_tag = None
        self.patch_seed_coarse = None
        self.patch_seed_fine = None
        self.patch_radius_mm = None
        self.patch_boundary_waypoints = []
        self.patch_boundary_waypoints_fine = []
        self.patch_boundary_path_coarse = np.array([], dtype=np.int64)
        self.patch_boundary_path_fine = np.array([], dtype=np.int64)
        self.patch_fence_to_mwall = True
        self.patch_invert = False
        self.patch_parcel_ids = sorted_ids
        self.patch_parcellation_id = pid
        if apply_cuts is not None:
            self.apply_cuts_in_subpatch = bool(apply_cuts)
        self.patch_fine_mask = fine_mask
        self.patch_coarse_mask = coarse_mask
        self.patch_border_coarse = border_coarse
        self.patch_border_fine = border_fine
        self._last_flatten_cache = None
        self._cut_removed_since_flatten = True
        return self.get_patch_payload()

    def set_subpatch_preset(
        self,
        preset_id: str,
        radius_mm: float | None = None,
        apply_cuts: bool | None = None,
    ) -> dict[str, Any]:
        """Select an anatomical region preset (e.g. ``'atl'``) or ``'full'``."""
        pid = str(preset_id).lower()
        if pid == "full":
            if apply_cuts is not None:
                self.apply_cuts_in_subpatch = bool(apply_cuts)
            return self.clear_subpatch()

        preset = next((p for p in PATCH_PRESETS if p["id"] == pid), None)
        if preset is None:
            raise ValueError(f"Unknown patch preset: {preset_id!r}")

        rad = float(radius_mm if radius_mm is not None else preset["radius_mm"])
        is_lh = self.hemi.lower().startswith("l")
        if self._trg_sphere is not None and f"{self.hemi}_sphere" in preset:
            trg_norm = np.linalg.norm(self._trg_sphere, axis=1, keepdims=True)
            trg_u = self._trg_sphere / np.maximum(trg_norm, 1e-12)
            target_s = np.asarray(preset[f"{self.hemi}_sphere"], dtype=np.float64)
            target_s = target_s / max(float(np.linalg.norm(target_s)), 1e-12)
            dots = trg_u @ target_s
            if self.exclude_mwall:
                dots[self._mwall_mask] = -2.0
            seed_fine = int(np.argmax(dots))
        else:
            pial_key = "lh_pial" if is_lh else "rh_pial"
            target_p = np.asarray(preset[pial_key], dtype=np.float64)
            dists_euc, nn_f = self._full_fid_tree.query(target_p)
            _ = dists_euc
            seed_fine = int(nn_f)
            if self.exclude_mwall and self._mwall_mask[seed_fine]:
                cort_v = np.flatnonzero(~self._mwall_mask)
                seed_fine = int(
                    cort_v[
                        np.argmin(
                            np.linalg.norm(self.pts_fid[cort_v] - target_p, axis=1)
                        )
                    ]
                )

        seed_coarse = int(
            self._query_active_coarse_inf(self.pts_inf[seed_fine : seed_fine + 1])[0]
        )
        return self.set_subpatch_geodesic(
            seed_coarse=seed_coarse,
            seed_fine=seed_fine,
            radius_mm=rad,
            preset_id=pid,
            name=str(preset["name"]),
            apply_cuts=apply_cuts,
        )

    def set_subpatch_boundary(
        self,
        waypoints_coarse: list[int] | None = None,
        fence_to_mwall: bool = True,
        invert: bool = False,
        apply_cuts: bool | None = None,
        name: str | None = None,
        waypoints_fine: list[int] | None = None,
    ) -> dict[str, Any]:
        """Partition surface along a geodesic fence or closed loop from waypoints."""
        use_fence = bool(
            fence_to_mwall
            and len(self.mwall_border_fine) > 0
            and self._mwall_border_tree is not None
        )
        req = 2 if use_fence else 3
        n_fine_total = len(self.pts_inf)
        if waypoints_fine is not None and len(waypoints_fine) >= req:
            fine_waypoints = [int(f) for f in waypoints_fine]
            for fv in fine_waypoints:
                if fv < 0 or fv >= n_fine_total:
                    raise ValueError(
                        f"Boundary fine waypoint {fv} out of bounds [0, {n_fine_total})."
                    )
            wp_clean = [int(self.fine_to_coarse_idx[fv]) for fv in fine_waypoints]
        else:
            if waypoints_coarse is None or len(waypoints_coarse) < req:
                raise ValueError(
                    f"At least {req} waypoints are required for boundary patch."
                )
            wp_clean = [int(w) for w in waypoints_coarse]
            for w in wp_clean:
                if w < 0 or w >= self.v_max:
                    raise ValueError(
                        f"Boundary waypoint {w} out of bounds [0, {self.v_max})."
                    )
            fine_waypoints = [int(self.coarse_to_full_idx[w]) for w in wp_clean]
        if use_fence and self._mwall_border_tree is not None:
            _, nn0 = self._mwall_border_tree.query(self.pts_inf[fine_waypoints[0]])
            fine_waypoints[0] = int(self.mwall_border_fine[int(nn0)])
            _, c0 = self.coarse_inf_tree.query(
                self.pts_inf[fine_waypoints[0]] - self.inf_center
            )
            wp_clean[0] = int(c0)

            _, nn1 = self._mwall_border_tree.query(self.pts_inf[fine_waypoints[-1]])
            fine_waypoints[-1] = int(self.mwall_border_fine[int(nn1)])
            _, c1 = self.coarse_inf_tree.query(
                self.pts_inf[fine_waypoints[-1]] - self.inf_center
            )
            wp_clean[-1] = int(c1)

        route_pts = (
            fine_waypoints if use_fence else [*fine_waypoints, fine_waypoints[0]]
        )
        surf_polys = self.cortex_polys if self.exclude_mwall else self.polys
        fence_path: list[int] = []
        for src_v, dst_v in zip(route_pts[:-1], route_pts[1:]):
            seg = self._shortest_straight_path_inf(
                src_v, dst_v, coarse=False, avoid_mwall=self.exclude_mwall
            )
            if not seg:
                raise ValueError(
                    f"No boundary path found between fine vertices {src_v} and {dst_v}"
                )
            if not fence_path:
                fence_path.extend(seg)
            else:
                fence_path.extend(seg[1:])

        fence_arr = np.asarray(fence_path, dtype=np.int64)
        fence_mask = np.zeros(len(self.pts_fid), dtype=bool)
        fence_mask[fence_arr] = True

        rem_faces = surf_polys[~np.any(fence_mask[surf_polys], axis=1)]
        if len(rem_faces) == 0:
            raise ValueError("Boundary fence leaves no faces.")
        rem_verts = np.unique(rem_faces)
        rem_csr = _build_surface_csr(self.pts_fid, rem_faces)[rem_verts][:, rem_verts]
        n_comp, labels = csgraph.connected_components(rem_csr, directed=False)
        if n_comp < 2:
            raise ValueError(
                "Drawn boundary did not enclose an isolated region. Try closing the "
                "loop further or keeping 'Fence Ends to Medial Wall' checked."
            )

        counts = np.bincount(labels)
        order = np.argsort(counts)  # smallest -> largest
        sliver_thresh = max(25, int(0.002 * len(rem_verts)))
        primary = [int(cid) for cid in order if int(counts[cid]) >= sliver_thresh]
        if len(primary) >= 2:
            chosen_cid = int(primary[-1] if invert else primary[0])
        else:
            chosen_cid = int(order[-1] if invert else order[0])
        raw_keep = np.zeros(len(self.pts_fid), dtype=bool)
        raw_keep[rem_verts[labels == chosen_cid]] = True
        raw_keep[fence_arr] = True
        fine_mask, coarse_mask, border_coarse, border_fine = (
            self._finalize_subpatch_masks(raw_keep)
        )

        self._push_undo_snapshot()
        path_coarse = self._project_ordered_path_to_coarse(fence_arr)
        self.patch_mode = "boundary"
        self.patch_preset_id = None
        self.patch_name = name or "Drawn Boundary Patch"
        self.patch_seed_coarse = None
        self.patch_seed_fine = None
        self.patch_radius_mm = None
        self.patch_boundary_waypoints = wp_clean
        self.patch_boundary_waypoints_fine = list(fine_waypoints)
        self.patch_boundary_path_coarse = path_coarse
        self.patch_boundary_path_fine = fence_arr
        self.patch_fence_to_mwall = bool(fence_to_mwall)
        self.patch_invert = bool(invert)
        self.patch_parcel_ids = []
        self.patch_parcellation_id = None
        self.custom_patch_tag = None
        if apply_cuts is not None:
            self.apply_cuts_in_subpatch = bool(apply_cuts)
        self.patch_fine_mask = fine_mask
        self.patch_coarse_mask = coarse_mask
        self.patch_border_coarse = border_coarse
        self.patch_border_fine = border_fine
        self._last_flatten_cache = None
        self._cut_removed_since_flatten = True
        return self.get_patch_payload()

    def set_subpatch_options(self, apply_cuts: bool) -> dict[str, Any]:
        """Toggle whether enabled cuts apply inside an active sub-patch."""
        new_val = bool(apply_cuts)
        if self.apply_cuts_in_subpatch != new_val:
            self._push_undo_snapshot()
            self.apply_cuts_in_subpatch = new_val
            self._last_flatten_cache = None
            self._cut_removed_since_flatten = True
        return self.get_patch_payload()

    def _prepare_active_patch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exclude mwall/sub-patch/enabled cuts and form a topological disk."""
        excl_c = np.zeros(self.v_max, dtype=bool)
        if self.exclude_mwall and np.any(self._mwall_coarse_mask):
            excl_c |= self._mwall_coarse_mask
        if self.patch_coarse_mask is not None:
            excl_c |= ~self.patch_coarse_mask

        apply_cuts = self.patch_coarse_mask is None or self.apply_cuts_in_subpatch
        if apply_cuts:
            for cut in self.cuts:
                if cut["enabled"] and len(cut["coarse_indices"]) > 0:
                    excl_c[cut["coarse_indices"]] = True

        if not np.any(excl_c):
            raise TopologyError(
                "Closed hemisphere has no boundary to unfold: Medial Wall is included "
                "with Full Hemisphere and no active cuts. Re-enable Medial Wall exclusion, "
                "load/add a cut, or select a Patch Region."
            )

        # Fill holes & break T-junctions on the coarse base mesh
        excluded_set = set(np.flatnonzero(excl_c).tolist())
        holes = fill_holes_in_patch(self.f_base, excluded_set)
        if holes:
            excl_c[np.fromiter(holes, dtype=np.int64)] = True

        f_bad = (
            excl_c[self.f_base[:, 0]]
            | excl_c[self.f_base[:, 1]]
            | excl_c[self.f_base[:, 2]]
        )
        cand_faces = self.f_base[~f_bad]
        if len(cand_faces) == 0:
            raise TopologyError("All faces were excluded by cuts/sub-patch.")

        in_main = _largest_face_component_verts(cand_faces, self.v_max)
        face_active_bool = (
            (~f_bad)
            & in_main[self.f_base[:, 0]]
            & in_main[self.f_base[:, 1]]
            & in_main[self.f_base[:, 2]]
        )
        active_faces = self.f_base[face_active_bool]
        n_loops, loops = count_boundary_loops(active_faces)
        if n_loops > 1:
            loops_sorted = sorted(loops, key=len, reverse=True)
            max_puncture = max(16, int(0.02 * len(loops_sorted[0])))
            if all(len(hloop) <= max_puncture for hloop in loops_sorted[1:]):
                for hloop in loops_sorted[1:]:
                    excl_c[hloop] = True
                f_bad = (
                    excl_c[self.f_base[:, 0]]
                    | excl_c[self.f_base[:, 1]]
                    | excl_c[self.f_base[:, 2]]
                )
                cand_faces = self.f_base[~f_bad]
                if len(cand_faces) == 0:
                    raise TopologyError("All faces were excluded after hole fill.")
                in_main = _largest_face_component_verts(cand_faces, self.v_max)
                face_active_bool = (
                    (~f_bad)
                    & in_main[self.f_base[:, 0]]
                    & in_main[self.f_base[:, 1]]
                    & in_main[self.f_base[:, 2]]
                )
                active_faces = self.f_base[face_active_bool]
                n_loops, _ = count_boundary_loops(active_faces)

        active_verts = np.unique(active_faces)
        if len(active_verts) == 0 or len(active_faces) == 0:
            raise TopologyError("Active patch has no faces.")
        n_edges = int(len(igl.edges(active_faces.astype(np.int64))))
        chi = int(len(active_verts) - n_edges + len(active_faces))
        if n_loops != 1 or chi != 1:
            raise TopologyError(
                f"Active patch is not a single topological disk "
                f"(boundary loops={n_loops}, Euler χ={chi}). Connect internal "
                "cuts to the boundary or enable Medial Wall exclusion."
            )
        return face_active_bool, active_faces, active_verts

    def flatten_streaming(
        self,
        warm_start: bool = False,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Flatten the current cut configuration with RIGA and stream live UV frames."""
        t_all = time.perf_counter()
        timings: dict[str, Any] = {}

        # 1. Cut exclusion + topology cleanup
        t0 = time.perf_counter()
        _, active_faces, active_verts = self._prepare_active_patch()
        sub_to_base = active_verts.astype(np.int64)
        base_to_sub = np.full(self.v_max, -1, dtype=np.int32)
        base_to_sub[sub_to_base] = np.arange(len(sub_to_base), dtype=np.int32)
        f_sub = np.ascontiguousarray(base_to_sub[active_faces], dtype=np.int64)
        v_sub = np.ascontiguousarray(self.v_base_fid[sub_to_base], dtype=np.float64)
        v_ref = np.ascontiguousarray(self.v_base_inf[sub_to_base], dtype=np.float64)
        timings["cut_and_topology_ms"] = (time.perf_counter() - t0) * 1000.0

        # 2. Optional warm-start UV candidate (only when previous UV covers submesh)
        warm_uv_sub: np.ndarray | None = None
        if (
            warm_start
            and self.last_uv is not None
            and not self._cut_removed_since_flatten
            and self._last_sub_to_base is not None
        ):
            known_sub = np.isin(sub_to_base, self._last_sub_to_base)
            n_uncovered = int(np.sum(~known_sub))
            if n_uncovered == 0:
                warm_uv_sub = self.last_uv[sub_to_base].astype(np.float64).copy()
            elif n_uncovered <= 60 and len(sub_to_base) >= 0.85 * len(
                self._last_sub_to_base
            ):
                uv_cand = self.last_uv[sub_to_base].astype(np.float64).copy()
                if np.any(known_sub):
                    uv_cand[~known_sub] = uv_cand[known_sub].mean(axis=0)
                    e0 = f_sub[:, 0]
                    e1 = f_sub[:, 1]
                    e2 = f_sub[:, 2]
                    src_e = np.concatenate([e0, e1, e1, e2, e2, e0])
                    dst_e = np.concatenate([e1, e0, e2, e1, e0, e2])
                    unk_idx = np.flatnonzero(~known_sub)
                    deg = np.maximum(np.bincount(src_e, minlength=len(v_sub)), 1)
                    for _ in range(30):
                        sx = np.bincount(
                            src_e, weights=uv_cand[dst_e, 0], minlength=len(v_sub)
                        )
                        sy = np.bincount(
                            src_e, weights=uv_cand[dst_e, 1], minlength=len(v_sub)
                        )
                        uv_cand[unk_idx, 0] = sx[unk_idx] / deg[unk_idx]
                        uv_cand[unk_idx, 1] = sy[unk_idx] / deg[unk_idx]
                    cand_flips, _ = _compute_flip_stats(uv_cand, f_sub)
                    if cand_flips <= max(35, int(0.008 * len(f_sub))):
                        warm_uv_sub = uv_cand

        if should_cancel is not None and should_cancel():
            return {"cancelled": True}

        if on_event is not None:
            on_event(
                {
                    "type": "flatten_start",
                    "hemi": self.hemi,
                    "solver": self._backend.name,
                    "warm_start": warm_uv_sub is not None,
                    "active_faces": active_faces.astype(int).tolist(),
                    "n_active_verts": int(len(v_sub)),
                    "n_active_faces": int(len(f_sub)),
                }
            )

        # 3. Run active flattening backend
        t_solve = time.perf_counter()
        cfg = self._make_interactive_config(warm_start=warm_uv_sub is not None)
        solver_tag = self._backend.label.split()[0]

        _PHASE_LABELS = {
            "initial": ("Tutte Init", 0.05, 0.08),
            "coarse_init": ("Coarse Init", 0.08, 0.25),
            "warm_start": ("Warm Start", 0.10, 0.15),
            "nar": ("Unfold NAR", 0.10, 0.28),
            "epoch_1": ("Epoch 1", 0.28, 0.50),
            "epoch_2": ("Epoch 2", 0.50, 0.72),
            "epoch_3": ("Epoch 3", 0.72, 0.90),
            "final_nar": ("Final Unfold", 0.90, 0.95),
            "final_nar_polish": ("Final Polish", 0.94, 0.96),
            "smoothing": ("Spring Smooth", 0.95, 0.97),
            "spring_smoothing": ("Spring Smooth", 0.95, 0.97),
            "stage1a_coarse": ("Global Unfold", 0.10, 0.45),
            "stage1_global": ("Global Unfold", 0.10, 0.55),
            "stage1b_coarse": ("Coarse Polish", 0.45, 0.62),
            "stage2_prolong": ("Prolongation", 0.65, 0.68),
            "stage2_local": ("Local ARAP", 0.68, 0.74),
            "untangle": ("Untangle", 0.74, 0.76),
            "stage3_polish": ("Sobolev Polish", 0.76, 0.96),
            "final": ("Complete", 0.98, 1.0),
        }

        def _on_snapshot(
            uv_snap: np.ndarray, metadata: dict[str, Any] | None = None
        ) -> None:
            if on_event is None:
                return
            meta = metadata or {}
            phase_key = str(meta.get("phase", "stage3_polish"))
            if phase_key == "final":
                return
            base_label, p0, p1 = _PHASE_LABELS.get(phase_key, ("Solving", 0.2, 0.9))
            label = f"{solver_tag} {base_label}"
            it = int(meta.get("iteration", 0))
            raw_max = meta.get("max_iters")
            if raw_max is not None and int(raw_max) > 0:
                frac = min(1.0, max(0.0, it / int(raw_max))) if it > 0 else 0.0
            else:
                frac = min(1.0, it / (it + 40.0)) if it > 0 else 0.0
            if phase_key == "stage3_polish" and warm_uv_sub is not None:
                p0, p1 = 0.15, 0.96
            progress = p0 + (p1 - p0) * frac

            uv_sub_c = self._align_uv_to_lateral_view(
                np.asarray(uv_snap, dtype=np.float64), sub_to_base
            )
            uv_full = np.zeros((self.v_max, 2), dtype=np.float32)
            uv_full[sub_to_base] = uv_sub_c.astype(np.float32)
            n_flips = meta.get("n_flipped")
            if n_flips is None:
                n_flips = count_flipped_triangles_np(uv_sub_c, f_sub)
            phase_text = f"{label} (iter {it})" if it > 0 else label
            on_event(
                {
                    "type": "flatten_frame",
                    "hemi": self.hemi,
                    "phase": phase_text,
                    "progress": float(min(0.96, progress)),
                    "elapsed_ms": float((time.perf_counter() - t_all) * 1000.0),
                    "uv": np.round(uv_full, 3).tolist(),
                    "flips": int(n_flips),
                }
            )

        try:
            mesh_res = self._backend.flatten_mesh(
                v_sub,
                f_sub,
                config=cfg,
                ref_vertices=v_ref,
                uv_init=warm_uv_sub,
                snapshot_callback=_on_snapshot if on_event is not None else None,
                snapshot_min_interval_s=0.06,
                should_cancel=should_cancel,
            )
        except FlattenCancelledError:
            if on_event is not None:
                on_event({"type": "flatten_cancelled", "hemi": self.hemi})
            return {"cancelled": True}

        uv_out = mesh_res.uv
        solve_ms = (time.perf_counter() - t_solve) * 1000.0
        actual_warm = bool(mesh_res.used_warm_start)
        timings["solve_ms"] = float(round(solve_ms, 2))
        timings["cut_and_topology_ms"] = float(round(timings["cut_and_topology_ms"], 2))
        timings["warm_start"] = actual_warm
        timings["solver"] = self._backend.name

        uv_sub_final = self._align_uv_to_lateral_view(uv_out, sub_to_base)
        uv_full_final = np.zeros((self.v_max, 2), dtype=np.float32)
        uv_full_final[sub_to_base] = uv_sub_final.astype(np.float32)

        self.last_uv = uv_full_final.copy()
        self._last_sub_to_base = sub_to_base.copy()
        self._cut_removed_since_flatten = False

        flips_final, flipped_mask = _compute_flip_stats(uv_sub_final, f_sub)

        v_dist_full = np.zeros(self.v_max, dtype=np.float64)
        v_dist_active = np.asarray(mesh_res.vertex_distortion_pct, dtype=np.float64)
        if v_dist_active.size != len(v_sub):
            _, v_dist_active, _ = compute_kring_distortion(
                uv_sub_final, v_ref, f_sub, k=2
            )
        mean_pct_err = float(mesh_res.mean_pct_error)
        v_dist_full[sub_to_base] = v_dist_active

        hist_max = 60.0
        n_bins = 24
        hist_counts, hist_edges = np.histogram(
            np.clip(v_dist_active, 0.0, hist_max), bins=n_bins, range=(0.0, hist_max)
        )
        qc_stats = {
            "median_pct": float(round(float(np.median(v_dist_active)), 2))
            if len(v_dist_active) > 0
            else 0.0,
            "mean_pct": float(round(float(np.mean(v_dist_active)), 2))
            if len(v_dist_active) > 0
            else 0.0,
            "p90_pct": float(round(float(np.percentile(v_dist_active, 90)), 2))
            if len(v_dist_active) > 0
            else 0.0,
            "p95_pct": float(round(float(np.percentile(v_dist_active, 95)), 2))
            if len(v_dist_active) > 0
            else 0.0,
            "p99_pct": float(round(float(np.percentile(v_dist_active, 99)), 2))
            if len(v_dist_active) > 0
            else 0.0,
            "hist_counts": hist_counts.astype(int).tolist(),
            "hist_edges": np.round(hist_edges, 2).tolist(),
            "hist_max_pct": hist_max,
        }

        timings["total_ms"] = float(round((time.perf_counter() - t_all) * 1000.0, 2))
        timings["active_verts"] = int(len(v_sub))
        timings["active_faces"] = int(len(f_sub))

        done_payload = {
            "type": "flatten_done",
            "hemi": self.hemi,
            "solver": self._backend.name,
            "timings": timings,
            "uv": np.round(uv_full_final, 3).tolist(),
            "vertex_distortion_pct": np.round(v_dist_full, 2).tolist(),
            "flipped_mask": flipped_mask.astype(int).tolist(),
            "flips": int(flips_final),
            "mean_pct_err": float(round(mean_pct_err, 3)),
            "qc": qc_stats,
        }
        self._last_flatten_cache = {
            "active_faces": active_faces.astype(int).tolist(),
            "n_active_verts": int(len(v_sub)),
            "n_active_faces": int(len(f_sub)),
            "uv": done_payload["uv"],
            "vertex_distortion_pct": done_payload["vertex_distortion_pct"],
            "flipped_mask": done_payload["flipped_mask"],
            "flips": done_payload["flips"],
            "mean_pct_err": done_payload["mean_pct_err"],
            "qc": qc_stats,
            "timings": timings,
        }
        if on_event is not None:
            on_event(done_payload)
        return done_payload

    def _export_prefix(self, suffix: str | None = None) -> tuple[str, str]:
        """Return ``(prefix, clean_suffix)`` matching FreeSurfer/AutoFlatten naming."""
        clean_suffix = sanitize_export_suffix(suffix)
        if self.patch_coarse_mask is None:
            if self.custom_patch_tag:
                prefix = f"{self.hemi}.autoflatten.{self.custom_patch_tag}"
            else:
                prefix = f"{self.hemi}.autoflatten"
        else:
            if self.custom_patch_tag:
                patch_tag = self.custom_patch_tag
            elif (
                self.patch_preset_id
                and str(self.patch_preset_id).lower() in _VALID_PATCH_PRESET_IDS
            ):
                patch_tag = str(self.patch_preset_id).lower()
            else:
                patch_tag = (
                    re.sub(r"[^A-Za-z0-9_-]", "", str(self.patch_mode or "patch"))[:32]
                    or "patch"
                )
            prefix = f"{self.hemi}.autoflatten.{patch_tag}"
        if clean_suffix:
            prefix = f"{prefix}.{clean_suffix}"
        return prefix, clean_suffix

    def list_export_filenames(
        self,
        suffix: str | None = None,
        *,
        include_flatmap: bool = False,
        save_cuts_json: bool = False,
    ) -> list[str]:
        """Return basenames that an export call would write."""
        prefix, _ = self._export_prefix(suffix)
        names = [f"{prefix}.patch.3d"]
        if include_flatmap:
            names.append(f"{prefix}.flat.patch.3d")
            names.append(f"{prefix}.flat.metrics.tsv")
            names.append(f"{prefix}.flat.metrics.json")
        if save_cuts_json:
            names.append(f"{prefix}_cuts.json")
        return names

    def check_export_conflicts(
        self,
        out_dir: str,
        suffix: str | None = None,
        *,
        include_flatmap: bool = False,
        save_cuts_json: bool = False,
    ) -> list[str]:
        """Return list of target export basenames that already exist in ``out_dir``."""
        out_path = Path(out_dir).resolve()
        existing: list[str] = []
        for fname in self.list_export_filenames(
            suffix, include_flatmap=include_flatmap, save_cuts_json=save_cuts_json
        ):
            target = _safe_export_target(out_path, fname)
            if target.exists():
                existing.append(fname)
        return existing

    def export_fullres_flatmap(
        self,
        out_dir: str,
        fast: bool = False,
        suffix: str | None = None,
        save_cuts_json: bool = True,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Export native ``.patch.3d`` (+ optional cuts JSON) and flatten full-res atomically."""
        t_all = time.perf_counter()
        clean_suffix = sanitize_export_suffix(suffix)
        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        exp, staged_moves, staged_patch_path = self._stage_patch_and_cuts(
            out_dir, suffix=clean_suffix, save_cuts_json=save_cuts_json
        )
        patch_path = str(exp["patch_path"])
        flat_name = (
            Path(patch_path).name[: -len(".patch.3d")] + ".flat.patch.3d"
            if patch_path.endswith(".patch.3d")
            else Path(patch_path).name + ".flat.patch.3d"
        )
        flat_target = _safe_export_target(out_path, flat_name)
        flat_path = str(flat_target)
        tsv_target = _safe_export_target(
            out_path, flat_name[: -len(".patch.3d")] + ".metrics.tsv"
        )
        json_target = _safe_export_target(
            out_path, flat_name[: -len(".patch.3d")] + ".metrics.json"
        )

        # Keep track of all temp files to clean up on cancel/error
        temp_files: list[str] = [src for src, _ in staged_moves]

        fid_path = self.subject_dir / "surf" / f"{self.hemi}.fiducial"
        inf_path = self.subject_dir / "surf" / f"{self.hemi}.inflated"
        temp_fid_path: str | None = None
        if fid_path.is_file():
            base_surface_path = str(fid_path)
            recorded_surface_path: str | None = str(fid_path)
        else:
            tmp_surf_fd, temp_fid_path = tempfile.mkstemp(
                dir=str(out_path), prefix=".af_surf_", suffix=f".{self.hemi}.fiducial"
            )
            os.close(tmp_surf_fd)
            nib.freesurfer.write_geometry(
                temp_fid_path,
                np.asarray(self.pts_fid, dtype=np.float64),
                np.asarray(self.polys, dtype=np.int32),
            )
            base_surface_path = temp_fid_path
            recorded_surface_path = str(inf_path) if inf_path.is_file() else None

        preset_name = "fast" if fast else "default"

        _FULLRES_PHASES = {
            "initial": ("Full-Res Init", 0.05, 0.08),
            "coarse_init": ("Full-Res Coarse Init", 0.08, 0.25),
            "nar": ("Full-Res Unfold", 0.08, 0.26),
            "epoch_1": ("Full-Res Epoch 1", 0.26, 0.48),
            "epoch_2": ("Full-Res Epoch 2", 0.48, 0.70),
            "epoch_3": ("Full-Res Epoch 3", 0.70, 0.90),
            "final_nar": ("Full-Res Final Unfold", 0.90, 0.95),
            "final_nar_polish": ("Full-Res Polish", 0.94, 0.96),
            "smoothing": ("Full-Res Smoothing", 0.95, 0.97),
            "spring_smoothing": ("Full-Res Smoothing", 0.95, 0.97),
            "stage1a_coarse": ("Full-Res Coarse Unfold", 0.08, 0.35),
            "stage1_global": ("Full-Res Global Unfold", 0.08, 0.45),
            "stage1b_coarse": ("Full-Res Coarse Polish", 0.35, 0.50),
            "stage2_prolong": ("Full-Res Prolongation", 0.52, 0.56),
            "stage2_local": ("Full-Res Local ARAP", 0.56, 0.64),
            "untangle": ("Full-Res Untangle", 0.64, 0.68),
            "stage3_polish": ("Full-Res Sobolev Polish", 0.68, 0.96),
            "final": ("Full-Res Saving", 0.98, 1.0),
        }

        def _on_fullres_snap(
            uv_snap: np.ndarray, metadata: dict[str, Any] | None = None
        ) -> None:
            if on_event is None:
                return
            meta = metadata or {}
            phase_key = str(meta.get("phase", "stage3_polish"))
            label, p0, p1 = _FULLRES_PHASES.get(
                phase_key, ("Full-Res Flattening", 0.2, 0.9)
            )
            it = int(meta.get("iteration", 0))
            raw_max = meta.get("max_iters")
            if raw_max is not None and int(raw_max) > 0:
                max_it = int(raw_max)
                frac = min(1.0, max(0.0, it / max_it)) if it > 0 else 0.0
                phase_text = (
                    f"{label} ({it}/{max_it})" if it > 0 and max_it > 1 else label
                )
            else:
                frac = min(1.0, it / (it + 40.0)) if it > 0 else 0.0
                phase_text = f"{label} (iter {it})" if it > 0 else label
            progress = p0 + (p1 - p0) * frac
            on_event(
                {
                    "type": "fullres_progress",
                    "hemi": self.hemi,
                    "phase": phase_text,
                    "progress": float(min(0.98, progress)),
                    "elapsed_ms": float((time.perf_counter() - t_all) * 1000.0),
                    "flips": int(meta["n_flipped"])
                    if meta.get("n_flipped") is not None
                    else None,
                }
            )

        tmp_flat_fd, tmp_flat_name = tempfile.mkstemp(
            dir=str(out_path),
            prefix=f".af_tmp_{self.hemi}_",
            suffix=".flat.patch.3d",
        )
        os.close(tmp_flat_fd)
        temp_files.append(tmp_flat_name)
        tmp_log = f"{tmp_flat_name}.log"
        temp_files.append(tmp_log)

        def _cleanup_temps() -> None:
            for tp in temp_files:
                try:
                    if os.path.exists(tp):
                        os.unlink(tp)
                except OSError:
                    pass

        try:
            patch_vertices, orig_idx, is_border = read_patch(staged_patch_path)
            patch_faces = extract_patch_faces(self.polys, orig_idx)
            patch_vertices_clean, patch_faces_clean, used_after_clean = (
                remove_small_components(
                    patch_vertices.astype(np.float64),
                    patch_faces,
                    max_small_component_size=20,
                    warn_medium_threshold=100,
                )
            )
            orig_idx = orig_idx[used_after_clean]
            v_fid_clean, f_clean, _ = remove_isolated_vertices(
                self.pts_fid[orig_idx].astype(np.float64), patch_faces_clean
            )

            if on_event is not None:
                on_event(
                    {
                        "type": "fullres_start",
                        "hemi": self.hemi,
                        "patch_path": patch_path,
                        "flat_path": flat_path,
                        "n_flat_verts": int(len(v_fid_clean)),
                        "n_flat_faces": int(len(f_clean)),
                    }
                )

            try:
                flat_res = self._backend.flatten(
                    staged_patch_path,
                    base_surface_path,
                    tmp_flat_name,
                    preset=preset_name,
                    verbose=False,
                    overwrite=True,
                    save_metrics=False,
                    subject=self.subject,
                    snapshot_callback=_on_fullres_snap
                    if on_event is not None
                    else None,
                    snapshot_min_interval_s=0.2,
                    should_cancel=should_cancel,
                )
            except FlattenCancelledError:
                _cleanup_temps()
                return {"cancelled": True}

            elapsed_s = time.perf_counter() - t_all
            mres = compute_flatmap_metrics(
                tmp_flat_name,
                base_surface_path,
                solver_metrics={
                    k: flat_res.metrics[k]
                    for k in (
                        "solver_distance_error",
                        "log_distance_error",
                        "flipped_init",
                        "distance_optimal_scale",
                    )
                    if k in flat_res.metrics
                }
                or None,
                return_arrays=True,
            )

            # Stage sidecars alongside tmp_flat_name before atomic commit
            tmp_tsv, tmp_json = write_metrics_sidecars(
                tmp_flat_name,
                metrics=flat_res.metrics or mres["metrics"],
                qc_status=mres["qc_status"],
                qc_checks=mres["qc_checks"],
                backend=self._backend.name,
                backend_label=self._backend.label,
                preset=preset_name,
                config_dict=flat_res.config.to_dict(),
                subject=self.subject,
                hemi=self.hemi,
                elapsed_seconds=elapsed_s,
                files={
                    "patch_path": patch_path,
                    "surface_path": recorded_surface_path,
                    "flat_patch_path": flat_path,
                },
            )
            temp_files.extend([tmp_tsv, tmp_json])

            # Commit ALL staged outputs together atomically only after full success
            all_moves = [
                *staged_moves,
                (tmp_flat_name, flat_path),
                (tmp_tsv, str(tsv_target)),
                (tmp_json, str(json_target)),
            ]
            if os.path.exists(tmp_log):
                all_moves.append((tmp_log, f"{flat_path}.log"))

            for tmp_p, dst_p in all_moves:
                _apply_export_permissions(tmp_p, dst_p)
                os.replace(tmp_p, dst_p)
        except Exception:
            _cleanup_temps()
            raise
        finally:
            if temp_fid_path is not None and os.path.exists(temp_fid_path):
                os.unlink(temp_fid_path)

        arr = mres["arrays"]
        uv_full = arr["xy"]
        f_clean = arr["patch_faces"]
        orig_idx_clean = arr["orig_indices"]
        v_dist_full = arr["abs_dist"]
        n_flips_final = int(mres["metrics"]["n_flipped"])
        mean_pct_err = float(
            flat_res.metrics.get("solver_distance_error")
            or mres["metrics"].get("mean_abs_distortion")
            or 0.0
        )
        tsv_sidecar = str(tsv_target)
        json_sidecar = str(json_target)

        hist_max = 60.0
        n_bins = 24
        clipped = np.clip(v_dist_full, 0.0, hist_max)
        hist_counts, hist_edges = np.histogram(
            clipped, bins=n_bins, range=(0.0, hist_max)
        )
        qc_stats = {
            "median_pct": float(round(float(np.median(v_dist_full)), 2))
            if len(v_dist_full) > 0
            else 0.0,
            "mean_pct": float(round(float(np.mean(v_dist_full)), 2))
            if len(v_dist_full) > 0
            else 0.0,
            "p90_pct": float(round(float(np.percentile(v_dist_full, 90)), 2))
            if len(v_dist_full) > 0
            else 0.0,
            "p95_pct": float(round(float(np.percentile(v_dist_full, 95)), 2))
            if len(v_dist_full) > 0
            else 0.0,
            "p99_pct": float(round(float(np.percentile(v_dist_full, 99)), 2))
            if len(v_dist_full) > 0
            else 0.0,
            "hist_counts": hist_counts.astype(int).tolist(),
            "hist_edges": np.round(hist_edges, 2).tolist(),
            "hist_max_pct": hist_max,
        }

        uv_disp = self._align_uv_to_lateral_view_fine(uv_full, orig_idx_clean)
        with self._read_lock:
            self._last_fullres_cache = {
                "uv": uv_disp.astype(np.float32),
                "faces": np.ascontiguousarray(f_clean, dtype=np.uint32),
                "orig_indices": np.ascontiguousarray(orig_idx_clean, dtype=np.uint32),
                "vertex_distortion_pct": v_dist_full.astype(np.float32),
                "flips": int(n_flips_final),
                "mean_pct_err": float(round(mean_pct_err, 3)),
                "qc": qc_stats,
                "flat_path": flat_path,
                "elapsed_s": float(round(elapsed_s, 2)),
            }

        return {
            **exp,
            "flat_path": flat_path,
            "flat_filename": flat_name,
            "n_flat_vertices": int(len(uv_full)),
            "n_flat_faces": int(len(f_clean)),
            "flips": int(n_flips_final),
            "mean_pct_err": float(round(mean_pct_err, 3)),
            "elapsed_s": float(round(elapsed_s, 2)),
            "solver": self._backend.name,
            "fast": bool(fast),
            "metrics_tsv_path": tsv_sidecar,
            "metrics_json_path": json_sidecar,
            "qc": qc_stats,
            "has_fullres_preview": True,
        }

    def _stage_patch_and_cuts(
        self,
        out_dir: str,
        suffix: str | None = None,
        save_cuts_json: bool = True,
    ) -> tuple[dict[str, Any], list[tuple[str, str]], str]:
        """Write patch (+ optional cuts JSON) to temp files and return move pairs."""
        prefix, clean_suffix = self._export_prefix(suffix)
        out_path = Path(out_dir).resolve()
        out_path.mkdir(parents=True, exist_ok=True)

        patch_name = f"{prefix}.patch.3d"
        patch_target = _safe_export_target(out_path, patch_name)
        patch_path = str(patch_target)
        cuts_json_name: str | None = f"{prefix}_cuts.json" if save_cuts_json else None
        cuts_json_path: str | None = (
            str(_safe_export_target(out_path, cuts_json_name))
            if cuts_json_name is not None
            else None
        )

        vertex_dict: dict[str, np.ndarray] = {}
        if self.exclude_mwall and len(self.mwall) > 0:
            vertex_dict["mwall"] = self.mwall
        if self.patch_fine_mask is not None:
            vertex_dict["subpatch_excluded"] = np.flatnonzero(
                ~self.patch_fine_mask
            ).astype(np.int64)
        if self.patch_coarse_mask is None or self.apply_cuts_in_subpatch:
            for idx_c, cut in enumerate(self.cuts):
                if cut["enabled"] and len(cut["fine_indices"]) > 0:
                    cut_key = f"cut:{cut['id']}"
                    if cut_key in vertex_dict:
                        cut_key = f"cut:{cut['id']}:{idx_c}"
                    vertex_dict[cut_key] = np.asarray(
                        cut["fine_indices"], dtype=np.int64
                    )

        excluded = set()
        for verts in vertex_dict.values():
            excluded.update(int(v) for v in verts)
        holes = fill_holes_in_patch(self.polys, excluded)
        if holes:
            vertex_dict["_hole_fill"] = np.array(sorted(holes), dtype=np.int64)
            excluded.update(int(v) for v in holes)

        excl_f_mask = np.zeros(len(self.pts_inf), dtype=bool)
        if excluded:
            excl_f_mask[np.fromiter(excluded, dtype=np.int64)] = True
        rem_f_mask = ~(
            excl_f_mask[self.polys[:, 0]]
            | excl_f_mask[self.polys[:, 1]]
            | excl_f_mask[self.polys[:, 2]]
        )
        rem_f_faces = self.polys[rem_f_mask]
        if len(rem_f_faces) > 0:
            main_f_mask = _largest_face_component_verts(rem_f_faces, len(self.pts_inf))
            used_f = np.zeros(len(self.pts_inf), dtype=bool)
            used_f[np.unique(rem_f_faces)] = True
            trim_f = used_f & (~main_f_mask)
            if np.any(trim_f):
                vertex_dict["_disconnected_trim"] = np.flatnonzero(trim_f).astype(
                    np.int64
                )

        staged_moves: list[tuple[str, str]] = []
        tmp_patch_fd, tmp_patch_name = tempfile.mkstemp(
            dir=str(out_path), prefix=f".af_tmp_{self.hemi}_", suffix=".patch.3d"
        )
        os.close(tmp_patch_fd)
        try:
            _, patch_vertices = create_patch_file(
                tmp_patch_name, self.pts_inf, self.polys, vertex_dict
            )
            staged_moves.append((tmp_patch_name, patch_path))
        except Exception:
            if os.path.exists(tmp_patch_name):
                os.unlink(tmp_patch_name)
            raise

        if save_cuts_json and cuts_json_path is not None:
            patch_payload = self.get_patch_payload()
            strip_keys = {"coarse_mask", "border_coarse", "border_fine"}
            if self.patch_mode != "loaded":
                strip_keys.add("fine_mask_b64")
            cuts_export = {
                "subject": self.subject,
                "hemi": self.hemi,
                "n_fine_verts": int(len(self.pts_inf)),
                "n_coarse_verts": int(self.v_max),
                "n_coarse_faces": int(self.f_max),
                "mwall_excluded": bool(self.exclude_mwall),
                "mwall_edited": bool(self._mwall_edited),
                **(
                    {
                        "mwall_fine_indices": self.mwall.astype(int).tolist(),
                        "mwall_waypoints_fine": [
                            int(x) for x in self.mwall_waypoints_fine
                        ],
                    }
                    if self._mwall_edited
                    else {}
                ),
                "patch": {
                    k: v for k, v in patch_payload.items() if k not in strip_keys
                },
                "cuts": [
                    {
                        **self._serialize_cut(c),
                        "fine_indices": [int(x) for x in c["fine_indices"]],
                    }
                    for c in self.cuts
                ],
            }
            tmp_json_fd, tmp_json_name = tempfile.mkstemp(
                dir=str(out_path), prefix=f".af_tmp_{self.hemi}_", suffix=".json"
            )
            os.close(tmp_json_fd)
            try:
                save_json(tmp_json_name, cuts_export, indent=2)
                staged_moves.append((tmp_json_name, cuts_json_path))
            except Exception:
                for tp in (tmp_patch_name, tmp_json_name):
                    if os.path.exists(tp):
                        os.unlink(tp)
                raise

        result = {
            "patch_path": patch_path,
            "patch_filename": patch_name,
            "cuts_json_path": cuts_json_path,
            "cuts_json_filename": cuts_json_name,
            "export_suffix": clean_suffix,
            "n_patch_vertices": int(len(patch_vertices)),
        }
        return result, staged_moves, tmp_patch_name

    def export_patch_and_cuts(
        self,
        out_dir: str,
        suffix: str | None = None,
        save_cuts_json: bool = True,
    ) -> dict[str, Any]:
        """Export native-resolution FreeSurfer ``.patch.3d`` and optional cuts JSON."""
        result, staged_moves, _ = self._stage_patch_and_cuts(
            out_dir, suffix=suffix, save_cuts_json=save_cuts_json
        )
        try:
            for tmp_p, dst_p in staged_moves:
                _apply_export_permissions(tmp_p, dst_p)
                os.replace(tmp_p, dst_p)
        except Exception:
            for tmp_p, _ in staged_moves:
                if os.path.exists(tmp_p):
                    os.unlink(tmp_p)
            raise
        return result

    def _is_fsaverage_space(self) -> bool:
        """Return True if this engine's surface is already in ``fsaverage`` vertex space."""
        if self.subject.lower() == "fsaverage":
            return True
        if (
            self._src_sphere is not None
            and self._trg_sphere is not None
            and len(self._src_sphere) == len(self._trg_sphere)
            and len(self._src_sphere) == len(self.pts_inf)
            and bool(np.allclose(self._src_sphere, self._trg_sphere, atol=1e-4))
        ):
            return True
        return False

    def get_template_hemi_summary(self) -> dict[str, Any]:
        """Return a lightweight summary of this hemisphere's template-ready state."""
        is_subpatch = self.patch_fine_mask is not None
        active_cuts = (
            [c for c in self.cuts if c["enabled"] and len(c["fine_indices"]) > 0]
            if (not is_subpatch or self.apply_cuts_in_subpatch)
            else []
        )
        n_fine_total = int(len(self.pts_inf))
        if is_subpatch and self.patch_fine_mask is not None:
            keep_mask = self.patch_fine_mask.copy()
            if self.exclude_mwall:
                keep_mask &= ~self._mwall_mask
            n_patch_verts = int(np.sum(keep_mask))
        else:
            n_patch_verts = (
                int(n_fine_total - len(self.mwall))
                if self.exclude_mwall
                else n_fine_total
            )
        return {
            "hemi": self.hemi,
            "kind": "subpatch" if is_subpatch else "full",
            "patch_mode": self.patch_mode,
            "patch_label": self.patch_name,
            "n_cuts": len(active_cuts),
            "n_patch_verts": n_patch_verts,
            "n_total_verts": n_fine_total,
            "exclude_mwall": bool(self.exclude_mwall),
            "is_fsaverage": self._is_fsaverage_space(),
            "can_export_template": bool(
                self._is_fsaverage_space()
                or (self._src_sphere is not None and self._trg_sphere is not None)
            ),
        }

    def build_template_hemi_dict(self) -> tuple[dict[str, list[int]], dict[str, Any]]:
        """Build ``{hemi}_*`` template entries in ``fsaverage`` vertex space.

        When the loaded subject is ``fsaverage``, exports exact native vertex
        indices with zero resampling. When editing an individual participant,
        maps vertices back to ``fsaverage`` via ``sphere.reg``.
        """
        is_fsavg = self._is_fsaverage_space()
        if not is_fsavg and (self._src_sphere is None or self._trg_sphere is None):
            raise RuntimeError(
                f"Cannot export template from {self.subject} ({self.hemi}): "
                f"{self.hemi}.sphere.reg is required for both {self.subject} and fsaverage."
            )

        nearest_trg_on_fsavg: np.ndarray | None = None
        fsavg_tree: cKDTree | None = None
        n_fsavg = len(self.pts_inf)
        if not is_fsavg:
            assert self._src_sphere is not None and self._trg_sphere is not None
            n_fsavg = len(self._src_sphere)
            _, nearest_trg_on_fsavg = cKDTree(self._trg_sphere).query(
                self._src_sphere, k=1
            )
            fsavg_tree = cKDTree(self._src_sphere)

        def _to_fsavg(verts: np.ndarray) -> list[int]:
            arr = np.unique(np.asarray(verts, dtype=np.int64))
            if arr.size == 0:
                return []
            if is_fsavg:
                return arr.astype(int).tolist()
            assert self._src_sphere is not None and self._trg_sphere is not None
            mapped = map_label_surface(
                self._trg_sphere,
                self._src_sphere,
                arr,
                nearest_src=nearest_trg_on_fsavg,
                trg_tree=fsavg_tree,
            )
            return mapped.astype(int).tolist()

        prefix = f"{self.hemi}_"
        out: dict[str, list[int]] = {}
        is_subpatch = self.patch_fine_mask is not None

        if is_subpatch and self.patch_fine_mask is not None:
            keep_mask = self.patch_fine_mask.copy()
            if self.exclude_mwall:
                keep_mask &= ~self._mwall_mask
            if is_fsavg:
                excl_verts = np.flatnonzero(~keep_mask).astype(np.int64)
                out[f"{prefix}excluded"] = excl_verts.astype(int).tolist()
            else:
                keep_fsavg = _to_fsavg(np.flatnonzero(keep_mask))
                keep_fsavg_mask = np.zeros(n_fsavg, dtype=bool)
                if keep_fsavg:
                    keep_fsavg_mask[np.asarray(keep_fsavg, dtype=np.int64)] = True
                out[f"{prefix}excluded"] = (
                    np.flatnonzero(~keep_fsavg_mask).astype(int).tolist()
                )
        else:
            if self.exclude_mwall and len(self.mwall) > 0:
                out[f"{prefix}mwall"] = _to_fsavg(self.mwall)

        # Include enabled cuts (for full-hemisphere templates, or relaxation cuts in sub-patches)
        if not is_subpatch or self.apply_cuts_in_subpatch:
            used_keys: set[str] = {"mwall", "excluded"}
            for idx_c, cut in enumerate(self.cuts):
                if not cut["enabled"] or len(cut["fine_indices"]) == 0:
                    continue
                raw_id = str(cut.get("id", f"cut_{idx_c + 1}"))
                if raw_id.startswith("template_"):
                    base_k = raw_id[len("template_") :]
                else:
                    base_k = re.sub(
                        r"[^A-Za-z0-9_-]",
                        "_",
                        str(cut.get("name") or raw_id).strip().lower(),
                    ).strip("_")
                    if not base_k or base_k in used_keys or base_k.startswith("_"):
                        base_k = re.sub(r"[^A-Za-z0-9_-]", "_", raw_id)
                k_final = base_k
                n_dup = 2
                while k_final in used_keys or k_final.startswith("_"):
                    k_final = f"{base_k}_{n_dup}"
                    n_dup += 1
                used_keys.add(k_final)
                verts_fsavg = _to_fsavg(np.asarray(cut["fine_indices"], dtype=np.int64))
                if verts_fsavg:
                    out[f"{prefix}{k_final}"] = verts_fsavg

        summary = {
            **self.get_template_hemi_summary(),
            "mapped_to_fsaverage": not is_fsavg,
            "keys": sorted(out.keys()),
        }
        return out, summary
