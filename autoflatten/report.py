"""Interactive HTML QC report generation for AutoFlatten.

This module computes comprehensive quality-control metrics for cortical surface
projection and flattening, decimates and compresses 3D/2D meshes into compact
binary payloads, and renders a self-contained, offline interactive HTML report.
"""

from __future__ import annotations

import base64
import html
import json
import os
import re
import time
import warnings
import zlib
from pathlib import Path
from typing import Any

import igl
import numpy as np
from scipy.sparse import csr_matrix

from autoflatten import __version__ as AUTOFLATTEN_VERSION
from autoflatten.backend import get_backend_metadata, normalize_backend_name
from autoflatten.io import (
    extract_patch_faces,
    find_base_surface,
    read_patch,
    read_surface,
)
from autoflatten.metrics import (
    compute_boundary_self_intersections as _compute_boundary_self_intersections,  # noqa: F401
    compute_flatmap_metrics,
    compute_jacobian_and_angle_metrics as _compute_jacobian_and_angle_metrics,  # noqa: F401
    compute_topology_metrics as _compute_topology_metrics,
    evaluate_qc_checks,
    read_metrics_sidecar,
)
from autoflatten.viz import load_curvature

# Default decimation target for interactive 3D/2D meshes (~4k vertices -> ~60-90 KB)
DEFAULT_TARGET_FACES = 8000


# =============================================================================
# Log Discovery & Parsing
# =============================================================================


def find_flatten_log(flat_patch_path: str) -> str | None:
    """Locate the flattening log file associated with a flat patch.

    Handles both pyflatten/RIGA naming (``<flat_patch>.log``) and FreeSurfer
    naming (``<stem>.log`` where ``.3d`` is replaced by ``.log``).
    """
    candidates = [
        flat_patch_path + ".log",
        os.path.splitext(flat_patch_path)[0] + ".log",
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def find_projection_log(
    patch_path: str | None = None,
    output_dir: str | None = None,
    hemi: str | None = None,
) -> str | None:
    """Locate the projection log file if present."""
    candidates = []
    if output_dir and hemi:
        candidates.append(
            os.path.join(output_dir, f"{hemi}.autoflatten.projection.log")
        )
    if patch_path:
        parent = os.path.dirname(os.path.abspath(patch_path))
        base = os.path.basename(patch_path)
        if base.startswith(("lh.", "rh.")):
            h = base[:2]
            candidates.append(os.path.join(parent, f"{h}.autoflatten.projection.log"))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return None


def parse_flatten_log(log_path: str | None) -> dict[str, Any]:
    """Parse flattening log from pyflatten, RIGA, or FreeSurfer backends.

    Parameters
    ----------
    log_path : str or None
        Path to the flattening log file.

    Returns
    -------
    dict
        Parsed metadata including ``backend``, ``distance_error``, ``flipped_init``,
        ``flipped_final``, ``elapsed_time``, ``params``, ``convergence_trace``,
        and ``excerpt``.
    """
    info: dict[str, Any] = {}
    if not log_path or not os.path.isfile(log_path):
        return info

    try:
        with open(log_path, "r", errors="replace") as f:
            content = f.read()
    except OSError as exc:
        warnings.warn(
            f"Could not read flattening log {log_path}: {exc}",
            UserWarning,
            stacklevel=2,
        )
        return info

    # Detect backend generically from unified log header ("Running <name> backend")
    backend_m = re.search(r"^\s*Running\s+(\S+)\s+backend\b", content, re.MULTILINE)
    if backend_m:
        info["backend"] = normalize_backend_name(backend_m.group(1))
    elif (
        "Running FreeSurfer mris_flatten backend" in content
        or "mris_flatten" in content
        or "MRISflatten" in content
        or "reading patch" in content.lower()
    ):
        info["backend"] = "freesurfer"

    # Extract key parameters
    params: dict[str, str] = {}
    kring_m = re.search(r"K-ring:\s*(\d+),\s*neighbors/ring:\s*(\S+)", content)
    if kring_m:
        params["k_ring"] = kring_m.group(1)
        params["neighbors_per_ring"] = kring_m.group(2)

    init_m = re.search(r"Init method:\s*(.+)", content)
    if init_m:
        params["init_method"] = init_m.group(1).strip()

    preset_m = re.search(r"Preset:\s*(.+)", content)
    if preset_m:
        params["preset"] = preset_m.group(1).strip()

    scale_m = re.search(r"Distance-optimal output scale:\s*x([\d.]+)", content)
    if scale_m:
        info["distance_optimal_scale"] = float(scale_m.group(1))
        params["output_scale"] = f"x{scale_m.group(1)}"

    if params:
        info["params"] = params

    # Subject / hemisphere from input patch line
    input_m = re.search(r"Input patch:\s*(.+)", content)
    if input_m:
        input_path = Path(input_m.group(1).strip())
        info["input_patch"] = str(input_path)
        if input_path.parent.name == "surf":
            info["subject"] = input_path.parent.parent.name
        else:
            info["subject"] = input_path.parent.name
        if input_path.name.startswith("lh."):
            info["hemisphere"] = "lh"
        elif input_path.name.startswith("rh."):
            info["hemisphere"] = "rh"

    base_m = re.search(r"Base surface:\s*(.+)", content)
    if base_m:
        info["base_surface"] = base_m.group(1).strip()

    # Final result block (pyflatten & RIGA)
    final_m = re.search(
        r"FINAL RESULT.*?"
        r"Flipped triangles:\s*(\d+)\s*->\s*(\d+)\s*\n"
        r"Mean % distance error:\s*([\d.]+)%",
        content,
        re.DOTALL,
    )
    if final_m:
        info["flipped_init"] = int(final_m.group(1))
        info["flipped_final"] = int(final_m.group(2))
        info["distance_error"] = float(final_m.group(3))

    elapsed_m = re.search(r"Total elapsed time:\s*(.+)", content)
    if elapsed_m:
        info["elapsed_time"] = elapsed_m.group(1).strip()

    # Extract lightweight convergence trace (pyflatten iteration table rows)
    trace: list[dict[str, Any]] = []
    iter_pattern = re.compile(
        r"^\s*(\d+)\s+\d+(?:\s+[\d.eE+-]+){4,5}\s+(\d+)\s+([\d.]+)%\s*$"
    )
    step_idx = 0
    for line in content.splitlines():
        m = iter_pattern.match(line)
        if m:
            step_idx += 1
            trace.append(
                {
                    "step": step_idx,
                    "iter": int(m.group(1)),
                    "flipped": int(m.group(2)),
                    "pct_err": float(m.group(3)),
                }
            )
    if trace:
        # Downsample trace to at most 80 points to keep HTML tiny
        if len(trace) > 80:
            indices = np.linspace(0, len(trace) - 1, 80, dtype=int)
            trace = [trace[i] for i in indices]
        info["convergence_trace"] = trace

    # Compact excerpt (head + tail, max ~60 lines)
    lines = content.splitlines()
    if len(lines) <= 65:
        info["excerpt"] = "\n".join(lines)
    else:
        head = lines[:25]
        tail = lines[-35:]
        omitted = len(lines) - len(head) - len(tail)
        info["excerpt"] = "\n".join(
            head + [f"... ({omitted} lines omitted) ..."] + tail
        )
    info["log_path"] = log_path

    return info


def parse_projection_log(log_path: str | None) -> dict[str, Any]:
    """Parse projection log file for cut counts, template info, and timing."""
    info: dict[str, Any] = {}
    if not log_path or not os.path.isfile(log_path):
        return info

    try:
        with open(log_path, "r", errors="replace") as f:
            content = f.read()
    except OSError:
        return info

    tmpl_m = re.search(r"Template file:\s*(.+)", content)
    if tmpl_m:
        info["template_file"] = Path(tmpl_m.group(1).strip()).name

    if "Geodesic refinement completed" in content:
        info["refine_geodesic"] = True
    elif "Skipped (continuity-only" in content:
        info["refine_geodesic"] = False

    elapsed_m = re.search(r"Total time:\s*([\d.]+)\s*seconds", content)
    if elapsed_m:
        info["elapsed_seconds"] = float(elapsed_m.group(1))

    # Extract final per-region cut counts from Continuity Fixing / Geodesic Refinement
    cuts: dict[str, int] = {}
    section = None
    for line in content.splitlines():
        stripped = line.strip()
        if stripped in ("Continuity Fixing", "Geodesic Refinement", "Hole Filling"):
            section = stripped
            continue
        if stripped in ("Patch Creation", "Patch File Creation", "RESULT"):
            section = None
            continue
        if section in ("Continuity Fixing", "Geodesic Refinement"):
            m = re.match(
                r"^([A-Za-z0-9_]+):\s*(?:\d+\s*->\s*)?(\d+)\s+vertices", stripped
            )
            if m:
                cuts[m.group(1)] = int(m.group(2))
        elif section == "Hole Filling":
            m = re.match(r"^Filled\s+(\d+)\s+hole boundary vertices", stripped)
            if m:
                cuts["_hole_fill"] = int(m.group(1))

    if cuts:
        info["cuts"] = cuts

    lines = content.splitlines()
    if len(lines) <= 55:
        info["excerpt"] = "\n".join(lines)
    else:
        omitted = len(lines) - 50
        info["excerpt"] = "\n".join(
            lines[:25] + [f"... ({omitted} lines omitted) ..."] + lines[-25:]
        )
    info["log_path"] = log_path
    return info


# =============================================================================
# Compact Binary Mesh Packing (Quantized + Zlib + Base64)
# =============================================================================


def _quantize_u16(arr: np.ndarray) -> tuple[bytes, list[float], list[float]]:
    """Quantize an (N, D) float array to little-endian uint16."""
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        d = arr.shape[1] if arr.ndim == 2 else 1
        return b"", [0.0] * d, [1.0] * d
    vmin = arr.min(axis=0)
    vmax = arr.max(axis=0)
    span = np.where((vmax - vmin) > 1e-12, vmax - vmin, 1.0)
    norm = np.clip((arr - vmin) / span, 0.0, 1.0)
    q = np.round(norm * 65535.0).astype("<u2")
    return (
        q.tobytes(),
        [float(x) for x in np.atleast_1d(vmin)],
        [float(x) for x in np.atleast_1d(vmax)],
    )


def _quantize_u8(
    arr: np.ndarray, vmin: float, vmax: float
) -> tuple[bytes, float, float]:
    """Quantize a 1D float array to uint8 within [vmin, vmax]."""
    arr = np.asarray(arr, dtype=np.float64)
    span = vmax - vmin if (vmax - vmin) > 1e-12 else 1.0
    norm = np.clip((arr - vmin) / span, 0.0, 1.0)
    q = np.round(norm * 255.0).astype(np.uint8)
    return q.tobytes(), float(vmin), float(vmax)


def _decimate_safe(
    vertices: np.ndarray, faces: np.ndarray, target_faces: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decimate mesh to ``target_faces`` using libigl, returning (V, F, birth_v)."""
    n_verts = len(vertices)
    n_faces = len(faces)
    if n_faces <= target_faces or n_faces < 4:
        return (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
            np.arange(n_verts, dtype=np.int64),
        )
    try:
        u, g, _, idx = igl.decimate(
            np.asfortranarray(vertices, dtype=np.float64),
            np.asfortranarray(faces, dtype=np.int32),
            int(target_faces),
        )
        u = np.asarray(u, dtype=np.float64)
        g = np.asarray(g, dtype=np.int32)
        idx = np.asarray(idx, dtype=np.int64)
        if len(u) > 0 and len(g) > 0 and len(idx) == len(u):
            return u, g, idx
    except Exception:
        pass
    return (
        np.asarray(vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int32),
        np.arange(n_verts, dtype=np.int64),
    )


def _subsample_loops(
    loops: list[np.ndarray], max_total_points: int = 2200
) -> list[np.ndarray]:
    """Subsample boundary loops gently so total vertices stay bounded."""
    total = sum(len(lp) for lp in loops)
    if total <= max_total_points or total == 0:
        return [np.asarray(lp, dtype=np.int64) for lp in loops if len(lp) >= 2]
    stride = max(1, int(np.ceil(total / max_total_points)))
    out = []
    for lp in loops:
        lp_arr = np.asarray(lp, dtype=np.int64)
        if len(lp_arr) >= 2:
            sub = lp_arr[::stride]
            if len(sub) >= 2:
                out.append(sub)
    return out


def _pack_blob(buffers: dict[str, bytes]) -> tuple[str, dict[str, list[int]]]:
    """Concatenate named byte buffers, zlib-compress once, and base64-encode."""
    offsets: dict[str, list[int]] = {}
    parts: list[bytes] = []
    pos = 0
    for key, data in buffers.items():
        # Align to 4-byte boundary so TypedArray views work directly in JS
        pad = (-pos) % 4
        if pad:
            parts.append(b"\x00" * pad)
            pos += pad
        offsets[key] = [pos, len(data)]
        parts.append(data)
        pos += len(data)
    raw = b"".join(parts)
    compressed = zlib.compress(raw, level=9)
    return base64.b64encode(compressed).decode("ascii"), offsets


def _encode_spatial_mesh(
    coords: np.ndarray, faces: np.ndarray
) -> tuple[bytes, bytes, np.ndarray, list[float], list[float], str]:
    """Spatially sort vertices & faces and apply planar delta encoding for compact zlib."""
    coords = np.asarray(coords, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    n_v, dim = coords.shape
    if n_v == 0:
        return b"", b"", np.empty(0, dtype=np.int64), [0.0] * dim, [1.0] * dim, "u16"

    vmin = coords.min(axis=0)
    vmax = coords.max(axis=0)
    span = np.where((vmax - vmin) > 1e-12, vmax - vmin, 1.0)
    q = np.round(np.clip((coords - vmin) / span, 0.0, 1.0) * 65535.0).astype(np.int32)

    # Spatial sort vertices for high locality (preserves vertex correspondence via order)
    if dim == 3:
        order = np.lexsort((q[:, 2], q[:, 1] >> 8, q[:, 0] >> 8))
    else:
        order = np.lexsort((q[:, 1], q[:, 0] >> 8))
    inv = np.empty(n_v, dtype=np.int64)
    inv[order] = np.arange(n_v, dtype=np.int64)
    qs = q[order]

    # Planar delta-encoded uint16 coordinates
    v_delta = np.concatenate(
        [np.diff(qs[:, d], prepend=0).astype("<u2") for d in range(dim)]
    )

    idx_dtype = "u16" if n_v <= 65535 else "u32"
    dt = "<u2" if idx_dtype == "u16" else "<u4"
    if len(faces) > 0:
        fs = inv[faces]
        # Cyclic rotation preserves winding while placing smallest vertex index first
        m_idx = np.argmin(fs, axis=1)
        fs_rot = np.empty_like(fs)
        for k in range(3):
            mask = m_idx == k
            fs_rot[mask] = np.roll(fs[mask], -k, axis=1)
        fs_rot = fs_rot[np.lexsort((fs_rot[:, 2], fs_rot[:, 1], fs_rot[:, 0]))]
        f0_d = np.diff(fs_rot[:, 0], prepend=0).astype(dt)
        f1_d = (fs_rot[:, 1] - fs_rot[:, 0]).astype(dt)
        f2_d = (fs_rot[:, 2] - fs_rot[:, 0]).astype(dt)
        f_bytes = np.concatenate([f0_d, f1_d, f2_d]).tobytes()
    else:
        f_bytes = b""

    return (
        v_delta.tobytes(),
        f_bytes,
        order,
        [float(x) for x in vmin],
        [float(x) for x in vmax],
        idx_dtype,
    )


def prepare_3d_mesh_payload(
    surface_vertices: np.ndarray,
    surface_faces: np.ndarray,
    orig_indices: np.ndarray,
    patch_boundary_loops: list[np.ndarray],
    curv: np.ndarray | None = None,
    target_faces: int = DEFAULT_TARGET_FACES,
) -> dict[str, Any]:
    """Build compact quantized+compressed payload for the interactive 3D viewer."""
    n_full = len(surface_vertices)
    removed_mask = np.ones(n_full, dtype=bool)
    if len(orig_indices) > 0:
        removed_mask[orig_indices] = False

    v_dec, f_dec, birth_v = _decimate_safe(
        surface_vertices, surface_faces, target_faces
    )
    n_v = len(v_dec)
    n_f = len(f_dec)

    v_bytes, f_bytes, order, vmin, vmax, idx_dtype = _encode_spatial_mesh(v_dec, f_dec)
    birth_v = birth_v[order]

    if curv is not None and len(curv) == n_full:
        curv_dec = np.asarray(curv[birth_v], dtype=np.float64)
        c_lim = max(0.25, float(np.percentile(np.abs(curv), 98)))
        curv_bytes, cmin, cmax = _quantize_u8(curv_dec, -c_lim, c_lim)
    else:
        curv_bytes = np.full(n_v, 128, dtype=np.uint8).tobytes()
        cmin, cmax = -1.0, 1.0

    cut_mask_dec = removed_mask[birth_v].astype(np.uint8)

    # Exact full-res 3D cut boundary loops (offset slightly along outward normal)
    sub_loops = _subsample_loops(patch_boundary_loops, max_total_points=2200)
    center = surface_vertices.mean(axis=0)
    loop_pts_list = []
    loop_lengths = []
    if sub_loops and len(orig_indices) > 0:
        try:
            full_normals = igl.per_vertex_normals(
                np.ascontiguousarray(surface_vertices, dtype=np.float64),
                np.ascontiguousarray(surface_faces, dtype=np.int64),
            )
            bad = ~np.all(np.isfinite(full_normals), axis=1)
            if np.any(bad):
                fallback = surface_vertices[bad] - center
                fn = np.linalg.norm(fallback, axis=1, keepdims=True)
                full_normals[bad] = fallback / np.maximum(fn, 1e-8)
        except Exception:
            diff = surface_vertices - center
            full_normals = diff / np.maximum(
                np.linalg.norm(diff, axis=1, keepdims=True), 1e-8
            )

        extent = float(np.linalg.norm(np.array(vmax) - np.array(vmin)))
        offset = max(0.25, 0.0025 * extent)
        for lp in sub_loops:
            full_ids = orig_indices[lp]
            pts = surface_vertices[full_ids] + offset * full_normals[full_ids]
            loop_pts_list.append(pts)
            loop_lengths.append(len(pts))

    if loop_pts_list:
        all_loop_pts = np.vstack(loop_pts_list)
        b_bytes, bmin, bmax = _quantize_u16(all_loop_pts)
    else:
        b_bytes, bmin, bmax = b"", vmin, vmax

    buffers = {
        "v": v_bytes,
        "f": f_bytes,
        "curv": curv_bytes,
        "cut": cut_mask_dec.tobytes(),
        "bnd": b_bytes,
    }
    blob_b64, offsets = _pack_blob(buffers)

    return {
        "n_verts": n_v,
        "n_faces": n_f,
        "idx_type": idx_dtype,
        "vmin": vmin,
        "vmax": vmax,
        "cmin": cmin,
        "cmax": cmax,
        "bmin": bmin,
        "bmax": bmax,
        "loop_lengths": loop_lengths,
        "offsets": offsets,
        "blob": blob_b64,
    }


def prepare_2d_mesh_payload(
    xy: np.ndarray,
    patch_faces: np.ndarray,
    orig_indices: np.ndarray,
    patch_boundary_loops: list[np.ndarray],
    signed_dist: np.ndarray,
    abs_dist: np.ndarray,
    vertex_area_log2: np.ndarray,
    vertex_angle_err: np.ndarray,
    flipped_mask: np.ndarray,
    curv: np.ndarray | None = None,
    surface_vertices_3d: np.ndarray | None = None,
    self_intersections: np.ndarray | None = None,
    target_faces: int = DEFAULT_TARGET_FACES,
    color_ranges: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Build compact quantized+compressed payload for the interactive 2D flatmap."""
    n_patch = len(xy)
    xy64 = np.asarray(xy, dtype=np.float64)
    v2d_3 = np.column_stack([xy64, np.zeros(n_patch, dtype=np.float64)])

    u_dec, f_dec, birth_v = _decimate_safe(v2d_3, patch_faces, target_faces)
    uv_dec = u_dec[:, :2]
    n_v = len(uv_dec)
    n_f = len(f_dec)

    uv_bytes, f_bytes, order, uv_min, uv_max, idx_dtype = _encode_spatial_mesh(
        uv_dec, f_dec
    )
    birth_v = birth_v[order]
    cr = color_ranges or {}

    # Curvature on patch vertices (use full-mesh symmetric range when provided)
    if curv is not None and len(orig_indices) > 0 and orig_indices.max() < len(curv):
        curv_dec = np.asarray(curv[orig_indices[birth_v]], dtype=np.float64)
        if "curv" in cr:
            cmin_in, cmax_in = cr["curv"]
        else:
            c_lim = max(0.25, float(np.percentile(np.abs(curv_dec), 98)))
            cmin_in, cmax_in = -c_lim, c_lim
        curv_bytes, cmin, cmax = _quantize_u8(curv_dec, cmin_in, cmax_in)
    else:
        curv_bytes = np.full(n_v, 128, dtype=np.uint8).tobytes()
        cmin, cmax = -1.0, 1.0

    # Signed metric distortion (exact same full-mesh symmetric range as full-res & histogram)
    s_dec = signed_dist[birth_v]
    if "sdist" in cr:
        smin_in, smax_in = cr["sdist"]
    else:
        s_lim = (
            max(5.0, float(np.percentile(np.abs(s_dec), 98))) if s_dec.size else 20.0
        )
        smin_in, smax_in = -s_lim, s_lim
    s_bytes, smin, smax = _quantize_u8(s_dec, smin_in, smax_in)

    # Magnitude metric distortion (Viridis — matches GUI)
    a_dec = abs_dist[birth_v]
    if "adist" in cr:
        amin_in, amax_in = cr["adist"]
    else:
        a_max = max(20.0, float(np.percentile(a_dec, 98))) if a_dec.size else 35.0
        amin_in, amax_in = 0.0, a_max
    a_bytes, amin, amax = _quantize_u8(a_dec, amin_in, amax_in)

    # Area ratio log2 (exact same full-mesh symmetric range as full-res & histogram)
    ar_dec = vertex_area_log2[birth_v]
    if "area" in cr:
        armin_in, armax_in = cr["area"]
    else:
        ar_lim = (
            min(3.0, max(1.0, float(np.percentile(np.abs(ar_dec), 98))))
            if ar_dec.size
            else 2.0
        )
        armin_in, armax_in = -ar_lim, ar_lim
    ar_bytes, armin, armax = _quantize_u8(ar_dec, armin_in, armax_in)

    # Angular error in degrees (Viridis — matches Angular Distortion histogram)
    ang_dec = vertex_angle_err[birth_v]
    if "ang" in cr:
        angmin_in, angmax_in = cr["ang"]
    else:
        ang_max = (
            min(60.0, max(15.0, float(np.percentile(ang_dec, 98))))
            if ang_dec.size
            else 30.0
        )
        angmin_in, angmax_in = 0.0, ang_max
    ang_bytes, angmin, angmax = _quantize_u8(ang_dec, angmin_in, angmax_in)

    # Linked 3D coordinates (planar uint8 per axis -> ~0.7mm accuracy, ~5 KB!)
    if (
        surface_vertices_3d is not None
        and len(orig_indices) > 0
        and orig_indices.max() < len(surface_vertices_3d)
    ):
        link3d = surface_vertices_3d[orig_indices[birth_v]].astype(np.float64)
        lmin = link3d.min(axis=0)
        lmax = link3d.max(axis=0)
        lspan = np.where((lmax - lmin) > 1e-12, lmax - lmin, 1.0)
        link3d_q = np.round(np.clip((link3d - lmin) / lspan, 0.0, 1.0) * 255.0).astype(
            np.uint8
        )
        # Planar layout (X..., Y..., Z...) compresses significantly better with zlib
        link3d_bytes = np.ascontiguousarray(link3d_q.T).tobytes()
        link3d_min = [float(x) for x in lmin]
        link3d_max = [float(x) for x in lmax]
    else:
        link3d_bytes = b""
        link3d_min = [0.0, 0.0, 0.0]
        link3d_max = [1.0, 1.0, 1.0]

    # Exact full-res 2D boundary loops
    sub_loops = _subsample_loops(patch_boundary_loops, max_total_points=2200)
    bnd_pts = [xy64[lp] for lp in sub_loops]
    bnd_lengths = [len(p) for p in bnd_pts]
    if bnd_pts:
        bnd_bytes, bnd_min, bnd_max = _quantize_u16(np.vstack(bnd_pts))
    else:
        bnd_bytes, bnd_min, bnd_max = b"", uv_min, uv_max

    # Exact full-res flipped triangles (centroids + 3D link + up to 800 polygons)
    flipped_indices = np.flatnonzero(flipped_mask)
    n_flipped_total = int(len(flipped_indices))
    flip_centroids_list: list[list[float]] = []
    flip_3d_list: list[list[float]] = []
    flip_tris_list: list[list[float]] = []

    if n_flipped_total > 0:
        # Cap stored markers/polys so catastrophic runs stay low-size
        max_markers = 2000
        sel = (
            flipped_indices
            if n_flipped_total <= max_markers
            else flipped_indices[
                np.linspace(0, n_flipped_total - 1, max_markers, dtype=int)
            ]
        )
        f_sel = patch_faces[sel]
        c_2d = xy64[f_sel].mean(axis=1)
        flip_centroids_list = np.round(c_2d, 2).tolist()
        if (
            surface_vertices_3d is not None
            and len(orig_indices) > 0
            and orig_indices.max() < len(surface_vertices_3d)
        ):
            c_3d = surface_vertices_3d[orig_indices[f_sel]].mean(axis=1)
            flip_3d_list = np.round(c_3d, 2).tolist()
        # Store exact triangle vertices for up to 800 flipped triangles
        poly_sel = f_sel[:800]
        poly_xy = xy64[poly_sel].reshape(-1, 6)
        flip_tris_list = np.round(poly_xy, 2).tolist()

    crossings_list = (
        np.round(self_intersections[:200], 2).tolist()
        if self_intersections is not None and len(self_intersections) > 0
        else []
    )

    buffers = {
        "uv": uv_bytes,
        "f": f_bytes,
        "curv": curv_bytes,
        "sdist": s_bytes,
        "adist": a_bytes,
        "area": ar_bytes,
        "ang": ang_bytes,
        "link3d": link3d_bytes,
        "bnd": bnd_bytes,
    }
    blob_b64, offsets = _pack_blob(buffers)

    return {
        "n_verts": n_v,
        "n_faces": n_f,
        "idx_type": idx_dtype,
        "uv_min": uv_min,
        "uv_max": uv_max,
        "ranges": {
            "curv": [cmin, cmax],
            "sdist": [smin, smax],
            "adist": [amin, amax],
            "area": [armin, armax],
            "ang": [angmin, angmax],
        },
        "link3d_min": link3d_min,
        "link3d_max": link3d_max,
        "bnd_min": bnd_min,
        "bnd_max": bnd_max,
        "bnd_lengths": bnd_lengths,
        "n_flipped_total": n_flipped_total,
        "flip_centroids": flip_centroids_list,
        "flip_3d": flip_3d_list,
        "flip_tris": flip_tris_list,
        "crossings": crossings_list,
        "offsets": offsets,
        "blob": blob_b64,
    }


# =============================================================================
# Lightweight Inline SVG Charts
# =============================================================================


# Canonical ColorBrewer 11-stop RdBu_r (exact match to Matplotlib RdBu_r & viz.py)
_RDBU_R_STOPS = (
    (5, 48, 97),  # 0.0  #053061
    (33, 102, 172),  # 0.1  #2166ac
    (67, 147, 195),  # 0.2  #4393c3
    (146, 197, 222),  # 0.3  #92c5de
    (209, 229, 240),  # 0.4  #d1e5f0
    (247, 247, 247),  # 0.5  #f7f7f7
    (253, 219, 199),  # 0.6  #fddbc7
    (244, 165, 130),  # 0.7  #f4a582
    (214, 96, 77),  # 0.8  #d6604d
    (178, 24, 43),  # 0.9  #b2182b
    (103, 0, 31),  # 1.0  #67001f
)

# Canonical 5-stop Viridis (exact match to AutoFlatten Interactive Studio & viz.py)
_VIRIDIS_STOPS = (
    (68, 1, 84),  # 0.00 #440154
    (59, 82, 139),  # 0.25 #3b528b
    (33, 145, 140),  # 0.50 #21918c
    (94, 201, 98),  # 0.75 #5ec962
    (253, 231, 37),  # 1.00 #fde725
)


def _interp_stops_rgb(t: float, stops: tuple[tuple[int, int, int], ...]) -> str:
    """Linearly interpolate an RGB tuple list at t in [0, 1]."""
    t = max(0.0, min(1.0, float(t)))
    x = t * (len(stops) - 1)
    idx = min(len(stops) - 2, int(x))
    u = x - idx
    c0, c1 = stops[idx], stops[idx + 1]
    r = int(round(c0[0] + (c1[0] - c0[0]) * u))
    g = int(round(c0[1] + (c1[1] - c0[1]) * u))
    b = int(round(c0[2] + (c1[2] - c0[2]) * u))
    return f"rgb({r},{g},{b})"


def _rdbu_color(t: float) -> str:
    """Map t in [0, 1] to exact ColorBrewer 11-stop RdBu_r."""
    return _interp_stops_rgb(t, _RDBU_R_STOPS)


def _viridis_color(t: float) -> str:
    """Map t in [0, 1] to exact 5-stop Viridis (matching Interactive Studio)."""
    return _interp_stops_rgb(t, _VIRIDIS_STOPS)


def _build_histogram_svg(
    values: np.ndarray,
    title: str,
    xlabel: str,
    vmin: float,
    vmax: float,
    diverging: bool = False,
    ref_lines: list[tuple[float, str, str, str]] | None = None,
    n_bins: int = 44,
) -> str:
    """Render a compact, crisp inline SVG histogram (~2-3 KB)."""
    w, h = 360, 185
    ml, mr, mt, mb = 40, 14, 26, 36
    pw = w - ml - mr
    ph = h - mt - mb

    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="hist-svg" role="img">'
            f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" '
            f'class="svg-muted">No data</text></svg>'
        )

    clipped = np.clip(vals, vmin, vmax)
    counts, edges = np.histogram(clipped, bins=n_bins, range=(vmin, vmax))
    max_c = max(int(counts.max()), 1)

    def x_pos(v: float) -> float:
        return ml + (v - vmin) / max(vmax - vmin, 1e-12) * pw

    bars = []
    bar_w = pw / n_bins
    for i, c in enumerate(counts):
        if c <= 0:
            continue
        bx = ml + i * bar_w
        bh = (c / max_c) * ph
        by = mt + ph - bh
        center = 0.5 * (edges[i] + edges[i + 1])
        t = (center - vmin) / max(vmax - vmin, 1e-12)
        color = _rdbu_color(t) if diverging else _viridis_color(t)
        tip = f"[{edges[i]:.2f}, {edges[i + 1]:.2f}]: {int(c):,}"
        bars.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_w - 0.5, 1.0):.1f}" '
            f'height="{bh:.1f}" fill="{color}" rx="1">'
            f"<title>{html.escape(tip)}</title></rect>"
        )

    lines_svg = []
    legend_items = []
    if ref_lines:
        for val, color, dash, label in ref_lines:
            if vmin <= val <= vmax:
                xp = x_pos(val)
                dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
                lines_svg.append(
                    f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" '
                    f'y2="{mt + ph}" stroke="{color}" stroke-width="1.5"{dash_attr}/>'
                )
            if label:
                legend_items.append((color, label))

    # Ticks (5 ticks along x)
    ticks = []
    for t_val in np.linspace(vmin, vmax, 5):
        xp = x_pos(float(t_val))
        fmt = f"{t_val:+.1f}" if diverging and abs(t_val) > 1e-6 else f"{t_val:.1f}"
        if fmt.endswith(".0"):
            fmt = fmt[:-2]
        ticks.append(
            f'<line x1="{xp:.1f}" y1="{mt + ph}" x2="{xp:.1f}" '
            f'y2="{mt + ph + 4}" class="svg-axis"/>'
            f'<text x="{xp:.1f}" y="{mt + ph + 15}" text-anchor="middle" '
            f'class="svg-tick">{fmt}</text>'
        )

    # Y ticks (0 and max)
    y_max_str = f"{max_c / 1000:.1f}k" if max_c >= 1000 else str(max_c)
    y_ticks = (
        f'<text x="{ml - 5}" y="{mt + ph}" text-anchor="end" class="svg-tick">0</text>'
        f'<text x="{ml - 5}" y="{mt + 8}" text-anchor="end" class="svg-tick">{y_max_str}</text>'
    )

    legend_svg = ""
    if legend_items:
        lx = ml + pw
        parts = []
        for idx_l, (col, lbl) in enumerate(reversed(legend_items)):
            y_l = mt + 10 + idx_l * 13
            parts.append(
                f'<text x="{lx - 2:.1f}" y="{y_l}" text-anchor="end" '
                f'class="svg-legend" fill="{col}">{html.escape(lbl)}</text>'
            )
        legend_svg = "".join(parts)

    return (
        f'<svg viewBox="0 0 {w} {h}" class="hist-svg" role="img" '
        f'aria-label="{html.escape(title)}">'
        f'<text x="{ml}" y="15" class="svg-title">{html.escape(title)}</text>'
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" class="svg-axis"/>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" class="svg-axis"/>'
        f"{''.join(bars)}"
        f"{''.join(lines_svg)}"
        f"{''.join(ticks)}"
        f"{y_ticks}"
        f"{legend_svg}"
        f'<text x="{ml + pw / 2:.1f}" y="{h - 5}" text-anchor="middle" '
        f'class="svg-xlabel">{html.escape(xlabel)}</text>'
        f"</svg>"
    )


def _encode_figure_data_uri(fig, quality: int = 86) -> str:
    """Render a Matplotlib Figure to a compact WebP (or PNG fallback) data URI."""
    import io

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    rgba = np.asarray(canvas.buffer_rgba())

    try:
        from PIL import Image, features

        img = Image.fromarray(rgba, mode="RGBA").convert("RGB")
        buf = io.BytesIO()
        if features.check("webp"):
            img.save(buf, format="WEBP", quality=quality, method=4)
            mime = "image/webp"
        else:
            img.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"


def _render_fullres_flatmap_figures(
    xy: np.ndarray,
    patch_faces: np.ndarray,
    orig_indices: np.ndarray,
    boundary_loops: list[np.ndarray],
    signed_dist: np.ndarray,
    vertex_area_log2: np.ndarray,
    flipped_mask: np.ndarray,
    curv: np.ndarray | None = None,
    self_intersections: np.ndarray | None = None,
    color_ranges: dict[str, tuple[float, float]] | None = None,
    dpi: int = 160,
) -> list[dict[str, str]]:
    """Render full-resolution (undecimated) native-mesh flatmap figures as WebP data URIs.

    Produces three crisp panels matching the AutoFlatten studio dark palette:
    1. Curvature (Sulci / Gyri) with exact boundary, flipped triangles, and crossings
    2. Signed Metric Distortion (2-ring, RdBu diverging)
    3. Local Area Distortion (log2(A2D / A3D), RdBu diverging)
    """
    if len(xy) == 0 or len(patch_faces) == 0:
        return []

    import matplotlib.tri as mtri
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    bg_hex = "#0b0f17"
    fg_hex = "#cbd5e1"
    muted_hex = "#64748b"

    triang = mtri.Triangulation(xy[:, 0], xy[:, 1], patch_faces)
    xmin, ymin = float(xy[:, 0].min()), float(xy[:, 1].min())
    xmax, ymax = float(xy[:, 0].max()), float(xy[:, 1].max())
    pad_x = max(1e-3, 0.04 * (xmax - xmin))
    pad_y = max(1e-3, 0.04 * (ymax - ymin))

    # Build boundary polyline coordinates once
    bnd_polys = []
    for lp in boundary_loops:
        if len(lp) >= 2:
            pts = xy[np.append(lp, lp[0])]
            bnd_polys.append(pts)

    n_flipped = int(np.sum(flipped_mask))
    flip_centroids = (
        xy[patch_faces[flipped_mask]].mean(axis=1)
        if n_flipped > 0
        else np.empty((0, 2))
    )
    has_cross = self_intersections is not None and len(self_intersections) > 0

    # Curvature scalar for native vertices — exact AutoFlatten Interactive Studio
    # sigmoid ramp: gyrus (curv <= 0) #c7cdd6 -> sulcus (curv > 0) #4d535e
    cr = color_ranges or {}
    if curv is not None and len(orig_indices) > 0 and orig_indices.max() < len(curv):
        patch_curv = np.asarray(curv[orig_indices], dtype=np.float64)
        c_lim = (
            abs(cr["curv"][1])
            if "curv" in cr and abs(cr["curv"][1]) > 1e-8
            else max(0.25, float(np.percentile(np.abs(patch_curv), 98)))
        )
        c_norm = np.clip(patch_curv / (2.0 * c_lim), -0.5, 0.5)
        curv_s = 1.0 / (1.0 + np.exp(-np.clip(c_norm * 12.0, -20.0, 20.0)))
        has_curv = True
    else:
        curv_s = np.full(len(xy), 0.35, dtype=np.float64)
        has_curv = False

    # Matches Interactive Studio CURV_PALETTE: Gyrus #c7cdd6 (0.0) -> Sulcus #4d535e (1.0)
    curv_cmap = LinearSegmentedColormap.from_list(
        "af_curv_studio", ["#c7cdd6", "#4d535e"]
    )
    rdbu_cmap = LinearSegmentedColormap.from_list(
        "af_rdbu_r", [tuple(c / 255.0 for c in rgb) for rgb in _RDBU_R_STOPS]
    )

    def _make_panel(
        values: np.ndarray,
        cmap: Any,
        vmin: float,
        vmax: float,
        cbar_label: str,
        cbar_ticks: list[float] | None = None,
        cbar_ticklabels: list[str] | None = None,
        show_overlays: bool = False,
        bnd_alpha: float = 0.5,
    ) -> str:
        fig = Figure(figsize=(4.8, 4.6), dpi=dpi, facecolor=bg_hex)
        ax = fig.add_axes([0.03, 0.14, 0.94, 0.83], facecolor=bg_hex)
        tpc = ax.tripcolor(
            triang,
            values,
            shading="gouraud",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        for pts in bnd_polys:
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                color="#38bdf8",
                linewidth=0.85,
                alpha=bnd_alpha,
                zorder=4,
            )

        if show_overlays:
            if n_flipped > 0:
                ax.scatter(
                    flip_centroids[:, 0],
                    flip_centroids[:, 1],
                    s=14,
                    c="#facc15",
                    edgecolors="#ef4444",
                    linewidths=0.9,
                    zorder=6,
                )
            if has_cross:
                ax.scatter(
                    self_intersections[:, 0],
                    self_intersections[:, 1],
                    s=26,
                    c="#ff3df0",
                    marker="x",
                    linewidths=1.4,
                    zorder=7,
                )

        ax.set_xlim(xmin - pad_x, xmax + pad_x)
        ax.set_ylim(ymin - pad_y, ymax + pad_y)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")

        cax = fig.add_axes([0.16, 0.085, 0.68, 0.024])
        cbar = fig.colorbar(tpc, cax=cax, orientation="horizontal")
        cbar.outline.set_edgecolor("#26334d")
        cbar.outline.set_linewidth(0.8)
        if cbar_ticks is not None:
            cbar.set_ticks(cbar_ticks)
        if cbar_ticklabels is not None:
            cbar.set_ticklabels(cbar_ticklabels)
        cbar.ax.tick_params(colors=fg_hex, labelsize=7.5, length=2.5, pad=2, width=0.7)
        cbar.set_label(cbar_label, color=muted_hex, fontsize=7.5, labelpad=2)

        return _encode_figure_data_uri(fig)

    figures: list[dict[str, str]] = []

    # 1. Curvature & Topology (Flips + Crossings + Boundary)
    curv_caption = (
        f"Native {len(xy):,}v · {len(patch_faces):,}f mesh"
        + (f" · {n_flipped} flipped" if n_flipped > 0 else " · 0 flips")
        + (f" · {len(self_intersections)} boundary crossings" if has_cross else "")
    )
    figures.append(
        {
            "id": "curv",
            "title": "Curvature & Topology" if has_curv else "Flatmap Mesh & Topology",
            "subtitle": curv_caption,
            "data_uri": _make_panel(
                curv_s,
                cmap=curv_cmap,
                vmin=0.0,
                vmax=1.0,
                cbar_label="Cortical folding (cyan: boundary · yellow/red: flips · magenta ×: crossings)",
                cbar_ticks=[0.0, 1.0],
                cbar_ticklabels=["Gyrus", "Sulcus"] if has_curv else ["Mesh", ""],
                show_overlays=True,
                bnd_alpha=0.85,
            ),
        }
    )

    # 2. Signed Metric Distortion (2-ring) — shared full-mesh RdBu_r scale
    s_lim = (
        abs(cr["sdist"][1])
        if "sdist" in cr
        else (
            max(5.0, float(np.percentile(np.abs(signed_dist), 98)))
            if signed_dist.size
            else 25.0
        )
    )
    figures.append(
        {
            "id": "sdist",
            "title": "Signed Distance Distortion (2-ring)",
            "subtitle": f"Symmetric ±{s_lim:.1f}% scale (98th pct) · blue compressed / red stretched",
            "data_uri": _make_panel(
                signed_dist,
                cmap=rdbu_cmap,
                vmin=-s_lim,
                vmax=s_lim,
                cbar_label="Signed geodesic distance distortion (%)",
                cbar_ticks=[-s_lim, 0.0, s_lim],
                cbar_ticklabels=[f"-{s_lim:.1f}%", "0%", f"+{s_lim:.1f}%"],
                show_overlays=False,
                bnd_alpha=0.45,
            ),
        }
    )

    # 3. Local Area Distortion (log2) — shared full-mesh RdBu_r scale
    ar_lim = (
        abs(cr["area"][1])
        if "area" in cr
        else (
            min(3.0, max(1.0, float(np.percentile(np.abs(vertex_area_log2), 98))))
            if vertex_area_log2.size
            else 2.0
        )
    )
    figures.append(
        {
            "id": "area",
            "title": "Local Area Distortion (log₂)",
            "subtitle": f"Symmetric ±{ar_lim:.2f} log₂(A₂D/A₃D) · −1 = ½×, +1 = 2× area",
            "data_uri": _make_panel(
                vertex_area_log2,
                cmap=rdbu_cmap,
                vmin=-ar_lim,
                vmax=ar_lim,
                cbar_label="log₂(A₂D / A₃D)  [− shrunk / + expanded]",
                cbar_ticks=[-ar_lim, 0.0, ar_lim],
                cbar_ticklabels=[f"-{ar_lim:.1f}", "0", f"+{ar_lim:.1f}"],
                show_overlays=False,
                bnd_alpha=0.45,
            ),
        }
    )

    return figures


def _build_convergence_svg(trace: list[dict[str, Any]]) -> str:
    """Build a compact SVG convergence sparkline from parsed optimization trace."""
    if len(trace) < 2:
        return ""
    w, h = 520, 150
    ml, mr, mt, mb = 44, 46, 24, 30
    pw, ph = w - ml - mr, h - mt - mb

    errs = [pt["pct_err"] for pt in trace]
    flips = [pt["flipped"] for pt in trace]
    n = len(trace)

    e_min, e_max = min(errs), max(errs)
    if e_max - e_min < 1e-6:
        e_max = e_min + 1.0
    f_max = max(max(flips), 1)

    def xp(i: int) -> float:
        return ml + (i / max(n - 1, 1)) * pw

    err_pts = " ".join(
        f"{xp(i):.1f},{mt + ph - (e - e_min) / (e_max - e_min) * ph:.1f}"
        for i, e in enumerate(errs)
    )
    flip_pts = " ".join(
        f"{xp(i):.1f},{mt + ph - (fl / f_max) * ph:.1f}" for i, fl in enumerate(flips)
    )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="conv-svg" role="img" '
        f'aria-label="Optimization convergence">'
        f'<text x="{ml}" y="15" class="svg-title">Optimization Convergence</text>'
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" class="svg-axis"/>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" class="svg-axis"/>'
        f'<polyline fill="none" stroke="#3b82f6" stroke-width="2" points="{err_pts}"/>'
        f'<polyline fill="none" stroke="#ef4444" stroke-width="1.5" '
        f'stroke-dasharray="4,2" points="{flip_pts}"/>'
        f'<text x="{ml - 5}" y="{mt + 8}" text-anchor="end" class="svg-tick" fill="#3b82f6">{e_max:.1f}%</text>'
        f'<text x="{ml - 5}" y="{mt + ph}" text-anchor="end" class="svg-tick" fill="#3b82f6">{e_min:.1f}%</text>'
        f'<text x="{ml + pw + 5}" y="{mt + 8}" text-anchor="start" class="svg-tick" fill="#ef4444">{f_max:,}</text>'
        f'<text x="{ml + pw + 5}" y="{mt + ph}" text-anchor="start" class="svg-tick" fill="#ef4444">0</text>'
        f'<text x="{ml + pw - 2}" y="15" text-anchor="end" class="svg-legend">'
        f'<tspan fill="#3b82f6">━ % Error</tspan>  '
        f'<tspan fill="#ef4444">┄ Flips</tspan></text>'
        f'<text x="{ml + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" '
        f'class="svg-xlabel">Logged optimization step</text>'
        f"</svg>"
    )


# =============================================================================
# Hemisphere Data Assembly
# =============================================================================


def _detect_hemi(
    *paths: str | None,
    sidecar: dict[str, Any] | None = None,
    log_info: dict[str, Any] | None = None,
) -> str:
    """Detect hemisphere (``'lh'`` or ``'rh'``) from paths or metadata."""
    for path in paths:
        if not path:
            continue
        base = os.path.basename(path)
        if base.startswith("lh.") or ".lh." in base:
            return "lh"
        if base.startswith("rh.") or ".rh." in base:
            return "rh"
    for candidate in (
        (sidecar or {}).get("hemi"),
        (log_info or {}).get("hemisphere"),
    ):
        if candidate in ("lh", "rh"):
            return str(candidate)
    raise ValueError(
        "Could not determine hemisphere ('lh' or 'rh') from file paths or metadata; "
        "please specify hemi explicitly."
    )


def _read_fresh_metrics_sidecar(
    flat_patch_path: str | None, log_path: str | None = None
) -> dict[str, Any] | None:
    """Load the metrics sidecar unless the flat patch or log is newer than it."""
    if not flat_patch_path or not os.path.isfile(flat_patch_path):
        return None
    from autoflatten.metrics import metrics_sidecar_paths

    _, json_path = metrics_sidecar_paths(flat_patch_path)
    if not json_path.is_file():
        return None
    try:
        sidecar_mtime = json_path.stat().st_mtime
        ref_mtime = os.stat(flat_patch_path).st_mtime
        if log_path and os.path.isfile(log_path):
            ref_mtime = max(ref_mtime, os.stat(log_path).st_mtime)
        if ref_mtime > sidecar_mtime + 1.0:
            return None
    except OSError:
        return None
    return read_metrics_sidecar(flat_patch_path)


def compute_surface_curvature(
    vertices: np.ndarray,
    faces: np.ndarray,
    smooth_iters: int = 3,
) -> np.ndarray | None:
    """Estimate per-vertex mean curvature from a 3D folded cortical mesh.

    Follows FreeSurfer's sign convention (positive = sulci, negative = gyri)
    by projecting the discrete umbrella Laplacian ``(mean_nbr - v)`` onto
    outward vertex normals and applying light neighborhood smoothing.

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        3D surface vertex coordinates (ideally ``smoothwm``, ``white``, or ``fiducial``).
    faces : ndarray of shape (F, 3)
        Triangle face indices.
    smooth_iters : int
        Number of Laplacian smoothing passes (default: 3).

    Returns
    -------
    curv : ndarray of shape (V,) or None
        Estimated per-vertex curvature, or None if the mesh is degenerate or
        has negligible curvature variation (e.g., a flat plane).
    """
    n_v = len(vertices)
    if n_v < 4 or len(faces) == 0:
        return None
    v64 = np.ascontiguousarray(vertices, dtype=np.float64)
    f64 = np.ascontiguousarray(faces, dtype=np.int64)
    normals = igl.per_vertex_normals(v64, f64)
    if not np.all(np.isfinite(normals)):
        normals = np.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)

    edges = igl.edges(f64)
    if len(edges) == 0:
        return None
    row = np.concatenate([edges[:, 0], edges[:, 1]])
    col = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(row, minlength=n_v).astype(np.float64)
    adj = csr_matrix(
        (1.0 / np.maximum(deg[row], 1.0), (row, col)),
        shape=(n_v, n_v),
    )

    curv = np.sum((adj @ v64 - v64) * normals, axis=1)
    for _ in range(max(0, smooth_iters)):
        curv = 0.5 * curv + 0.5 * (adj @ curv)

    if not np.all(np.isfinite(curv)) or float(np.std(curv)) <= 1e-8:
        return None
    return curv


def load_or_compute_curvature(
    surf_dir: str | None,
    hemi: str,
    base_vertices: np.ndarray,
    base_faces: np.ndarray,
    base_surface_path: str | None = None,
    verbose: bool = False,
) -> tuple[np.ndarray | None, str | None, str]:
    """Load FreeSurfer ``{hemi}.curv`` with robust validation and mesh-based fallback.

    Catches missing files, read errors, vertex-count mismatches (e.g., a ``.curv``
    file from a different surface version), non-finite arrays, and constant/zero
    arrays, automatically falling back to computing mean curvature directly from
    the folded 3D cortical surface (preferring ``smoothwm`` -> ``white`` ->
    ``fiducial`` -> ``base_vertices``).

    Returns
    -------
    curv : ndarray of shape (V,) or None
        Valid per-vertex curvature array matching ``len(base_vertices)``.
    curv_path : str or None
        Path to ``{hemi}.curv`` if it was valid and used, else None.
    curv_source : str
        Human-readable provenance string describing where curvature came from.
    """
    n_expected = len(base_vertices)
    curv_path = _find_surface_file(surf_dir, hemi, ["curv"])
    fallback_reason = None

    if curv_path is not None:
        try:
            arr = np.asarray(load_curvature(curv_path), dtype=np.float64)
            if len(arr) != n_expected:
                fallback_reason = (
                    f"{hemi}.curv has {len(arr):,} vertices != surface {n_expected:,}"
                )
            else:
                finite_mask = np.isfinite(arr)
                if not np.all(finite_mask):
                    bad_frac = 1.0 - float(np.mean(finite_mask))
                    if bad_frac > 0.05:
                        fallback_reason = f"{hemi}.curv contains {bad_frac * 100:.1f}% non-finite values"
                    else:
                        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                if fallback_reason is None:
                    if float(np.std(arr)) <= 1e-8:
                        fallback_reason = f"{hemi}.curv is constant/zero"
                    else:
                        return arr, curv_path, f"{hemi}.curv"
        except Exception as exc:
            fallback_reason = f"failed to read {hemi}.curv ({exc})"
    else:
        fallback_reason = f"{hemi}.curv not found"

    # Fallback: compute discrete mean curvature on a matching folded cortical surface
    if verbose:
        print(
            f"[{hemi}] Warning: {fallback_reason}; computing curvature from 3D surface."
        )

    for cand_name in ("smoothwm", "white", "fiducial", "pial"):
        cand_path = _find_surface_file(surf_dir, hemi, [cand_name])
        if not cand_path:
            continue
        try:
            cv, cf = read_surface(cand_path)
            if len(cv) == n_expected:
                computed = compute_surface_curvature(cv, cf)
                if computed is not None:
                    return (
                        computed,
                        None,
                        f"computed from {hemi}.{cand_name} ({fallback_reason})",
                    )
        except Exception:
            continue

    # Last resort: compute directly on already-loaded base surface
    computed = compute_surface_curvature(base_vertices, base_faces)
    if computed is not None:
        base_name = (
            os.path.basename(base_surface_path) if base_surface_path else "base surface"
        )
        return computed, None, f"computed from {base_name} ({fallback_reason})"

    return None, None, f"unavailable ({fallback_reason})"


def align_uv_to_lateral_view(
    xy: np.ndarray,
    surface_vertices: np.ndarray,
    surface_faces: np.ndarray,
    orig_indices: np.ndarray,
    hemi: str,
) -> np.ndarray:
    """Properly rotate 2D flatmap UV coordinates (SO(2), no reflection) to canonical lateral view.

    Matches the AutoFlatten Interactive Studio canonical orientation:
    - Left hemisphere (``lh``): anterior (+Y) points left (−u), dorsal (+Z) points up (+v)
    - Right hemisphere (``rh``): anterior (+Y) points right (+u), dorsal (+Z) points up (+v)

    Because the transform is a rigid SO(2) rotation plus translation (det = +1),
    all Euclidean distances, signed triangle areas, flip counts, and distortion
    metrics are strictly invariant.
    """
    uv_arr = np.asarray(xy, dtype=np.float64)
    if len(uv_arr) < 3 or len(orig_indices) != len(uv_arr):
        return uv_arr - uv_arr.mean(axis=0, keepdims=True) if len(uv_arr) else uv_arr

    v64 = np.ascontiguousarray(surface_vertices, dtype=np.float64)
    f64 = np.ascontiguousarray(surface_faces, dtype=np.int64)
    pts_inf = v64[orig_indices]
    try:
        full_normals = igl.per_vertex_normals(v64, f64)
        norms = full_normals[orig_indices]
        if not np.all(np.isfinite(norms)):
            norms = np.nan_to_num(norms, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        norms = np.zeros_like(pts_inf)

    is_lh = hemi.lower().startswith("l")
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


def _find_surface_file(
    surf_dir: str | None, hemi: str, candidates: list[str]
) -> str | None:
    """Return the first existing surface file in ``surf_dir``."""
    if not surf_dir or not os.path.isdir(surf_dir):
        return None
    for suffix in candidates:
        p = os.path.join(surf_dir, f"{hemi}.{suffix}")
        if os.path.isfile(p):
            return p
    return None


def build_hemisphere_report_data(
    hemi: str,
    patch_path: str | None = None,
    flat_patch_path: str | None = None,
    base_surface_path: str | None = None,
    subject_dir: str | None = None,
    backend: str | None = None,
    backend_params: dict[str, Any] | None = None,
    elapsed_time: float | None = None,
    target_faces: int = DEFAULT_TARGET_FACES,
    include_fullres_figures: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Compute all QC metrics, SVG histograms, and compact mesh payloads for one hemisphere.

    Supports three modes automatically depending on which files are provided:
    - **Full pipeline**: both ``patch_path`` and ``flat_patch_path``
    - **Flatten only**: ``flat_patch_path`` (plus ``base_surface_path`` or auto-detected)
    - **Projection only**: ``patch_path`` (no ``flat_patch_path``)

    Parameters
    ----------
    hemi : str
        Hemisphere identifier (``'lh'`` or ``'rh'``).
    patch_path : str, optional
        Path to 3D projection patch (e.g., ``lh.autoflatten.patch.3d``).
    flat_patch_path : str, optional
        Path to 2D flattened patch (e.g., ``lh.autoflatten.flat.patch.3d``).
    base_surface_path : str, optional
        Path to base 3D surface (e.g., ``lh.fiducial`` or ``lh.smoothwm``).
    subject_dir : str, optional
        Path to FreeSurfer subject directory (or its ``surf/`` directory).
    backend : str, optional
        Flattening backend name (``'pyflatten'``, ``'riga'``, ``'freesurfer'``).
        Auto-detected from log file if None.
    backend_params : dict, optional
        Additional backend configuration parameters to display.
    elapsed_time : float, optional
        Total elapsed seconds for this hemisphere.
    target_faces : int
        Target decimated face count for interactive 3D/2D viewers (default: 12000).
    verbose : bool
        Print progress messages.

    Returns
    -------
    dict
        Structured hemisphere report dictionary ready for HTML rendering.
    """
    if not patch_path and not flat_patch_path:
        raise ValueError("At least one of patch_path or flat_patch_path is required.")

    # Parse logs and fresh sidecar metrics before resolving surfaces so recorded
    # surface_path / base_surface provenance takes priority over heuristic lookup.
    has_flatmap = flat_patch_path is not None and os.path.isfile(flat_patch_path)
    flatten_log_path = find_flatten_log(flat_patch_path) if flat_patch_path else None
    flatten_log_info = parse_flatten_log(flatten_log_path) if flatten_log_path else {}
    sidecar = (
        _read_fresh_metrics_sidecar(flat_patch_path, flatten_log_path)
        if has_flatmap
        else None
    )
    proj_log_info = parse_projection_log(
        find_projection_log(
            patch_path=patch_path,
            output_dir=os.path.dirname(os.path.abspath(flat_patch_path or patch_path)),
            hemi=hemi,
        )
    )

    if base_surface_path is None and sidecar is not None:
        sidecar_surf = (sidecar.get("files") or {}).get("surface_path")
        if sidecar_surf and os.path.isfile(sidecar_surf):
            base_surface_path = sidecar_surf
    if base_surface_path is None and flatten_log_info.get("base_surface"):
        log_surf = flatten_log_info["base_surface"]
        if os.path.isfile(log_surf):
            base_surface_path = log_surf

    # Resolve surf_dir
    surf_dir = None
    if subject_dir:
        cand = os.path.join(subject_dir, "surf")
        surf_dir = cand if os.path.isdir(cand) else subject_dir
    elif base_surface_path:
        surf_dir = os.path.dirname(os.path.abspath(base_surface_path))
    else:
        ref = flat_patch_path or patch_path
        parent = os.path.dirname(os.path.abspath(ref))
        if os.path.isfile(os.path.join(parent, f"{hemi}.inflated")) or os.path.isfile(
            os.path.join(parent, f"{hemi}.fiducial")
        ):
            surf_dir = parent

    # Resolve base surface (for metric distortion / areas)
    if base_surface_path is None:
        base_surface_path = _find_surface_file(
            surf_dir, hemi, ["fiducial", "smoothwm", "white", "inflated"]
        )
    if base_surface_path is None and flat_patch_path:
        orig_cand = flat_patch_path.replace(".flat.patch.3d", ".patch.3d")
        base_surface_path = find_base_surface(orig_cand) or find_base_surface(
            flat_patch_path
        )
    if base_surface_path is None and patch_path:
        base_surface_path = find_base_surface(patch_path)

    # Derive surf_dir from fallback surface if still unset
    if surf_dir is None and base_surface_path:
        surf_dir = os.path.dirname(os.path.abspath(base_surface_path))

    # Resolve inflated surface (preferred for 3D visual display of cuts)
    inflated_path = _find_surface_file(surf_dir, hemi, ["inflated"])
    if inflated_path is None:
        inflated_path = base_surface_path

    if base_surface_path is None and inflated_path is None:
        raise FileNotFoundError(
            f"Could not locate base or inflated surface for {hemi}. "
            "Please provide subject_dir or base_surface_path."
        )
    if base_surface_path is None:
        base_surface_path = inflated_path

    # Load surfaces
    base_vertices, base_faces = read_surface(base_surface_path)
    if inflated_path and os.path.abspath(inflated_path) != os.path.abspath(
        base_surface_path
    ):
        inflated_vertices, inflated_faces = read_surface(inflated_path)
    else:
        inflated_vertices, inflated_faces = base_vertices, base_faces

    # Load curvature with validation and automatic 3D-surface fallback
    curv, curv_path, curv_source = load_or_compute_curvature(
        surf_dir=surf_dir,
        hemi=hemi,
        base_vertices=base_vertices,
        base_faces=base_faces,
        base_surface_path=base_surface_path,
        verbose=verbose,
    )

    resolved_backend = (
        backend
        or (sidecar.get("backend") if sidecar else None)
        or flatten_log_info.get("backend")
    )
    if resolved_backend is None:
        resolved_backend = "projection" if flat_patch_path is None else "unknown"
    backend_meta = get_backend_metadata(resolved_backend)

    # Read primary patch data
    if has_flatmap:
        flat_vertices, orig_indices, is_border = read_patch(flat_patch_path)
        xy = align_uv_to_lateral_view(
            flat_vertices[:, :2].astype(np.float64),
            inflated_vertices,
            inflated_faces,
            orig_indices,
            hemi,
        )
    else:
        _, orig_indices, is_border = read_patch(patch_path)
        xy = None

    patch_faces = extract_patch_faces(base_faces, orig_indices)
    metrics, boundary_loops = _compute_topology_metrics(
        n_vertices=len(orig_indices),
        faces=patch_faces,
        n_full_vertices=len(base_vertices),
        n_full_faces=len(base_faces),
    )

    # Prepare 3D input surface payload (inflated with cuts & exact boundary polyline)
    if verbose:
        print(f"[{hemi}] Packing interactive 3D surface...")
    mesh_3d = prepare_3d_mesh_payload(
        surface_vertices=inflated_vertices,
        surface_faces=inflated_faces,
        orig_indices=orig_indices,
        patch_boundary_loops=boundary_loops,
        curv=curv,
        target_faces=target_faces,
    )

    mesh_2d = None
    fullres_figures: list[dict[str, str]] = []
    histograms: dict[str, str] = {}
    convergence_svg = ""

    qc_status = "pass"
    qc_checks: list[dict[str, str]] = []

    if has_flatmap and xy is not None:
        if verbose:
            print(f"[{hemi}] Computing flatmap metrics and 2-ring distortion...")
        solver_extra: dict[str, Any] = {}
        if "distance_error" in flatten_log_info:
            solver_extra["log_distance_error"] = flatten_log_info["distance_error"]
        if "flipped_init" in flatten_log_info:
            solver_extra["flipped_init"] = flatten_log_info["flipped_init"]
        if "distance_optimal_scale" in flatten_log_info:
            solver_extra["distance_optimal_scale"] = flatten_log_info[
                "distance_optimal_scale"
            ]
        if sidecar and isinstance(sidecar.get("metrics"), dict):
            for sk in (
                "solver_distance_error",
                "log_distance_error",
                "flipped_init",
                "distance_optimal_scale",
            ):
                if sk not in solver_extra and sidecar["metrics"].get(sk) is not None:
                    solver_extra[sk] = sidecar["metrics"][sk]

        mres = compute_flatmap_metrics(
            flat_patch_path,
            base_surface_path,
            xy_override=xy,
            solver_metrics=solver_extra or None,
            return_arrays=True,
        )
        metrics = mres["metrics"]
        qc_status = mres["qc_status"]
        qc_checks = mres["qc_checks"]
        arr = mres["arrays"]

        flipped_mask = arr["flipped_mask"]
        log2_area = arr["log2_area"]
        vertex_area_log2 = arr["vertex_area_log2"]
        signed_dist = arr["signed_dist"]
        abs_dist = arr["abs_dist"]
        vertex_angle_err = arr["vertex_angle_err"]
        ang_vals = arr["corner_angle_errors"]
        crossing_pts = arr["crossing_pts"]
        med_log2_area = metrics["median_log2_area_ratio"]

        # Shared canonical full-mesh color scales used identically across
        # full-res flatmaps, interactive 2D flatmap, and SVG histograms
        c_lim_full = (
            max(0.25, float(np.percentile(np.abs(curv[orig_indices]), 98)))
            if curv is not None
            and len(orig_indices) > 0
            and orig_indices.max() < len(curv)
            else 1.0
        )
        s_lim_full = (
            max(5.0, float(np.percentile(np.abs(signed_dist), 98)))
            if signed_dist.size
            else 25.0
        )
        a_max_full = (
            max(20.0, float(np.percentile(abs_dist, 98))) if abs_dist.size else 35.0
        )
        ar_lim_full = (
            min(3.0, max(1.0, float(np.percentile(np.abs(vertex_area_log2), 98))))
            if vertex_area_log2.size
            else 2.0
        )
        ang_max_full = (
            min(60.0, max(15.0, float(np.percentile(ang_vals, 98))))
            if ang_vals.size
            else 30.0
        )
        shared_ranges = {
            "curv": (-c_lim_full, c_lim_full),
            "sdist": (-s_lim_full, s_lim_full),
            "adist": (0.0, a_max_full),
            "area": (-ar_lim_full, ar_lim_full),
            "ang": (0.0, ang_max_full),
        }

        # Build compact 2D interactive mesh payload
        if verbose:
            print(f"[{hemi}] Packing interactive 2D flatmap...")
        mesh_2d = prepare_2d_mesh_payload(
            xy=xy,
            patch_faces=patch_faces,
            orig_indices=orig_indices,
            patch_boundary_loops=boundary_loops,
            signed_dist=signed_dist,
            abs_dist=abs_dist,
            vertex_area_log2=vertex_area_log2,
            vertex_angle_err=vertex_angle_err,
            flipped_mask=flipped_mask,
            curv=curv,
            surface_vertices_3d=inflated_vertices,
            self_intersections=crossing_pts,
            target_faces=target_faces,
            color_ranges=shared_ranges,
        )

        # Render full-resolution native-mesh flatmap figures (compact WebP)
        if include_fullres_figures:
            if verbose:
                print(f"[{hemi}] Rendering full-resolution flatmap figures...")
            try:
                fullres_figures = _render_fullres_flatmap_figures(
                    xy=xy,
                    patch_faces=patch_faces,
                    orig_indices=orig_indices,
                    boundary_loops=boundary_loops,
                    signed_dist=signed_dist,
                    vertex_area_log2=vertex_area_log2,
                    flipped_mask=flipped_mask,
                    curv=curv,
                    self_intersections=crossing_pts,
                    color_ranges=shared_ranges,
                )
            except Exception as exc:
                warnings.warn(
                    f"Failed to render full-resolution flatmap figures: {exc}",
                    UserWarning,
                    stacklevel=2,
                )

        # Build crisp inline SVG histograms (exact same colormaps & ranges)
        histograms["signed_dist"] = _build_histogram_svg(
            signed_dist,
            title="Signed Metric Distortion (2-ring)",
            xlabel="Signed distortion (%)  [− compressed / + stretched]",
            vmin=-s_lim_full,
            vmax=s_lim_full,
            diverging=True,
            ref_lines=[
                (0.0, "#64748b", "", ""),
                (
                    metrics["mean_signed_distortion"],
                    "var(--svg-ref-primary)",
                    "4,2",
                    f"Mean {metrics['mean_signed_distortion']:+.1f}%",
                ),
                (
                    metrics["median_signed_distortion"],
                    "var(--svg-ref-secondary)",
                    "2,2",
                    f"Med {metrics['median_signed_distortion']:+.1f}%",
                ),
            ],
        )

        histograms["area_ratio"] = _build_histogram_svg(
            log2_area,
            title="Local Area Distortion",
            xlabel="log₂(A₂D / A₃D)  [−1 = ½×, +1 = 2×]",
            vmin=-ar_lim_full,
            vmax=ar_lim_full,
            diverging=True,
            ref_lines=[
                (-1.0, "#475569", "2,3", ""),
                (0.0, "#64748b", "", ""),
                (1.0, "#475569", "2,3", ""),
                (
                    med_log2_area,
                    "var(--svg-ref-primary)",
                    "4,2",
                    f"Med {med_log2_area:+.2f}" if np.isfinite(med_log2_area) else "",
                ),
            ],
        )

        histograms["angle_error"] = _build_histogram_svg(
            ang_vals,
            title="Angular Distortion",
            xlabel="Corner angle error |Δθ| (degrees)",
            vmin=0.0,
            vmax=ang_max_full,
            diverging=False,
            ref_lines=[
                (
                    metrics["mean_angle_error_deg"],
                    "var(--svg-ref-primary)",
                    "4,2",
                    f"Mean {metrics['mean_angle_error_deg']:.1f}°",
                ),
                (
                    metrics["median_angle_error_deg"],
                    "var(--svg-ref-secondary)",
                    "2,2",
                    f"Med {metrics['median_angle_error_deg']:.1f}°",
                ),
            ],
        )

        if flatten_log_info.get("convergence_trace"):
            convergence_svg = _build_convergence_svg(
                flatten_log_info["convergence_trace"]
            )

    if not (has_flatmap and xy is not None):
        qc_status, qc_checks = evaluate_qc_checks(metrics, has_flatmap=False)

    # Merge backend parameters cleanly (sidecar -> log -> explicit)
    merged_params: dict[str, str] = {}
    if sidecar:
        if sidecar.get("preset"):
            merged_params["preset"] = str(sidecar["preset"])
        if isinstance(sidecar.get("config"), dict):
            for k, v in sidecar["config"].items():
                if v is not None and v is not False and not isinstance(v, dict):
                    merged_params[str(k)] = str(v)
    for k, v in flatten_log_info.get("params", {}).items():
        merged_params[str(k)] = str(v)
    if backend_params:
        for k, v in backend_params.items():
            if v is not None and v is not False and not isinstance(v, dict):
                merged_params[str(k)] = str(v)

    elapsed_str = flatten_log_info.get("elapsed_time")
    if elapsed_str is None:
        sec_val = elapsed_time
        if sec_val is None and sidecar is not None:
            sec_val = sidecar.get("elapsed_seconds")
        if sec_val is None and "elapsed_seconds" in proj_log_info:
            sec_val = proj_log_info["elapsed_seconds"]
        if sec_val is not None:
            if sec_val >= 60:
                elapsed_str = f"{int(sec_val // 60)}m {sec_val % 60:.1f}s"
            else:
                elapsed_str = f"{sec_val:.2f}s"

    return {
        "hemi": hemi,
        "has_flatmap": has_flatmap,
        "backend": backend_meta["name"],
        "backend_label": backend_meta["label"],
        "backend_tone": backend_meta["badge_tone"],
        "backend_params": merged_params,
        "elapsed_time": elapsed_str,
        "qc_status": qc_status,
        "qc_checks": qc_checks,
        "metrics": metrics,
        "cuts": proj_log_info.get("cuts", {}),
        "template_file": proj_log_info.get("template_file"),
        "refine_geodesic": proj_log_info.get("refine_geodesic"),
        "files": {
            "patch_path": patch_path,
            "flat_patch_path": flat_patch_path,
            "base_surface_path": base_surface_path,
            "inflated_surface_path": inflated_path,
            "curv_path": curv_path,
        },
        "curv_source": curv_source,
        "logs": {
            "flatten": flatten_log_info.get("excerpt"),
            "projection": proj_log_info.get("excerpt"),
        },
        "fullres_figures": fullres_figures,
        "histograms": histograms,
        "convergence_svg": convergence_svg,
        "mesh_3d": mesh_3d,
        "mesh_2d": mesh_2d,
    }


# =============================================================================
# HTML Report Rendering & High-Level API
# =============================================================================


def generate_html_report(
    hemispheres_data: list[dict[str, Any]],
    output_path: str,
    subject: str | None = None,
    title: str | None = None,
    overwrite: bool = True,
) -> str:
    """Render a self-contained interactive HTML QC report from hemisphere data.

    Parameters
    ----------
    hemispheres_data : list of dict
        List of hemisphere dicts returned by :func:`build_hemisphere_report_data`.
    output_path : str
        Destination path for the ``.html`` report.
    subject : str, optional
        Subject identifier shown in the report header.
    title : str, optional
        Custom document title.
    overwrite : bool
        Whether to overwrite an existing file (default: True).

    Returns
    -------
    str
        Path to the generated HTML file.
    """
    if not hemispheres_data:
        raise ValueError("hemispheres_data must contain at least one hemisphere.")

    if os.path.exists(output_path) and not overwrite:
        print(f"Report already exists: {output_path}. Use --overwrite to regenerate.")
        return output_path

    from autoflatten._report_template import render_report_html

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    html_content = render_report_html(
        hemispheres_data=hemispheres_data,
        subject=subject,
        title=title,
        version=AUTOFLATTEN_VERSION,
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
    )

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    return output_path


def create_report(
    output_path: str,
    subject: str | None = None,
    subject_dir: str | None = None,
    hemispheres: list[dict[str, Any]] | None = None,
    patch_path: str | None = None,
    flat_patch_path: str | None = None,
    base_surface_path: str | None = None,
    hemi: str | None = None,
    backend: str | None = None,
    backend_params: dict[str, Any] | None = None,
    elapsed_time: float | None = None,
    target_faces: int = DEFAULT_TARGET_FACES,
    include_fullres_figures: bool = True,
    overwrite: bool = True,
    verbose: bool = False,
) -> str:
    """High-level helper to compute metrics and write an HTML QC report.

    Can be called either with a single hemisphere's paths (``patch_path`` /
    ``flat_patch_path``) or with ``hemispheres`` (a list of per-hemisphere
    argument dicts for multi-hemisphere reports).

    Returns
    -------
    str
        Path to the saved HTML report.
    """
    hemi_data_list: list[dict[str, Any]] = []

    if hemispheres is not None:
        for h_cfg in hemispheres:
            fp_p = h_cfg.get("flat_patch_path")
            p_p = h_cfg.get("patch_path")
            bs_p = h_cfg.get("base_surface_path")
            h_name = h_cfg.get("hemi") or _detect_hemi(
                fp_p,
                p_p,
                bs_p,
                sidecar=_read_fresh_metrics_sidecar(fp_p),
                log_info=parse_flatten_log(find_flatten_log(fp_p)) if fp_p else None,
            )
            hemi_data_list.append(
                build_hemisphere_report_data(
                    hemi=h_name,
                    patch_path=p_p,
                    flat_patch_path=fp_p,
                    base_surface_path=bs_p,
                    subject_dir=h_cfg.get("subject_dir", subject_dir),
                    backend=h_cfg.get("backend", backend),
                    backend_params=h_cfg.get("backend_params", backend_params),
                    elapsed_time=h_cfg.get("elapsed_time"),
                    target_faces=target_faces,
                    include_fullres_figures=include_fullres_figures,
                    verbose=verbose,
                )
            )
    else:
        h_name = hemi or _detect_hemi(
            flat_patch_path,
            patch_path,
            base_surface_path,
            sidecar=_read_fresh_metrics_sidecar(flat_patch_path),
            log_info=parse_flatten_log(find_flatten_log(flat_patch_path))
            if flat_patch_path
            else None,
        )
        hemi_data_list.append(
            build_hemisphere_report_data(
                hemi=h_name,
                patch_path=patch_path,
                flat_patch_path=flat_patch_path,
                base_surface_path=base_surface_path,
                subject_dir=subject_dir,
                backend=backend,
                backend_params=backend_params,
                elapsed_time=elapsed_time,
                target_faces=target_faces,
                include_fullres_figures=include_fullres_figures,
                verbose=verbose,
            )
        )

    if subject is None and subject_dir:
        p = Path(subject_dir).resolve()
        subject = p.parent.name if p.name == "surf" else p.name

    return generate_html_report(
        hemispheres_data=hemi_data_list,
        output_path=output_path,
        subject=subject,
        overwrite=overwrite,
    )


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML ``<script>`` tag."""
    return json.dumps(obj, separators=(",", ":")).replace("</", "<\\/")
