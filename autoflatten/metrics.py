"""Standardized cortical flatmap quality-control metrics and sidecar I/O.

Computes topology, injectivity, geodesic distance distortion, area
preservation, and angular/conformal distortion metrics on a flattened patch,
and reads/writes MRIQC/fMRIPrep-style ``.metrics.tsv`` and ``.metrics.json``
sidecar files alongside the flat patch.
"""

from __future__ import annotations

import csv
import json
import math
import os
import stat
import tempfile
import time
from pathlib import Path
from typing import Any

import igl
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from autoflatten import __version__ as AUTOFLATTEN_VERSION
from autoflatten.distance import compute_kring_geodesic_distances
from autoflatten.io import extract_patch_faces, read_patch, read_surface
from autoflatten.mesh import count_boundary_loops

METRICS_TSV_COLUMNS: tuple[str, ...] = (
    "subject",
    "hemi",
    "backend",
    "preset",
    "qc_status",
    "elapsed_seconds",
    "n_vertices",
    "n_faces",
    "n_edges",
    "n_full_vertices",
    "n_full_faces",
    "pct_retained",
    "euler_characteristic",
    "n_components",
    "n_boundary_loops",
    "n_boundary_vertices",
    "n_flipped",
    "flipped_pct",
    "n_degenerate",
    "n_boundary_self_intersections",
    "mean_abs_distortion",
    "median_abs_distortion",
    "p95_abs_distortion",
    "mean_signed_distortion",
    "median_signed_distortion",
    "solver_distance_error",
    "distance_optimal_scale",
    "edge_ratio_median",
    "edge_ratio_iqr",
    "edge_ratio_p05",
    "edge_ratio_p95",
    "area_3d",
    "area_2d",
    "global_area_ratio",
    "median_log2_area_ratio",
    "median_abs_log2_area_ratio",
    "p95_abs_log2_area_ratio",
    "pct_within_2x_area",
    "mean_angle_error_deg",
    "median_angle_error_deg",
    "p95_angle_error_deg",
    "median_conformal_ratio",
    "p95_conformal_ratio",
    "mean_symmetric_dirichlet",
)


def compute_triangle_areas_2d(vertices_2d: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute signed area of each 2D triangle (negative = flipped)."""
    if len(faces) == 0:
        return np.empty(0, dtype=np.float64)
    v0 = vertices_2d[faces[:, 0]]
    v1 = vertices_2d[faces[:, 1]]
    v2 = vertices_2d[faces[:, 2]]
    return 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )


def compute_topology_metrics(
    n_vertices: int,
    faces: np.ndarray,
    n_full_vertices: int | None = None,
    n_full_faces: int | None = None,
) -> tuple[dict[str, Any], list[np.ndarray]]:
    """Compute mesh topology metrics (Euler characteristic, components, boundary loops)."""
    n_faces = len(faces)
    if n_faces > 0:
        edges = igl.edges(faces.astype(np.int64))
        n_edges = int(edges.shape[0])
        row = np.concatenate([edges[:, 0], edges[:, 1]])
        col = np.concatenate([edges[:, 1], edges[:, 0]])
        adj = csr_matrix(
            (np.ones(len(row), dtype=np.int8), (row, col)),
            shape=(n_vertices, n_vertices),
        )
        n_components, _ = connected_components(adj, directed=False)
        n_loops, loops = count_boundary_loops(faces)
    else:
        n_edges = 0
        n_components = 0
        n_loops = 0
        loops = []

    euler = int(n_vertices - n_edges + n_faces)
    n_boundary_vertices = int(sum(len(lp) for lp in loops))

    metrics: dict[str, Any] = {
        "n_vertices": int(n_vertices),
        "n_faces": int(n_faces),
        "n_edges": int(n_edges),
        "euler_characteristic": euler,
        "n_components": int(n_components),
        "n_boundary_loops": int(n_loops),
        "n_boundary_vertices": n_boundary_vertices,
    }
    if n_full_vertices is not None:
        metrics["n_full_vertices"] = int(n_full_vertices)
        metrics["n_removed_vertices"] = int(max(0, n_full_vertices - n_vertices))
        metrics["pct_retained"] = (
            100.0 * n_vertices / n_full_vertices if n_full_vertices > 0 else 0.0
        )
    if n_full_faces is not None:
        metrics["n_full_faces"] = int(n_full_faces)
    return metrics, loops


def compute_boundary_self_intersections(
    xy: np.ndarray, boundary_loops: list[np.ndarray], max_points: int = 500
) -> tuple[int, np.ndarray]:
    """Count 2D self-intersections among boundary loop edges."""
    seg_a_list = []
    seg_b_list = []
    vid_a_list = []
    vid_b_list = []

    for loop in boundary_loops:
        if len(loop) < 3:
            continue
        loop = np.asarray(loop, dtype=np.int64)
        nxt = np.roll(loop, -1)
        seg_a_list.append(xy[loop])
        seg_b_list.append(xy[nxt])
        vid_a_list.append(loop)
        vid_b_list.append(nxt)

    if not seg_a_list:
        return 0, np.empty((0, 2), dtype=np.float64)

    p1 = np.vstack(seg_a_list).astype(np.float64)
    p2 = np.vstack(seg_b_list).astype(np.float64)
    va = np.concatenate(vid_a_list)
    vb = np.concatenate(vid_b_list)
    n_seg = len(p1)
    if n_seg < 4:
        return 0, np.empty((0, 2), dtype=np.float64)

    xmin = np.minimum(p1[:, 0], p2[:, 0])
    xmax = np.maximum(p1[:, 0], p2[:, 0])
    ymin = np.minimum(p1[:, 1], p2[:, 1])
    ymax = np.maximum(p1[:, 1], p2[:, 1])

    total_hits = 0
    hit_pts: list[np.ndarray] = []
    chunk = 512

    for i0 in range(0, n_seg, chunk):
        i1 = min(i0 + chunk, n_seg)
        j0 = i0 + 1
        if j0 >= n_seg:
            break
        ix = np.arange(i0, i1)[:, None]
        jx = np.arange(j0, n_seg)[None, :]
        mask = (
            (jx > ix)
            & (xmin[i0:i1, None] <= xmax[None, j0:])
            & (xmax[i0:i1, None] >= xmin[None, j0:])
            & (ymin[i0:i1, None] <= ymax[None, j0:])
            & (ymax[i0:i1, None] >= ymin[None, j0:])
        )
        ii, jj = np.nonzero(mask)
        if ii.size == 0:
            continue
        ii = ii + i0
        jj = jj + j0

        shared = (
            (va[ii] == va[jj])
            | (va[ii] == vb[jj])
            | (vb[ii] == va[jj])
            | (vb[ii] == vb[jj])
        )
        ii = ii[~shared]
        jj = jj[~shared]
        if ii.size == 0:
            continue

        r = p2[ii] - p1[ii]
        s = p2[jj] - p1[jj]
        qp = p1[jj] - p1[ii]
        denom = r[:, 0] * s[:, 1] - r[:, 1] * s[:, 0]
        non_par = np.abs(denom) > 1e-12
        if not np.any(non_par):
            continue
        r = r[non_par]
        s = s[non_par]
        qp = qp[non_par]
        denom = denom[non_par]
        p1_sel = p1[ii[non_par]]

        t = (qp[:, 0] * s[:, 1] - qp[:, 1] * s[:, 0]) / denom
        u = (qp[:, 0] * r[:, 1] - qp[:, 1] * r[:, 0]) / denom
        eps = 1e-9
        cross = (t > eps) & (t < 1.0 - eps) & (u > eps) & (u < 1.0 - eps)
        n_cross = int(np.sum(cross))
        if n_cross > 0:
            total_hits += n_cross
            if len(hit_pts) < max_points:
                pts = p1_sel[cross] + t[cross, None] * r[cross]
                for pt in pts[: max_points - len(hit_pts)]:
                    hit_pts.append(pt)

    pts_arr = (
        np.asarray(hit_pts, dtype=np.float64)
        if hit_pts
        else np.empty((0, 2), dtype=np.float64)
    )
    return total_hits, pts_arr


def compute_jacobian_and_angle_metrics(
    verts_3d: np.ndarray,
    xy: np.ndarray,
    faces: np.ndarray,
    areas_3d: np.ndarray,
    areas_2d: np.ndarray,
) -> dict[str, Any]:
    """Compute per-triangle Jacobian singular values, conformal ratio,
    Symmetric Dirichlet energy, and corner angle errors (vectorized).
    """
    n_verts = len(xy)
    n_faces = len(faces)
    if n_faces == 0:
        return {
            "median_conformal_ratio": 1.0,
            "p95_conformal_ratio": 1.0,
            "mean_symmetric_dirichlet": 2.0,
            "mean_angle_error_deg": 0.0,
            "median_angle_error_deg": 0.0,
            "p95_angle_error_deg": 0.0,
            "vertex_angle_err": np.zeros(n_verts, dtype=np.float64),
            "corner_angle_errors": np.empty(0, dtype=np.float64),
        }

    p0 = verts_3d[faces[:, 0]].astype(np.float64)
    p1 = verts_3d[faces[:, 1]].astype(np.float64)
    p2 = verts_3d[faces[:, 2]].astype(np.float64)

    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    safe_l1 = np.where(l1 > 1e-12, l1, 1.0)
    x_hat = e1 / safe_l1[:, None]
    x2 = np.sum(e2 * x_hat, axis=1)
    e2_perp = e2 - x2[:, None] * x_hat
    y2 = np.linalg.norm(e2_perp, axis=1)

    u0 = xy[faces[:, 0]].astype(np.float64)
    u1 = xy[faces[:, 1]].astype(np.float64)
    u2 = xy[faces[:, 2]].astype(np.float64)
    du1 = u1 - u0
    du2 = u2 - u0

    valid = (l1 > 1e-12) & (y2 > 1e-12) & (areas_2d > 1e-12) & (areas_3d > 1e-12)

    if np.any(valid):
        inv_l1 = 1.0 / l1[valid]
        inv_y2 = 1.0 / y2[valid]
        x2_v = x2[valid]
        du1_v = du1[valid]
        du2_v = du2[valid]

        a = du1_v[:, 0] * inv_l1
        c = du1_v[:, 1] * inv_l1
        b = (du2_v[:, 0] - du1_v[:, 0] * x2_v * inv_l1) * inv_y2
        d = (du2_v[:, 1] - du1_v[:, 1] * x2_v * inv_l1) * inv_y2

        frob2 = a * a + b * b + c * c + d * d
        det = a * d - b * c
        pos_det = np.maximum(det, 1e-12)

        s_plus = np.sqrt(np.maximum(0.0, frob2 + 2.0 * pos_det))
        s_minus = np.sqrt(np.maximum(0.0, frob2 - 2.0 * pos_det))
        sigma1 = 0.5 * (s_plus + s_minus)
        sigma2 = np.maximum(0.5 * (s_plus - s_minus), 1e-12)

        conformal = sigma1 / sigma2
        sym_dir = 0.5 * frob2 * (1.0 + 1.0 / (pos_det * pos_det))
        sym_dir_clamped = np.minimum(sym_dir, 1e6)
        w = areas_3d[valid]
        mean_sd = float(np.sum(w * sym_dir_clamped) / np.sum(w))

        median_conf = float(np.median(conformal))
        p95_conf = float(np.percentile(conformal, 95))
    else:
        median_conf = float("nan")
        p95_conf = float("nan")
        mean_sd = float("nan")

    def _triangle_angles(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
        a_e = v1 - v0
        b_e = v2 - v0
        c_e = v2 - v1

        def _ang(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            nx = np.linalg.norm(x, axis=1)
            ny = np.linalg.norm(y, axis=1)
            denom = np.maximum(nx * ny, 1e-15)
            cos_v = np.clip(np.sum(x * y, axis=1) / denom, -1.0, 1.0)
            return np.arccos(cos_v)

        ang0 = _ang(a_e, b_e)
        ang1 = _ang(-a_e, c_e)
        ang2 = np.maximum(0.0, np.pi - ang0 - ang1)
        return np.column_stack([ang0, ang1, ang2])

    ang_3d = _triangle_angles(p0, p1, p2)
    ang_2d = _triangle_angles(u0, u1, u2)
    corner_err_deg = np.degrees(np.abs(ang_2d - ang_3d))

    v_sum = np.zeros(n_verts, dtype=np.float64)
    v_cnt = np.zeros(n_verts, dtype=np.float64)
    for c_idx in range(3):
        np.add.at(v_sum, faces[:, c_idx], corner_err_deg[:, c_idx])
        np.add.at(v_cnt, faces[:, c_idx], 1.0)
    vertex_angle_err = np.where(v_cnt > 0, v_sum / np.maximum(v_cnt, 1.0), 0.0)

    flat_err = corner_err_deg.ravel()
    return {
        "median_conformal_ratio": median_conf,
        "p95_conformal_ratio": p95_conf,
        "mean_symmetric_dirichlet": mean_sd,
        "mean_angle_error_deg": float(np.mean(flat_err)),
        "median_angle_error_deg": float(np.median(flat_err)),
        "p95_angle_error_deg": float(np.percentile(flat_err, 95)),
        "vertex_angle_err": vertex_angle_err,
        "corner_angle_errors": flat_err,
    }


def compute_kring_distortion(
    xy: np.ndarray,
    patch_vertices_3d: np.ndarray,
    patch_faces: np.ndarray,
    k: int = 2,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute both signed and magnitude k-ring geodesic distortion in one pass."""
    n_verts = len(xy)
    if n_verts == 0 or len(patch_faces) == 0:
        zeros = np.zeros(n_verts, dtype=np.float64)
        return zeros, zeros, 0.0

    k_rings, target_distances = compute_kring_geodesic_distances(
        patch_vertices_3d,
        patch_faces,
        k=k,
        correction=1.0 if k <= 2 else None,
        use_numba=True,
        tqdm_position=0,
    )

    counts = np.fromiter((len(r) for r in k_rings), dtype=np.int64, count=n_verts)
    total_pairs = int(counts.sum())
    if total_pairs == 0:
        zeros = np.zeros(n_verts, dtype=np.float64)
        return zeros, zeros, 0.0

    src = np.repeat(np.arange(n_verts), counts)
    nbr = np.concatenate(k_rings).astype(np.int64)
    tgt = np.concatenate(target_distances).astype(np.float64)

    d_2d = np.linalg.norm(xy[nbr] - xy[src], axis=1)

    sum_tgt = np.bincount(src, weights=tgt, minlength=n_verts)
    sum_abs = np.bincount(src, weights=np.abs(d_2d - tgt), minlength=n_verts)
    sum_d = np.bincount(src, weights=d_2d, minlength=n_verts)

    valid = sum_tgt > 0.0
    total_target = float(sum_tgt[valid].sum())
    mean_abs = (
        100.0 * float(sum_abs[valid].sum()) / total_target if total_target > 0 else 0.0
    )

    abs_dist = np.zeros(n_verts, dtype=np.float64)
    signed_dist = np.zeros(n_verts, dtype=np.float64)
    abs_dist[valid] = 100.0 * sum_abs[valid] / sum_tgt[valid]
    signed_dist[valid] = 100.0 * (sum_d[valid] - sum_tgt[valid]) / sum_tgt[valid]

    return signed_dist, abs_dist, mean_abs


def evaluate_qc_checks(
    metrics: dict[str, Any], has_flatmap: bool = True
) -> tuple[str, list[dict[str, str]]]:
    """Evaluate scientific QC gates and compute overall status (pass/warn/fail)."""
    checks: list[dict[str, str]] = []

    euler = metrics.get("euler_characteristic")
    if euler is not None:
        if euler == 1:
            checks.append(
                {
                    "name": "Disk Topology",
                    "status": "pass",
                    "value": f"χ = {euler}",
                    "detail": "Euler characteristic is 1 (topological disk).",
                    "what": "Euler characteristic χ = V − E + F verifies the cut cortical patch is homeomorphic to a topological disk.",
                    "thresholds": "PASS: χ = 1  ·  FAIL: χ ≠ 1",
                    "guidance": "A surface must be a topological disk (no handles, holes, or disconnected islands) to flatten cleanly onto a plane.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Disk Topology",
                    "status": "fail",
                    "value": f"χ = {euler}",
                    "detail": "Expected χ = 1 for a disk; check cuts or holes.",
                    "what": "Euler characteristic χ = V − E + F verifies the cut cortical patch is homeomorphic to a topological disk.",
                    "thresholds": "PASS: χ = 1  ·  FAIL: χ ≠ 1",
                    "guidance": "χ ≠ 1 indicates topological holes, handles, or disconnected pieces. Inspect the 3D cuts for incomplete connections or stray islands.",
                }
            )

    n_loops = metrics.get("n_boundary_loops")
    if n_loops is not None:
        if n_loops == 1:
            checks.append(
                {
                    "name": "Boundary Loops",
                    "status": "pass",
                    "value": "1 loop",
                    "detail": "Single continuous outer boundary.",
                    "what": "Counts closed boundary edge loops along the patch perimeter.",
                    "thresholds": "PASS: 1 loop  ·  WARN: > 1 loops  ·  FAIL: 0 loops",
                    "guidance": "A valid disk patch has exactly 1 outer boundary loop formed by the medial wall and cuts.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Boundary Loops",
                    "status": "warn" if n_loops > 1 else "fail",
                    "value": f"{n_loops} loops",
                    "detail": "Expected 1 loop; extra loops indicate holes.",
                    "what": "Counts closed boundary edge loops along the patch perimeter.",
                    "thresholds": "PASS: 1 loop  ·  WARN: > 1 loops  ·  FAIL: 0 loops",
                    "guidance": "Multiple loops mean internal holes remain inside the patch (e.g., an unattached cut or tiny puncture).",
                }
            )

    n_comp = metrics.get("n_components")
    if n_comp is not None and n_comp != 1:
        checks.append(
            {
                "name": "Connectivity",
                "status": "fail",
                "value": f"{n_comp} components",
                "detail": "Patch is disconnected.",
                "what": "Counts graph-connected components of the patch mesh.",
                "thresholds": "PASS: 1 component  ·  FAIL: ≠ 1",
                "guidance": "One of the cuts completely severed a piece of cortex. Check the 3D cut overlay to find where the patch split.",
            }
        )

    if has_flatmap:
        n_flipped = metrics.get("n_flipped", 0)
        flipped_pct = metrics.get("flipped_pct", 0.0)
        if n_flipped == 0:
            checks.append(
                {
                    "name": "Injectivity (Flips)",
                    "status": "pass",
                    "value": "0 flips",
                    "detail": "Strictly flip-free (bijective locally).",
                    "what": "Counts 2D triangles whose signed area is negative (inverted / folded over).",
                    "thresholds": "PASS: ≤ 0.05%  ·  WARN: 0.05–0.5%  ·  FAIL: > 0.5%",
                    "guidance": "Zero flipped triangles guarantees a strictly locally injective 2D parameterization with no local folds.",
                }
            )
        elif flipped_pct <= 0.05:
            checks.append(
                {
                    "name": "Injectivity (Flips)",
                    "status": "pass",
                    "value": f"{n_flipped} ({flipped_pct:.3f}%)",
                    "detail": "Negligible flipped faces (≤ 0.05%).",
                    "what": "Counts 2D triangles whose signed area is negative (inverted / folded over).",
                    "thresholds": "PASS: ≤ 0.05%  ·  WARN: 0.05–0.5%  ·  FAIL: > 0.5%",
                    "guidance": "Very few isolated flips (≤ 0.05%). Click 'Focus Flip' in the interactive 2D viewer to inspect their location.",
                }
            )
        elif flipped_pct <= 0.5:
            checks.append(
                {
                    "name": "Injectivity (Flips)",
                    "status": "warn",
                    "value": f"{n_flipped} ({flipped_pct:.2f}%)",
                    "detail": "Moderate flipped triangles (0.05–0.5%).",
                    "what": "Counts 2D triangles whose signed area is negative (inverted / folded over).",
                    "thresholds": "PASS: ≤ 0.05%  ·  WARN: 0.05–0.5%  ·  FAIL: > 0.5%",
                    "guidance": "Clustered flips may distort local maps. Use 'Focus Flip' to inspect, or re-run with a strictly injective solver.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Injectivity (Flips)",
                    "status": "fail",
                    "value": f"{n_flipped} ({flipped_pct:.2f}%)",
                    "detail": "High flipped-triangle rate (> 0.5%).",
                    "what": "Counts 2D triangles whose signed area is negative (inverted / folded over).",
                    "thresholds": "PASS: ≤ 0.05%  ·  WARN: 0.05–0.5%  ·  FAIL: > 0.5%",
                    "guidance": "Large folded region detected. Verify cut topology and re-run with flip-free initialization or a strictly injective solver.",
                }
            )

        n_cross = metrics.get("n_boundary_self_intersections", 0)
        if n_cross == 0:
            checks.append(
                {
                    "name": "Boundary Overlap",
                    "status": "pass",
                    "value": "0 crossings",
                    "detail": "No 2D boundary self-intersections detected.",
                    "what": "Detects pairs of non-adjacent outer boundary edges that cross each other in 2D.",
                    "thresholds": "PASS: 0 crossings  ·  WARN: 1–5  ·  FAIL: > 5",
                    "guidance": "Zero crossings confirms no global lobe overlap or boundary pinch in the 2D flatmap.",
                }
            )
        else:
            checks.append(
                {
                    "name": "Boundary Overlap",
                    "status": "warn" if n_cross <= 5 else "fail",
                    "value": f"{n_cross} crossings",
                    "detail": "Boundary self-intersects (global overlap).",
                    "what": "Detects pairs of non-adjacent outer boundary edges that cross each other in 2D.",
                    "thresholds": "PASS: 0 crossings  ·  WARN: 1–5  ·  FAIL: > 5",
                    "guidance": "Even with 0 flipped triangles, opposite banks of a tight cut notch can touch or slightly overlap (marked with magenta × on the flatmap). Usually benign if 1–2 at a cut tip; check the full-res view.",
                }
            )

        dist_err = metrics.get("solver_distance_error")
        if dist_err is None:
            dist_err = metrics.get("log_distance_error")
        dist_label = "Solver Distance Err"
        dist_what = "Mean relative % error between 2D Euclidean and 3D geodesic distances reported by the flattening solver."
        if dist_err is None:
            dist_err = metrics.get("mean_abs_distortion")
            dist_label = "2-ring Distance Err"
            dist_what = "Mean relative % error 100·|d₂D − d₃D|/d₃D measured across all 2-ring vertex neighborhoods."
        if dist_err is not None and np.isfinite(dist_err):
            if dist_err < 18.0:
                st = "pass"
                det = "Good geodesic distance preservation (< 18%)."
            elif dist_err < 25.0:
                st = "warn"
                det = "Elevated distance distortion (18–25%)."
            else:
                st = "fail"
                det = "High distance distortion (≥ 25%)."
            checks.append(
                {
                    "name": dist_label,
                    "status": st,
                    "value": f"{dist_err:.2f}%",
                    "detail": det,
                    "what": dist_what,
                    "thresholds": "PASS: < 18%  ·  WARN: 18–25%  ·  FAIL: ≥ 25%",
                    "guidance": "Typical whole-hemisphere cortical flatmaps achieve ~10–16% mean geodesic distance error due to intrinsic Gaussian curvature.",
                }
            )

        med_area = metrics.get("median_abs_log2_area_ratio")
        if med_area is not None and np.isfinite(med_area):
            if med_area < 0.5:
                st = "pass"
                det = "Well-preserved local surface area (median |log₂| < 0.5)."
            elif med_area < 1.0:
                st = "warn"
                det = "Moderate local area distortion (0.5–1.0)."
            else:
                st = "fail"
                det = "Severe local area distortion (≥ 1.0, >2× median)."
            checks.append(
                {
                    "name": "Area Preservation",
                    "status": st,
                    "value": f"{med_area:.2f} |log₂|",
                    "detail": det,
                    "what": "Median |log₂(A₂D / A₃D)| across all triangles; 0.0 is exact area preservation and 1.0 means a 2× expansion or ½× compression.",
                    "thresholds": "PASS: < 0.5  ·  WARN: 0.5–1.0  ·  FAIL: ≥ 1.0",
                    "guidance": "Low |log₂| ensures cortical regions occupy faithful relative surface area on the 2D flatmap.",
                }
            )

    statuses = {c["status"] for c in checks}
    if "fail" in statuses:
        overall = "fail"
    elif "warn" in statuses:
        overall = "warn"
    else:
        overall = "pass"
    return overall, checks


def compute_flatmap_metrics(
    flat_patch_path: str | Path,
    surface_path: str | Path,
    *,
    xy_override: np.ndarray | None = None,
    solver_metrics: dict[str, Any] | None = None,
    return_arrays: bool = False,
) -> dict[str, Any]:
    """Compute standardized topology and 2D flatmap distortion metrics.

    Parameters
    ----------
    flat_patch_path : str or Path
        Path to the 2D flat patch file.
    surface_path : str or Path
        Path to the 3D base surface file (e.g., ``lh.fiducial``).
    xy_override : ndarray of shape (V, 2), optional
        Pre-aligned 2D coordinates to evaluate (rigid SO(2) transforms preserve
        all scalar metrics). If None, reads from ``flat_patch_path``.
    solver_metrics : dict, optional
        Optional solver-reported scalars such as ``solver_distance_error``,
        ``distance_optimal_scale``, or ``flipped_init``.
    return_arrays : bool, default=False
        If True, also include per-vertex and per-face arrays under ``arrays``
        for downstream report visualization.

    Returns
    -------
    dict
        Dictionary with ``metrics``, ``qc_status``, ``qc_checks``, and
        (when ``return_arrays=True``) ``arrays``.
    """
    base_vertices, base_faces = read_surface(os.fspath(surface_path))
    flat_vertices, orig_indices, is_border = read_patch(os.fspath(flat_patch_path))
    xy = (
        np.asarray(xy_override, dtype=np.float64)
        if xy_override is not None
        else flat_vertices[:, :2].astype(np.float64)
    )

    patch_faces = extract_patch_faces(base_faces, orig_indices)
    metrics, boundary_loops = compute_topology_metrics(
        n_vertices=len(orig_indices),
        faces=patch_faces,
        n_full_vertices=len(base_vertices),
        n_full_faces=len(base_faces),
    )

    patch_vertices_3d = base_vertices[orig_indices].astype(np.float64)
    areas_2d = compute_triangle_areas_2d(xy, patch_faces)
    n_faces = len(patch_faces)
    if n_faces > 0:
        e1_3d = (
            patch_vertices_3d[patch_faces[:, 1]] - patch_vertices_3d[patch_faces[:, 0]]
        )
        e2_3d = (
            patch_vertices_3d[patch_faces[:, 2]] - patch_vertices_3d[patch_faces[:, 0]]
        )
        areas_3d = 0.5 * np.linalg.norm(np.cross(e1_3d, e2_3d), axis=1)
    else:
        areas_3d = np.empty(0, dtype=np.float64)

    flipped_mask = areas_2d < 0
    n_flipped = int(np.sum(flipped_mask))
    flipped_pct = 100.0 * n_flipped / n_faces if n_faces > 0 else 0.0
    mean_a2d = float(np.mean(np.abs(areas_2d))) if n_faces > 0 else 0.0
    n_degenerate = int(
        np.sum((areas_2d >= 0) & (areas_2d <= max(1e-12, 1e-8 * mean_a2d)))
    )

    area_3d_total = float(np.sum(areas_3d))
    area_2d_total = float(np.sum(areas_2d[areas_2d > 0]))
    global_area_ratio = (
        area_2d_total / area_3d_total if area_3d_total > 0 else float("nan")
    )

    valid_area = (areas_2d > 1e-12) & (areas_3d > 1e-12)
    if np.any(valid_area):
        log2_area = np.log2(areas_2d[valid_area] / areas_3d[valid_area])
        med_log2_area = float(np.median(log2_area))
        med_abs_log2_area = float(np.median(np.abs(log2_area)))
        p95_abs_log2_area = float(np.percentile(np.abs(log2_area), 95))
        pct_within_2x = float(100.0 * np.mean(np.abs(log2_area) <= 1.0))
    else:
        log2_area = np.empty(0, dtype=np.float64)
        med_log2_area = float("nan")
        med_abs_log2_area = float("nan")
        p95_abs_log2_area = float("nan")
        pct_within_2x = 0.0

    if n_faces > 0:
        u_edges = igl.edges(patch_faces.astype(np.int64))
        l3 = np.linalg.norm(
            patch_vertices_3d[u_edges[:, 1]] - patch_vertices_3d[u_edges[:, 0]],
            axis=1,
        )
        l2 = np.linalg.norm(xy[u_edges[:, 1]] - xy[u_edges[:, 0]], axis=1)
        pos_e = l3 > 1e-12
        if np.any(pos_e):
            e_ratio = l2[pos_e] / l3[pos_e]
            e_med = float(np.median(e_ratio))
            e_p05, e_p25, e_p75, e_p95 = [
                float(x) for x in np.percentile(e_ratio, [5, 25, 75, 95])
            ]
            e_iqr = e_p75 - e_p25
        else:
            e_med = e_iqr = e_p05 = e_p95 = float("nan")
    else:
        e_med = e_iqr = e_p05 = e_p95 = float("nan")

    signed_dist, abs_dist, mean_abs_dist = compute_kring_distortion(
        xy, patch_vertices_3d, patch_faces, k=2
    )
    jac = compute_jacobian_and_angle_metrics(
        patch_vertices_3d, xy, patch_faces, areas_3d, areas_2d
    )
    n_cross, crossing_pts = compute_boundary_self_intersections(xy, boundary_loops)

    metrics.update(
        {
            "n_flipped": n_flipped,
            "flipped_pct": flipped_pct,
            "n_degenerate": n_degenerate,
            "n_boundary_self_intersections": n_cross,
            "area_3d": area_3d_total,
            "area_2d": area_2d_total,
            "global_area_ratio": global_area_ratio,
            "median_log2_area_ratio": med_log2_area,
            "median_abs_log2_area_ratio": med_abs_log2_area,
            "p95_abs_log2_area_ratio": p95_abs_log2_area,
            "pct_within_2x_area": pct_within_2x,
            "mean_abs_distortion": float(mean_abs_dist),
            "median_abs_distortion": float(np.median(abs_dist))
            if abs_dist.size
            else 0.0,
            "p95_abs_distortion": float(np.percentile(abs_dist, 95))
            if abs_dist.size
            else 0.0,
            "mean_signed_distortion": float(np.mean(signed_dist))
            if signed_dist.size
            else 0.0,
            "median_signed_distortion": float(np.median(signed_dist))
            if signed_dist.size
            else 0.0,
            "edge_ratio_median": e_med,
            "edge_ratio_iqr": e_iqr,
            "edge_ratio_p05": e_p05,
            "edge_ratio_p95": e_p95,
            "median_conformal_ratio": jac["median_conformal_ratio"],
            "p95_conformal_ratio": jac["p95_conformal_ratio"],
            "mean_symmetric_dirichlet": jac["mean_symmetric_dirichlet"],
            "mean_angle_error_deg": jac["mean_angle_error_deg"],
            "median_angle_error_deg": jac["median_angle_error_deg"],
            "p95_angle_error_deg": jac["p95_angle_error_deg"],
        }
    )

    if solver_metrics:
        for k, v in solver_metrics.items():
            if v is not None:
                metrics[k] = v
                if k == "log_distance_error" and "solver_distance_error" not in metrics:
                    metrics["solver_distance_error"] = v

    qc_status, qc_checks = evaluate_qc_checks(metrics, has_flatmap=True)

    result: dict[str, Any] = {
        "metrics": metrics,
        "qc_status": qc_status,
        "qc_checks": qc_checks,
    }
    if return_arrays:
        face_log2 = np.zeros(n_faces, dtype=np.float64)
        face_log2[valid_area] = np.clip(log2_area, -4.0, 4.0)
        v_ar_num = np.zeros(len(xy), dtype=np.float64)
        v_ar_den = np.zeros(len(xy), dtype=np.float64)
        w_f = np.where(valid_area, areas_3d, 0.0)
        for c_idx in range(3):
            np.add.at(v_ar_num, patch_faces[:, c_idx], w_f * face_log2)
            np.add.at(v_ar_den, patch_faces[:, c_idx], w_f)
        vertex_area_log2 = np.where(
            v_ar_den > 0, v_ar_num / np.maximum(v_ar_den, 1e-12), 0.0
        )

        result["arrays"] = {
            "base_vertices": base_vertices,
            "base_faces": base_faces,
            "xy": xy,
            "orig_indices": orig_indices,
            "is_border": is_border,
            "patch_faces": patch_faces,
            "boundary_loops": boundary_loops,
            "areas_2d": areas_2d,
            "areas_3d": areas_3d,
            "flipped_mask": flipped_mask,
            "log2_area": log2_area,
            "vertex_area_log2": vertex_area_log2,
            "signed_dist": signed_dist,
            "abs_dist": abs_dist,
            "vertex_angle_err": jac["vertex_angle_err"],
            "corner_angle_errors": jac["corner_angle_errors"],
            "crossing_pts": crossing_pts,
        }
    return result


# =============================================================================
# Sidecar Paths & I/O (.metrics.tsv / .metrics.json)
# =============================================================================


def metrics_sidecar_paths(flat_patch_path: str | Path) -> tuple[Path, Path]:
    """Return ``(tsv_path, json_path)`` sidecar paths next to a flat patch."""
    p = Path(flat_patch_path)
    name = p.name
    if name.endswith(".patch.3d"):
        stem = name[: -len(".patch.3d")]
    elif name.endswith(".3d"):
        stem = name[: -len(".3d")]
    else:
        stem = name
    return p.parent / f"{stem}.metrics.tsv", p.parent / f"{stem}.metrics.json"


def _format_tsv_value(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, (bool, np.bool_)):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return "" if not math.isfinite(f) else repr(f)
    return str(val)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not math.isfinite(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_metrics_sidecars(
    flat_patch_path: str | Path,
    *,
    metrics: dict[str, Any],
    qc_status: str,
    qc_checks: list[dict[str, str]],
    backend: str,
    backend_label: str,
    preset: str = "default",
    config_dict: dict[str, Any] | None = None,
    subject: str | None = None,
    hemi: str | None = None,
    elapsed_seconds: float | None = None,
    files: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Write ``<stem>.metrics.tsv`` and ``<stem>.metrics.json`` next to a flat patch."""
    tsv_path, json_path = metrics_sidecar_paths(flat_patch_path)
    if tsv_path.is_symlink() or json_path.is_symlink():
        raise ValueError(
            f"Refusing to write metrics sidecar through symlink: {tsv_path} / {json_path}"
        )
    tsv_path.parent.mkdir(parents=True, exist_ok=True)

    target_mode: int | None = None
    try:
        if os.path.isfile(flat_patch_path):
            target_mode = stat.S_IMODE(os.stat(flat_patch_path).st_mode)
    except OSError:
        target_mode = None

    row_data: dict[str, Any] = {
        "subject": subject,
        "hemi": hemi,
        "backend": backend,
        "preset": preset,
        "qc_status": qc_status,
        "elapsed_seconds": elapsed_seconds,
        **metrics,
    }

    payload = {
        "autoflatten_version": AUTOFLATTEN_VERSION,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "subject": subject,
        "hemi": hemi,
        "backend": backend,
        "backend_label": backend_label,
        "preset": preset,
        "qc_status": qc_status,
        "elapsed_seconds": elapsed_seconds,
        "files": files or {"flat_patch_path": os.fspath(flat_patch_path)},
        "config": config_dict or {},
        "metrics": metrics,
        "qc_checks": qc_checks,
    }

    def _atomic_write_text(dest: Path, writer_fn) -> None:
        fd, tmp_name = tempfile.mkstemp(
            dir=str(dest.parent), prefix=f".{dest.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
                writer_fn(f)
            if target_mode is not None:
                os.chmod(tmp_name, target_mode)
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

    def _write_tsv(f) -> None:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(METRICS_TSV_COLUMNS)
        writer.writerow(
            [_format_tsv_value(row_data.get(col)) for col in METRICS_TSV_COLUMNS]
        )

    _atomic_write_text(tsv_path, _write_tsv)
    _atomic_write_text(json_path, lambda f: json.dump(_json_safe(payload), f, indent=2))

    return str(tsv_path), str(json_path)


def read_metrics_sidecar(flat_patch_path: str | Path) -> dict[str, Any] | None:
    """Load the ``.metrics.json`` sidecar associated with a flat patch if present."""
    _, json_path = metrics_sidecar_paths(flat_patch_path)
    if not json_path.is_file():
        return None
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


__all__ = [
    "METRICS_TSV_COLUMNS",
    "compute_boundary_self_intersections",
    "compute_flatmap_metrics",
    "compute_jacobian_and_angle_metrics",
    "compute_kring_distortion",
    "compute_topology_metrics",
    "compute_triangle_areas_2d",
    "evaluate_qc_checks",
    "metrics_sidecar_paths",
    "read_metrics_sidecar",
    "write_metrics_sidecars",
]
