"""Rapid Injective Geodesic-ARAP (RIGA) cortical surface flattening.

Implements a three-stage second-order solver that flattens cortical patches
in a few seconds with zero flipped triangles:

1. **Tutte initialization**: Positive-clamped cotangent harmonic map onto a
   convex circle (strictly injective even with obtuse triangles).
2. **Stage 1 (Global unfolding)**: Exact Schur-complement block elimination of
   the sparse triangle-Jacobian ARAP operator coupled to multi-scale Sammon
   geodesic stress against cut-safe stratified geodesic landmarks, accelerated
   with safeguarded Anderson extrapolation.
3. **Stage 2 (Local relaxation & untangling)**: Rim-boosted, area-normalized
   local ARAP with mass-weighted macro tether, followed by Garanzha et al.
   (SIGGRAPH 2021) regularized subpatch untangling to guarantee ``0`` flips.
4. **Stage 3 (Flip-free Sobolev polish)**: Preconditioned L-BFGS reusing the
   Stage-2 sparse Cholesky factor with Rayleigh-quotient Barzilai-Borwein
   scaling, scale-symmetric Power-2 Symmetric Dirichlet energy, and exact
   closed-form per-triangle flip-free step bounds, followed by proper-rotation
   FreeSurfer orientation alignment and optimal geodesic scaling.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, fields
from typing import Callable, Optional

import igl
import numba
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp
from numba import njit, prange

from .algorithm import (
    _emit_snapshot,
    _wrap_callback,
    count_boundary_loops,
    freesurfer_projection,
    remove_isolated_vertices,
    remove_small_components,
    validate_topology,
)
from .distance import _build_adj_csr, _optimal_scale_grid
from .energy import compute_3d_surface_area
from .init import scale_to_area
from ..freesurfer import extract_patch_faces, read_patch, read_surface, write_patch


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class RigaConfig:
    """Configuration for the RIGA (Rapid Injective Geodesic-ARAP) flattener."""

    n_boundary_landmarks: int = 16
    n_interior_landmarks: int = 24
    graph_distance_correction: float = 1.078
    tutte_min_cot_weight: float = 0.05
    stage1_geo_ratio: float = 0.030
    stage1_iters: int = 14
    stage2_tether_weight: float = 150.0
    stage2_iters: int = 10
    rim_boost_amplitude: float = 2.5
    rim_boost_decay_hops: float = 4.5
    stage3_symdir_weight: float = 0.18
    stage3_symdir_quad_weight: float = 0.35
    stage3_iters: int = 12
    anderson_memory: int = 5
    lbfgs_memory: int = 8
    untangle_max_passes: int = 6
    strict_topology: bool = True
    align_orientation: bool = True
    distance_optimal_scale: bool = True
    n_jobs: int = -1
    verbose: bool = True

    @classmethod
    def fast(cls) -> "RigaConfig":
        """Return a faster preset with slightly fewer landmarks and iterations."""
        return cls(
            n_boundary_landmarks=12,
            n_interior_landmarks=16,
            stage1_iters=10,
            stage2_iters=7,
            stage3_iters=8,
        )

    def to_dict(self) -> dict:
        """Convert configuration to a JSON-serializable dictionary."""
        return asdict(self)

    def to_json_file(self, path: str) -> None:
        """Save configuration to a JSON file."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: dict) -> "RigaConfig":
        """Create configuration from a dictionary, ignoring unknown keys."""
        valid = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    @classmethod
    def from_json_file(cls, path: str) -> "RigaConfig":
        """Load configuration from a JSON file."""
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))


# =============================================================================
# Numba Kernels (cached module-level functions)
# =============================================================================


@njit(parallel=True, cache=True)
def parallel_dijkstra_landmarks(
    indptr: np.ndarray,
    indices: np.ndarray,
    weights: np.ndarray,
    landmarks: np.ndarray,
) -> np.ndarray:
    """Run binary min-heap Dijkstra in parallel from each landmark vertex."""
    n_l = len(landmarks)
    n_v = len(indptr) - 1
    cap = max(len(indices) + n_v + 16, n_v * 4)
    out = np.empty((n_l, n_v), dtype=np.float32)

    for li in prange(n_l):
        src = landmarks[li]
        dist = np.full(n_v, 1e30, dtype=np.float64)
        dist[src] = 0.0
        h_d = np.empty(cap, dtype=np.float64)
        h_v = np.empty(cap, dtype=np.int32)
        h_d[0] = 0.0
        h_v[0] = src
        h_sz = 1

        while h_sz > 0:
            d = h_d[0]
            u = h_v[0]
            h_sz -= 1
            if h_sz > 0:
                ld = h_d[h_sz]
                lv = h_v[h_sz]
                pos = 0
                while True:
                    left = 2 * pos + 1
                    if left >= h_sz:
                        break
                    right = left + 1
                    best = right if (right < h_sz and h_d[right] < h_d[left]) else left
                    if h_d[best] < ld:
                        h_d[pos] = h_d[best]
                        h_v[pos] = h_v[best]
                        pos = best
                    else:
                        break
                h_d[pos] = ld
                h_v[pos] = lv
            if d > dist[u]:
                continue
            for j in range(indptr[u], indptr[u + 1]):
                nb = indices[j]
                nd = d + weights[j]
                if nd < dist[nb]:
                    dist[nb] = nd
                    pos = h_sz
                    h_sz += 1
                    while pos > 0:
                        par = (pos - 1) >> 1
                        if nd < h_d[par]:
                            h_d[pos] = h_d[par]
                            h_v[pos] = h_v[par]
                            pos = par
                        else:
                            break
                    h_d[pos] = nd
                    h_v[pos] = nb

        for v in range(n_v):
            out[li, v] = np.float32(dist[v])
    return out


@njit(parallel=True, cache=True)
def precompute_arap_frames(
    v3d: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle local 2D orthonormal inverse frames and areas."""
    n_f = len(faces)
    m00 = np.empty(n_f, dtype=np.float64)
    m01 = np.empty(n_f, dtype=np.float64)
    m11 = np.empty(n_f, dtype=np.float64)
    areas = np.empty(n_f, dtype=np.float64)

    for t in prange(n_f):
        i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
        e1x = v3d[i1, 0] - v3d[i0, 0]
        e1y = v3d[i1, 1] - v3d[i0, 1]
        e1z = v3d[i1, 2] - v3d[i0, 2]
        e2x = v3d[i2, 0] - v3d[i0, 0]
        e2y = v3d[i2, 1] - v3d[i0, 1]
        e2z = v3d[i2, 2] - v3d[i0, 2]

        x10 = max(np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z), 1e-15)
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        area = max(0.5 * np.sqrt(cx * cx + cy * cy + cz * cz), 1e-15)

        x20 = (e1x * e2x + e1y * e2y + e1z * e2z) / x10
        y20 = max(2.0 * area / x10, 1e-15)

        m00[t] = 1.0 / x10
        m01[t] = -x20 / (x10 * y20)
        m11[t] = 1.0 / y20
        areas[t] = area

    return m00, m01, m11, areas


@njit(parallel=True, cache=True)
def build_exact_jacobian_laplacian_coo(
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    weighted_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact P1 cotangent/Jacobian stiffness matrix triplets."""
    n_f = len(faces)
    rows = np.empty(n_f * 9, dtype=np.int32)
    cols = np.empty(n_f * 9, dtype=np.int32)
    vals = np.empty(n_f * 9, dtype=np.float64)

    for t in prange(n_f):
        a = weighted_areas[t]
        g1x = m00[t]
        g1y = m01[t]
        g2x = 0.0
        g2y = m11[t]
        g0x = -g1x
        g0y = -(g1y + g2y)
        gx = (g0x, g1x, g2x)
        gy = (g0y, g1y, g2y)
        idx = (faces[t, 0], faces[t, 1], faces[t, 2])
        base = t * 9
        k = 0
        for p in range(3):
            for q in range(3):
                rows[base + k] = idx[p]
                cols[base + k] = idx[q]
                vals[base + k] = a * (gx[p] * gx[q] + gy[p] * gy[q])
                k += 1

    return rows, cols, vals


@njit(parallel=True, cache=True)
def compute_mm_rhs_parallel(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    landmarks: np.ndarray,
    is_lm_idx: np.ndarray,
    geo_dists: np.ndarray,
    w_mat: np.ndarray,
    lam_geo: float,
    buf_chunks: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute Stage-1 coupled ARAP + landmark Sammon majorizer energy and RHS."""
    n_v = len(uv)
    n_f = len(faces)
    n_l = len(landmarks)
    n_c = buf_chunks.shape[0]
    buf_chunks[:, :, :] = 0.0
    e_arap_c = np.zeros(n_c, dtype=np.float64)
    chunk_sz = (n_f + n_c - 1) // n_c

    for c_id in prange(n_c):
        t_start = c_id * chunk_sz
        t_end = min(n_f, t_start + chunk_sz)
        ea = 0.0
        loc = buf_chunks[c_id]
        for t in range(t_start, t_end):
            a = w_areas[t]
            i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
            dx1 = uv[i1, 0] - uv[i0, 0]
            dy1 = uv[i1, 1] - uv[i0, 1]
            dx2 = uv[i2, 0] - uv[i0, 0]
            dy2 = uv[i2, 1] - uv[i0, 1]
            j00 = dx1 * m00[t]
            j01 = dx1 * m01[t] + dx2 * m11[t]
            j10 = dy1 * m00[t]
            j11 = dy1 * m01[t] + dy2 * m11[t]

            # Closest SO(2) rotation R = [[c, -s], [s, c]] via 2D polar projection.
            uc = j00 + j11
            us = j10 - j01
            rn = np.sqrt(uc * uc + us * us)
            if rn > 1e-15:
                c = uc / rn
                s = us / rn
            else:
                c = 1.0
                s = 0.0

            d00 = j00 - c
            d01 = j01 + s
            d10 = j10 - s
            d11 = j11 - c
            ea += 0.5 * a * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11)

            g1x = m00[t]
            g1y = m01[t]
            g2y = m11[t]
            r1x = a * (c * g1x - s * g1y)
            r1y = a * (s * g1x + c * g1y)
            r2x = a * (-s * g2y)
            r2y = a * (c * g2y)
            loc[i1, 0] += r1x
            loc[i1, 1] += r1y
            loc[i2, 0] += r2x
            loc[i2, 1] += r2y
            loc[i0, 0] -= r1x + r2x
            loc[i0, 1] -= r1y + r2y
        e_arap_c[c_id] = ea

    rhs = np.empty((n_v, 2), dtype=np.float64)
    for v in prange(n_v):
        sx0 = 0.0
        sy0 = 0.0
        for c_id in range(n_c):
            sx0 += buf_chunks[c_id, v, 0]
            sy0 += buf_chunks[c_id, v, 1]
        if is_lm_idx[v] < 0:
            vx = uv[v, 0]
            vy = uv[v, 1]
            for li in range(n_l):
                w = lam_geo * w_mat[li, v]
                s = landmarks[li]
                dx = vx - uv[s, 0]
                dy = vy - uv[s, 1]
                d = np.sqrt(dx * dx + dy * dy)
                if d > 1e-12:
                    fac = w * (float(geo_dists[li, v]) / d)
                    sx0 += fac * dx
                    sy0 += fac * dy
        rhs[v, 0] = sx0
        rhs[v, 1] = sy0

    rhs_lm_part = np.zeros((n_l, 2), dtype=np.float64)
    e_per_lm = np.zeros(n_l, dtype=np.float64)
    for li in prange(n_l):
        s = landmarks[li]
        sx = uv[s, 0]
        sy = uv[s, 1]
        rsx = 0.0
        rsy = 0.0
        eg = 0.0
        for v in range(n_v):
            lm_j = is_lm_idx[v]
            if lm_j == li:
                continue
            w = lam_geo * w_mat[li, v]
            tgt = float(geo_dists[li, v])
            dx = uv[v, 0] - sx
            dy = uv[v, 1] - sy
            d = np.sqrt(dx * dx + dy * dy)
            diff = d - tgt
            if lm_j < 0 or lm_j > li:
                eg += 0.5 * w * diff * diff
            if d > 1e-12:
                fac = w * (tgt / d)
                rsx -= fac * dx
                rsy -= fac * dy
        rhs_lm_part[li, 0] = rsx
        rhs_lm_part[li, 1] = rsy
        e_per_lm[li] = eg

    for li in range(n_l):
        s = landmarks[li]
        rhs[s, 0] += rhs_lm_part[li, 0]
        rhs[s, 1] += rhs_lm_part[li, 1]

    return np.sum(e_arap_c) + np.sum(e_per_lm), rhs


@njit(parallel=True, cache=True)
def compute_arap_rhs_parallel(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    mu_m: np.ndarray,
    uv_macro: np.ndarray,
    buf_chunks: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute Stage-2 tethered local ARAP energy and linear-solve RHS."""
    n_v = len(uv)
    n_f = len(faces)
    n_c = buf_chunks.shape[0]
    buf_chunks[:, :, :] = 0.0
    e_arap_c = np.zeros(n_c, dtype=np.float64)
    chunk_sz = (n_f + n_c - 1) // n_c

    for c_id in prange(n_c):
        t_start = c_id * chunk_sz
        t_end = min(n_f, t_start + chunk_sz)
        ea = 0.0
        loc = buf_chunks[c_id]
        for t in range(t_start, t_end):
            a = w_areas[t]
            i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
            dx1 = uv[i1, 0] - uv[i0, 0]
            dy1 = uv[i1, 1] - uv[i0, 1]
            dx2 = uv[i2, 0] - uv[i0, 0]
            dy2 = uv[i2, 1] - uv[i0, 1]
            j00 = dx1 * m00[t]
            j01 = dx1 * m01[t] + dx2 * m11[t]
            j10 = dy1 * m00[t]
            j11 = dy1 * m01[t] + dy2 * m11[t]

            uc = j00 + j11
            us = j10 - j01
            rn = np.sqrt(uc * uc + us * us)
            if rn > 1e-15:
                c = uc / rn
                s = us / rn
            else:
                c = 1.0
                s = 0.0

            d00 = j00 - c
            d01 = j01 + s
            d10 = j10 - s
            d11 = j11 - c
            ea += 0.5 * a * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11)

            g1x = m00[t]
            g1y = m01[t]
            g2y = m11[t]
            r1x = a * (c * g1x - s * g1y)
            r1y = a * (s * g1x + c * g1y)
            r2x = a * (-s * g2y)
            r2y = a * (c * g2y)
            loc[i1, 0] += r1x
            loc[i1, 1] += r1y
            loc[i2, 0] += r2x
            loc[i2, 1] += r2y
            loc[i0, 0] -= r1x + r2x
            loc[i0, 1] -= r1y + r2y
        e_arap_c[c_id] = ea

    rhs = np.empty((n_v, 2), dtype=np.float64)
    e_teth_c = np.zeros(n_c, dtype=np.float64)
    v_chunk = (n_v + n_c - 1) // n_c
    for c_id in prange(n_c):
        vs = c_id * v_chunk
        ve = min(n_v, vs + v_chunk)
        eth = 0.0
        for v in range(vs, ve):
            mv = mu_m[v]
            dx = uv[v, 0] - uv_macro[v, 0]
            dy = uv[v, 1] - uv_macro[v, 1]
            eth += 0.5 * mv * (dx * dx + dy * dy)
            sx0 = mv * uv_macro[v, 0]
            sy0 = mv * uv_macro[v, 1]
            for k_id in range(n_c):
                sx0 += buf_chunks[k_id, v, 0]
                sy0 += buf_chunks[k_id, v, 1]
            rhs[v, 0] = sx0
            rhs[v, 1] = sy0
        e_teth_c[c_id] = eth

    return np.sum(e_arap_c) + np.sum(e_teth_c), rhs


@njit(cache=True)
def garanzha_subpatch_fg(
    x_free: np.ndarray,
    free_idx: np.ndarray,
    uv_sub: np.ndarray,
    sf: np.ndarray,
    sm00: np.ndarray,
    sm01: np.ndarray,
    sm11: np.ndarray,
    sareas: np.ndarray,
    eps: float,
) -> tuple[float, np.ndarray]:
    """Compute Garanzha regularized quasi-isometric energy & gradient on a subpatch."""
    uv_loc = uv_sub.copy()
    n_free = len(free_idx)
    for k in range(n_free):
        vi = free_idx[k]
        uv_loc[vi, 0] = x_free[2 * k]
        uv_loc[vi, 1] = x_free[2 * k + 1]

    grad_loc = np.zeros_like(uv_loc)
    e_tot = 0.0
    eps2 = eps * eps
    eps2_4 = 4.0 * eps2

    for t in range(len(sf)):
        a = sareas[t]
        i0, i1, i2 = sf[t, 0], sf[t, 1], sf[t, 2]
        dx1 = uv_loc[i1, 0] - uv_loc[i0, 0]
        dy1 = uv_loc[i1, 1] - uv_loc[i0, 1]
        dx2 = uv_loc[i2, 0] - uv_loc[i0, 0]
        dy2 = uv_loc[i2, 1] - uv_loc[i0, 1]
        j00 = dx1 * sm00[t]
        j01 = dx1 * sm01[t] + dx2 * sm11[t]
        j10 = dy1 * sm00[t]
        j11 = dy1 * sm01[t] + dy2 * sm11[t]

        det_j = j00 * j11 - j01 * j10
        frob_sq = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        r_e = np.sqrt(det_j * det_j + eps2_4)
        # Positive smooth continuation for det_j <= 0 (Garanzha et al., SIGGRAPH 2021).
        chi = 0.5 * (det_j + r_e) if det_j >= 0.0 else 2.0 * eps2 / (-det_j + r_e)
        dchi_dd = chi / r_e
        inv_chi = 1.0 / chi

        e_tot += a * (0.5 * frob_sq * inv_chi + 0.5 * (chi + inv_chi) - 2.0)

        psi_s = 0.5 * inv_chi
        psi_d = (
            -0.5 * frob_sq * inv_chi * inv_chi + 0.5 * (1.0 - inv_chi * inv_chi)
        ) * dchi_dd
        c_s = 2.0 * a * psi_s
        c_d = a * psi_d

        p00 = c_s * j00 + c_d * j11
        p01 = c_s * j01 - c_d * j10
        p10 = c_s * j10 - c_d * j01
        p11 = c_s * j11 + c_d * j00

        g1x = p00 * sm00[t] + p01 * sm01[t]
        g1y = p10 * sm00[t] + p11 * sm01[t]
        g2x = p01 * sm11[t]
        g2y = p11 * sm11[t]

        grad_loc[i1, 0] += g1x
        grad_loc[i1, 1] += g1y
        grad_loc[i2, 0] += g2x
        grad_loc[i2, 1] += g2y
        grad_loc[i0, 0] -= g1x + g2x
        grad_loc[i0, 1] -= g1y + g2y

    g_free = np.empty(2 * n_free, dtype=np.float64)
    for k in range(n_free):
        vi = free_idx[k]
        g_free[2 * k] = grad_loc[vi, 0]
        g_free[2 * k + 1] = grad_loc[vi, 1]
    return e_tot, g_free


@njit(parallel=True, cache=True)
def max_flipfree_step(uv: np.ndarray, step: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact maximum step size alpha > 0 before any triangle flips."""
    n_f = len(faces)
    min_per_face = np.full(n_f, 1e30, dtype=np.float64)

    for t in prange(n_f):
        i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
        dx1 = uv[i1, 0] - uv[i0, 0]
        dy1 = uv[i1, 1] - uv[i0, 1]
        dx2 = uv[i2, 0] - uv[i0, 0]
        dy2 = uv[i2, 1] - uv[i0, 1]
        vx1 = step[i1, 0] - step[i0, 0]
        vy1 = step[i1, 1] - step[i0, 1]
        vx2 = step[i2, 0] - step[i0, 0]
        vy2 = step[i2, 1] - step[i0, 1]

        c0 = dx1 * dy2 - dx2 * dy1
        c1 = dx1 * vy2 + vx1 * dy2 - dx2 * vy1 - vx2 * dy1
        c2 = vx1 * vy2 - vx2 * vy1

        best = 1e30
        if abs(c2) < 1e-18:
            if c1 < -1e-18:
                r = -c0 / c1
                if r > 0.0:
                    best = r
        else:
            disc = c1 * c1 - 4.0 * c2 * c0
            if disc >= 0.0:
                sd = np.sqrt(disc)
                r1 = (-c1 - sd) / (2.0 * c2)
                r2 = (-c1 + sd) / (2.0 * c2)
                if r1 > 1e-14 and r1 < best:
                    best = r1
                if r2 > 1e-14 and r2 < best:
                    best = r2
        min_per_face[t] = best

    return float(np.min(min_per_face))


@njit(parallel=True, cache=True)
def polish_symdir_fg_parallel(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    c_sd: float,
    c_sd2: float,
    mu_m: np.ndarray,
    uv_macro: np.ndarray,
    buf_chunks: np.ndarray,
    want_grad: bool,
) -> tuple[float, np.ndarray]:
    """Evaluate Stage-3 Power-2 Symmetric Dirichlet + ARAP + tether energy & gradient."""
    n_v = len(uv)
    n_f = len(faces)
    n_c = buf_chunks.shape[0]
    if want_grad:
        buf_chunks[:, :, :] = 0.0
    e_tri_c = np.zeros(n_c, dtype=np.float64)
    bad_flag = np.zeros(n_c, dtype=np.int32)
    chunk_sz = (n_f + n_c - 1) // n_c

    for c_id in prange(n_c):
        t_start = c_id * chunk_sz
        t_end = min(n_f, t_start + chunk_sz)
        et = 0.0
        loc = buf_chunks[c_id]
        for t in range(t_start, t_end):
            a = w_areas[t]
            i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
            dx1 = uv[i1, 0] - uv[i0, 0]
            dy1 = uv[i1, 1] - uv[i0, 1]
            dx2 = uv[i2, 0] - uv[i0, 0]
            dy2 = uv[i2, 1] - uv[i0, 1]
            j00 = dx1 * m00[t]
            j01 = dx1 * m01[t] + dx2 * m11[t]
            j10 = dy1 * m00[t]
            j11 = dy1 * m01[t] + dy2 * m11[t]

            det_j = j00 * j11 - j01 * j10
            if det_j <= 1e-15:
                bad_flag[c_id] = 1
                break

            frob_sq = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
            tr_r = np.sqrt(max(frob_sq + 2.0 * det_j, 1e-24))
            e_arap = 0.5 * (frob_sq + 2.0 - 2.0 * tr_r)
            inv_d2 = 1.0 / (det_j * det_j)
            e_sd = 0.25 * (frob_sq * (1.0 + inv_d2) - 4.0)
            et += a * (e_arap + c_sd * e_sd + 0.5 * c_sd2 * e_sd * e_sd)

            if want_grad:
                mult_sd = c_sd + c_sd2 * e_sd
                psi_s = 0.5 * (1.0 - 1.0 / tr_r) + mult_sd * 0.25 * (1.0 + inv_d2)
                psi_d = -1.0 / tr_r - mult_sd * 0.5 * frob_sq * inv_d2 / det_j
                c_s = 2.0 * a * psi_s
                c_d = a * psi_d
                p00 = c_s * j00 + c_d * j11
                p01 = c_s * j01 - c_d * j10
                p10 = c_s * j10 - c_d * j01
                p11 = c_s * j11 + c_d * j00
                g1x = p00 * m00[t] + p01 * m01[t]
                g1y = p10 * m00[t] + p11 * m01[t]
                g2x = p01 * m11[t]
                g2y = p11 * m11[t]
                loc[i1, 0] += g1x
                loc[i1, 1] += g1y
                loc[i2, 0] += g2x
                loc[i2, 1] += g2y
                loc[i0, 0] -= g1x + g2x
                loc[i0, 1] -= g1y + g2y
        e_tri_c[c_id] = et

    if np.sum(bad_flag) > 0:
        return 1e30, np.zeros((1, 2), dtype=np.float64)

    grad = (
        np.empty((n_v, 2), dtype=np.float64)
        if want_grad
        else np.zeros((1, 2), dtype=np.float64)
    )
    e_teth_c = np.zeros(n_c, dtype=np.float64)
    v_chunk = (n_v + n_c - 1) // n_c
    for c_id in prange(n_c):
        vs = c_id * v_chunk
        ve = min(n_v, vs + v_chunk)
        eth = 0.0
        for v in range(vs, ve):
            mv = mu_m[v]
            dx = uv[v, 0] - uv_macro[v, 0]
            dy = uv[v, 1] - uv_macro[v, 1]
            eth += 0.5 * mv * (dx * dx + dy * dy)
            if want_grad:
                gx = mv * dx
                gy = mv * dy
                for k_id in range(n_c):
                    gx += buf_chunks[k_id, v, 0]
                    gy += buf_chunks[k_id, v, 1]
                grad[v, 0] = gx
                grad[v, 1] = gy
        e_teth_c[c_id] = eth

    return np.sum(e_tri_c) + np.sum(e_teth_c), grad


# =============================================================================
# Pure-NumPy Geometry & Untangling Helpers
# =============================================================================


def count_flipped_triangles_np(uv: np.ndarray, faces: np.ndarray) -> int:
    """Count triangles with non-positive signed area in pure NumPy."""
    if len(faces) == 0:
        return 0
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    return int(np.sum(areas <= 0.0))


def align_to_freesurfer_orientation_ccw(
    uv: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Proper-rotation align ``uv`` to FreeSurfer orientation, preserving CCW chirality.

    Uses ``freesurfer_projection`` as the anatomical reference and solves orthogonal
    Procrustes restricted to ``SO(2)`` (``det(rot) = +1``) so positive signed triangle
    areas (and ``0`` flipped triangles) are strictly preserved.
    """
    ref = freesurfer_projection(np.asarray(vertices), np.asarray(faces))
    uv = np.asarray(uv, dtype=np.float64)
    uc = uv - uv.mean(axis=0, keepdims=True)
    rc = ref - ref.mean(axis=0, keepdims=True)
    cross = uc.T @ rc
    u_mat, _, vt = np.linalg.svd(cross)
    if np.linalg.det(u_mat @ vt) < 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
    rot = u_mat @ vt
    return uc @ rot


def untangle_garanzha_all(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    tri_areas: np.ndarray,
    max_passes: int = 6,
    uv_fallback: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Eliminate inverted triangles via expanding-ring Garanzha subpatch untangling.

    Falls back to a full-mesh interior pass (or ``uv_fallback`` if provided) if
    adversarial synthetic geometry resists local subpatch untangling.
    """
    uv = uv.copy()
    n_v = len(uv)
    u_e = np.concatenate(
        [faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    )
    v_e = np.concatenate(
        [faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    )
    v_adj = sp.csr_matrix(
        (np.ones(len(u_e), dtype=np.int8), (u_e, v_e)), shape=(n_v, n_v)
    )

    def _solve_subpatch(cur_uv: np.ndarray, in_f: np.ndarray) -> np.ndarray:
        in_f_idx = np.flatnonzero(in_f)
        out_touch = np.zeros(n_v, dtype=bool)
        if not np.all(in_f):
            out_touch[faces[~in_f].ravel()] = True
        cf = faces[in_f_idx]
        sv = np.unique(cf)
        g2l = np.full(n_v, -1, dtype=np.int32)
        g2l[sv] = np.arange(len(sv), dtype=np.int32)
        sf = g2l[cf].astype(np.int64)
        free_idx = np.flatnonzero(~out_touch[sv]).astype(np.int64)
        if len(free_idx) == len(sv) and len(free_idx) > 1:
            # Whole mesh selected on small synthetic meshes: pin 1 vertex for translation.
            free_idx = free_idx[1:]
        if len(free_idx) == 0:
            return cur_uv

        uv_sub = cur_uv[sv].copy()
        sm00, sm01, sm11, sareas = (
            m00[in_f_idx],
            m01[in_f_idx],
            m11[in_f_idx],
            tri_areas[in_f_idx],
        )
        x = uv_sub[free_idx].ravel().copy()
        for round_k in range(6):
            uv_sub[free_idx, 0] = x[0::2]
            uv_sub[free_idx, 1] = x[1::2]
            sv0, sv1, sv2 = uv_sub[sf[:, 0]], uv_sub[sf[:, 1]], uv_sub[sf[:, 2]]
            s_det = (
                0.5
                * (
                    (sv1[:, 0] - sv0[:, 0]) * (sv2[:, 1] - sv0[:, 1])
                    - (sv2[:, 0] - sv0[:, 0]) * (sv1[:, 1] - sv0[:, 1])
                )
            ) / np.maximum(sareas, 1e-12)
            d_min = float(np.min(s_det))
            if d_min > 1e-4 and round_k >= 1:
                break
            eps = (
                max(1e-4, float(np.sqrt(1e-6 + 0.04 * (min(0.0, d_min) ** 2))))
                if d_min <= 0.0
                else max(1e-5, 0.2 * d_min)
            )
            res = opt.minimize(
                garanzha_subpatch_fg,
                x,
                args=(free_idx, uv_sub, sf, sm00, sm01, sm11, sareas, eps),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-8},
            )
            x = res.x
        uv_sub[free_idx, 0] = x[0::2]
        uv_sub[free_idx, 1] = x[1::2]
        cur_uv[sv] = uv_sub
        return cur_uv

    for p_idx in range(max_passes):
        v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
        areas = 0.5 * (
            (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
            - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
        )
        bad_f = np.flatnonzero(areas / np.maximum(tri_areas, 1e-12) <= 1e-6)
        if len(bad_f) == 0:
            break
        ring_r = 5 + 4 * p_idx
        mask_v = np.zeros(n_v, dtype=bool)
        mask_v[faces[bad_f].ravel()] = True
        for _ in range(ring_r):
            mask_v = mask_v | (v_adj.dot(mask_v.astype(np.int32)) > 0)
        in_f = mask_v[faces[:, 0]] & mask_v[faces[:, 1]] & mask_v[faces[:, 2]]
        uv = _solve_subpatch(uv, in_f)

    # Full-mesh fallback if subpatches left any tiny inverted element, then Tutte fallback.
    if count_flipped_triangles_np(uv, faces) > 0:
        uv_full = _solve_subpatch(uv.copy(), np.ones(len(faces), dtype=bool))
        if count_flipped_triangles_np(uv_full, faces) == 0:
            return uv_full
        if (
            uv_fallback is not None
            and count_flipped_triangles_np(uv_fallback, faces) == 0
        ):
            return uv_fallback.copy()

    return uv


def _anderson_extrapolate(
    g_hist: list[np.ndarray], f_hist: list[np.ndarray], n_v: int, center: bool = False
) -> Optional[np.ndarray]:
    """Compute Anderson-accelerated iterate from recent fixed-point history."""
    if len(f_hist) < 2:
        return None
    ka = len(f_hist) - 1
    d_f = np.column_stack([f_hist[j + 1] - f_hist[j] for j in range(ka)])
    d_g = np.column_stack([g_hist[j + 1] - g_hist[j] for j in range(ka)])
    gram = d_f.T @ d_f
    tr = float(np.trace(gram))
    if not np.isfinite(tr) or tr <= 1e-24:
        return None
    reg = 1e-10 * tr / ka + 1e-18
    try:
        gam = la.solve(gram + reg * np.eye(ka), d_f.T @ f_hist[-1], assume_a="pos")
    except la.LinAlgError:
        return None
    ua = (g_hist[-1] - d_g @ gam).reshape(n_v, 2)
    if not np.all(np.isfinite(ua)):
        return None
    if center:
        ua = ua - ua.mean(axis=0, keepdims=True)
    return ua


def _compute_boundary_hops(
    faces: np.ndarray, bnd: np.ndarray, n_v: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute topological hop distance from the patch boundary."""
    adj_flat, adj_offsets = _build_adj_csr(faces.astype(np.int32), n_v)
    is_bnd = np.zeros(n_v, dtype=bool)
    is_bnd[bnd] = True
    hops = np.full(n_v, -1, dtype=np.int32)
    q = np.flatnonzero(is_bnd).astype(np.int32)
    hops[q] = 0
    front = q
    hd = 0
    while front.size > 0:
        hd += 1
        nxt = []
        for x in front:
            for nb in adj_flat[adj_offsets[x] : adj_offsets[x + 1]]:
                if hops[nb] == -1:
                    hops[nb] = hd
                    nxt.append(nb)
        front = np.array(nxt, dtype=np.int32)
    # Fallback for any isolated/unreachable vertices on synthetic meshes
    if np.any(hops < 0):
        hops = np.where(hops < 0, hd + 1, hops)
    face_hops = np.minimum(
        np.minimum(hops[faces[:, 0]], hops[faces[:, 1]]), hops[faces[:, 2]]
    )
    return hops, face_hops


def _select_geodesic_landmarks(
    v3d: np.ndarray,
    faces: np.ndarray,
    bnd: np.ndarray,
    cfg: RigaConfig,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Sample cut-safe boundary + Fréchet-chord intrinsic geodesic landmarks."""
    n_v = len(v3d)
    edges = igl.edges(faces)
    elen = np.linalg.norm(v3d[edges[:, 0]] - v3d[edges[:, 1]], axis=1)
    mean_elen = max(float(np.mean(elen)), 1e-12)
    g_csr = sp.csr_matrix(
        (
            np.concatenate([elen, elen]),
            (
                np.concatenate([edges[:, 0], edges[:, 1]]),
                np.concatenate([edges[:, 1], edges[:, 0]]),
            ),
        ),
        shape=(n_v, n_v),
    )
    indptr32 = g_csr.indptr.astype(np.int32)
    indices32 = g_csr.indices.astype(np.int32)
    w_cal = g_csr.data / float(cfg.graph_distance_correction)

    k_bnd = min(cfg.n_boundary_landmarks, len(bnd), max(1, n_v - 1))
    bnd_idx = np.linspace(0, len(bnd), k_bnd, endpoint=False, dtype=int)
    bnd_lms = np.unique(bnd[bnd_idx]).astype(np.int32)
    geo_bnd = parallel_dijkstra_landmarks(indptr32, indices32, w_cal, bnd_lms)

    k_int_target = min(cfg.n_interior_landmarks, max(0, n_v - 1 - len(bnd_lms)))
    int_lms_list: list[int] = []
    if k_int_target > 0:
        min_geo = np.min(geo_bnd, axis=0).astype(np.float64)
        min_geo[bnd_lms] = 0.0
        for _ in range(k_int_target):
            nxt_v = int(np.argmax(min_geo))
            if min_geo[nxt_v] <= 0.0:
                break
            int_lms_list.append(nxt_v)
            min_geo[nxt_v] = 0.0
            chord_lb = np.linalg.norm(v3d - v3d[nxt_v], axis=1)
            frechet_lb = np.max(
                np.abs(geo_bnd - geo_bnd[:, nxt_v : nxt_v + 1]), axis=0
            ).astype(np.float64)
            min_geo = np.minimum(min_geo, np.maximum(chord_lb, frechet_lb))

    if int_lms_list:
        int_lms = np.unique(np.array(int_lms_list, dtype=np.int32))
        int_lms = int_lms[~np.isin(int_lms, bnd_lms)]
    else:
        int_lms = np.empty(0, dtype=np.int32)

    if len(int_lms) > 0:
        geo_int = parallel_dijkstra_landmarks(indptr32, indices32, w_cal, int_lms)
        landmarks = np.concatenate([bnd_lms, int_lms]).astype(np.int32)
        geo_dists = np.vstack([geo_bnd, geo_int])
    else:
        landmarks = bnd_lms
        geo_dists = geo_bnd

    return landmarks, geo_dists, mean_elen


def _tutte_init_positive_cot(
    v3d: np.ndarray,
    faces: np.ndarray,
    bnd: np.ndarray,
    l_arap_raw: sp.csc_matrix,
    orig_area: float,
    min_weight: float,
) -> np.ndarray:
    """Compute strictly flip-free Tutte initialization via positive-clamped cotangents."""
    n_v = len(v3d)
    l_coo = l_arap_raw.tocoo()
    off = l_coo.row != l_coo.col
    r_o = l_coo.row[off]
    c_o = l_coo.col[off]
    w_o = np.maximum(-l_coo.data[off], float(min_weight))
    l_pos = sp.csc_matrix(
        (
            np.concatenate([-w_o, np.bincount(r_o, weights=w_o, minlength=n_v)]),
            (
                np.concatenate([r_o, np.arange(n_v)]),
                np.concatenate([c_o, np.arange(n_v)]),
            ),
        ),
        shape=(n_v, n_v),
    )
    bc = igl.map_vertices_to_circle(v3d, bnd.astype(np.int32))
    mq_t = igl.min_quad_with_fixed_data()
    igl.min_quad_with_fixed_precompute(
        l_pos, bnd.astype(np.int64), sp.csc_matrix((0, n_v)), True, mq_t
    )
    uv = igl.min_quad_with_fixed_solve(
        mq_t,
        np.zeros((n_v, 2), dtype=np.float64),
        np.ascontiguousarray(bc, dtype=np.float64),
        np.zeros((0, 2), dtype=np.float64),
    )
    v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    signed = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    if float(np.median(signed)) < 0.0:
        uv[:, 0] = -uv[:, 0]
    return scale_to_area(uv, faces, orig_area)


def _trivial_single_triangle_uv(v3d: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Return exact isometric 2D coordinates for a single-triangle mesh."""
    i0, i1, i2 = int(faces[0, 0]), int(faces[0, 1]), int(faces[0, 2])
    e1 = v3d[i1] - v3d[i0]
    e2 = v3d[i2] - v3d[i0]
    x10 = max(float(np.linalg.norm(e1)), 1e-12)
    x20 = float(np.dot(e1, e2)) / x10
    y20 = max(float(np.linalg.norm(np.cross(e1, e2))) / x10, 1e-12)
    uv = np.zeros((len(v3d), 2), dtype=np.float64)
    uv[i1] = [x10, 0.0]
    uv[i2] = [x20, y20]
    uv -= uv.mean(axis=0, keepdims=True)
    return uv


# =============================================================================
# Main Solver Class
# =============================================================================


class RigaFlattener:
    """Three-stage Rapid Injective Geodesic-ARAP surface flattener.

    Mirrors :class:`autoflatten.flatten.SurfaceFlattener` lifecycle methods
    (``load_data``, ``run``, ``save_result``) for seamless backend integration.
    """

    def __init__(self, config: Optional[RigaConfig] = None):
        """Initialize the RIGA flattener with optional configuration."""
        self.config = config or RigaConfig()
        self.vertices: Optional[np.ndarray] = None
        self.fiducial_vertices: Optional[np.ndarray] = None
        self.faces: Optional[np.ndarray] = None
        self.orig_indices: Optional[np.ndarray] = None
        self.is_border: Optional[np.ndarray] = None
        self.orig_area: Optional[float] = None
        self._boundary_loop: Optional[np.ndarray] = None

    def load_data(self, patch_path: str, surface_path: str) -> None:
        """Load patch and base fiducial surface, clean components, verify topology."""
        if self.config.verbose:
            print("Loading cortical surface patch...")

        orig_vertices, orig_faces = read_surface(surface_path)
        patch_vertices, orig_idx, is_border = read_patch(patch_path)
        patch_faces = extract_patch_faces(orig_faces, orig_idx)

        patch_vertices_clean, patch_faces_clean, used_after_clean = (
            remove_small_components(
                patch_vertices.astype(np.float64),
                patch_faces,
                max_small_component_size=20,
                warn_medium_threshold=100,
            )
        )
        orig_idx = orig_idx[used_after_clean]
        is_border = is_border[used_after_clean]

        self.vertices, self.faces, used = remove_isolated_vertices(
            patch_vertices_clean, patch_faces_clean
        )
        fiducial_patch_vertices = orig_vertices[orig_idx].astype(np.float64)
        self.fiducial_vertices, _, _ = remove_isolated_vertices(
            fiducial_patch_vertices, patch_faces_clean
        )
        self.orig_indices = orig_idx[used]
        self.is_border = is_border[used]

        if self.config.verbose:
            print(f"Mesh: {len(self.vertices):,} vertices, {len(self.faces):,} faces")

        euler = validate_topology(
            self.vertices, self.faces, strict=self.config.strict_topology
        )
        self._boundary_loop = igl.boundary_loop(self.faces)

        n_loops, loops = count_boundary_loops(self.faces)
        if n_loops != 1:
            loop_sizes = sorted([len(loop) for loop in loops], reverse=True)
            msg = (
                f"Patch has {n_loops} boundary loops (expected 1 for disk topology).\n"
                f"  Loop sizes: {loop_sizes}\n"
                f"  Check cut projection for gaps between cuts and medial wall."
            )
            if self.config.strict_topology:
                from .algorithm import TopologyError

                raise TopologyError(msg)
            print(f"WARNING: {msg}")

        if self.config.verbose:
            print(
                f"Euler characteristic: {euler}, "
                f"Boundary vertices: {len(self._boundary_loop)}"
            )

        self.orig_area = compute_3d_surface_area(self.fiducial_vertices, self.faces)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )
        if self.config.verbose:
            print(f"Original 3D patch surface area: {self.orig_area:.2f}")

    def run(self, snapshot_callback: Optional[Callable] = None) -> np.ndarray:
        """Run the three-stage RIGA flattening optimization."""
        if self.faces is None or (
            self.fiducial_vertices is None and self.vertices is None
        ):
            raise RuntimeError("Must call load_data before run")

        t_start = time.perf_counter()
        cfg = self.config
        v3d = np.ascontiguousarray(
            self.fiducial_vertices
            if self.fiducial_vertices is not None
            else self.vertices,
            dtype=np.float64,
        )
        ref_verts = np.asarray(
            self.vertices if self.vertices is not None else v3d, dtype=np.float64
        )
        faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        n_v = len(v3d)
        orig_area = (
            float(self.orig_area)
            if self.orig_area is not None
            else compute_3d_surface_area(v3d, faces)
        )

        if len(faces) == 1 and n_v == 3:
            uv = _trivial_single_triangle_uv(v3d, faces)
            if cfg.align_orientation:
                uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
            if cfg.verbose:
                self._print_final_summary(0, 0, 0.0, time.perf_counter() - t_start)
            return uv

        bnd = (
            np.asarray(self._boundary_loop)
            if self._boundary_loop is not None
            else igl.boundary_loop(faces)
        )
        if bnd is None or len(bnd) < 3:
            raise ValueError("Patch has no valid boundary loop (not disk topology).")

        # Setup & landmarks
        _, face_hops = _compute_boundary_hops(faces, bnd, n_v)
        landmarks, geo_dists, mean_elen = _select_geodesic_landmarks(
            v3d, faces, bnd, cfg
        )
        n_lm = len(landmarks)
        is_lm_idx = np.full(n_v, -1, dtype=np.int32)
        is_lm_idx[landmarks] = np.arange(n_lm, dtype=np.int32)
        non_lm = np.flatnonzero(is_lm_idx < 0)

        m00, m01, m11, tri_areas = precompute_arap_frames(v3d, faces)
        rows, cols, vals = build_exact_jacobian_laplacian_coo(
            faces, m00, m01, m11, tri_areas
        )
        l_arap_raw = sp.csc_matrix((vals, (rows, cols)), shape=(n_v, n_v))

        # Tutte initialization
        uv = _tutte_init_positive_cot(
            v3d, faces, bnd, l_arap_raw, orig_area, cfg.tutte_min_cot_weight
        )
        uv_tutte = uv.copy()
        n_flipped_init = count_flipped_triangles_np(uv, faces)
        n_chunks = max(1, min(16, int(numba.get_num_threads())))
        buf_chunks = np.zeros((n_chunks, n_v, 2), dtype=np.float64)

        cb_init = _wrap_callback(snapshot_callback, "init")
        cb_init = _emit_snapshot(cb_init, uv, iteration=0, energy=0.0)

        if cfg.verbose:
            print(
                f"RIGA init: {n_v:,} verts, {len(faces):,} faces, "
                f"{n_lm} landmarks, flipped={n_flipped_init} "
                f"({time.perf_counter() - t_start:.2f}s)"
            )

        # Stage 1: Exact Schur-complement coupled Geodesic-ARAP + Anderson
        uv, w_mat1, lg1 = self._run_stage1(
            uv,
            faces,
            l_arap_raw,
            m00,
            m01,
            m11,
            tri_areas,
            landmarks,
            is_lm_idx,
            non_lm,
            geo_dists,
            mean_elen,
            buf_chunks,
            cfg,
            _wrap_callback(snapshot_callback, "stage1_global"),
        )
        uv_macro = scale_to_area(uv, faces, orig_area)
        uv = uv_macro.copy()

        # Stage 2: Rim-boosted dimensionless-tethered local ARAP + Garanzha untangler
        uv, mq2, q2_mat, w_areas, mu_m = self._run_stage2(
            uv,
            uv_macro,
            faces,
            face_hops,
            orig_area,
            m00,
            m01,
            m11,
            tri_areas,
            buf_chunks,
            cfg,
            _wrap_callback(snapshot_callback, "stage2_local"),
        )

        uv = untangle_garanzha_all(
            uv,
            faces,
            m00,
            m01,
            m11,
            tri_areas,
            max_passes=cfg.untangle_max_passes,
            uv_fallback=uv_tutte,
        )
        cb_unt = _wrap_callback(snapshot_callback, "untangle")
        _emit_snapshot(cb_unt, uv, iteration=0, energy=0.0)

        # Stage 3: Reused-factor flip-free Sobolev L-BFGS Power-2 Symmetric Dirichlet
        uv = self._run_stage3(
            uv,
            uv_macro,
            faces,
            m00,
            m01,
            m11,
            w_areas,
            mu_m,
            mq2,
            q2_mat,
            buf_chunks,
            cfg,
            _wrap_callback(snapshot_callback, "stage3_polish"),
        )

        n_flipped_final = count_flipped_triangles_np(uv, faces)

        # Proper SO(2) alignment + exact landmark geodesic optimal scale
        if cfg.align_orientation:
            uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
            if cfg.verbose:
                print("Aligned output to FreeSurfer-projection orientation (CCW)")

        uv, mean_pct_error = self._apply_geodesic_scale_and_score(
            uv, geo_dists, landmarks, mean_elen, cfg
        )

        if cfg.verbose:
            self._print_final_summary(
                n_flipped_init,
                n_flipped_final,
                mean_pct_error,
                time.perf_counter() - t_start,
            )

        return uv

    def _run_stage1(
        self,
        uv: np.ndarray,
        faces: np.ndarray,
        l_arap_raw: sp.csc_matrix,
        m00: np.ndarray,
        m01: np.ndarray,
        m11: np.ndarray,
        tri_areas: np.ndarray,
        landmarks: np.ndarray,
        is_lm_idx: np.ndarray,
        non_lm: np.ndarray,
        geo_dists: np.ndarray,
        mean_elen: float,
        buf_chunks: np.ndarray,
        cfg: RigaConfig,
        cb: Optional[Callable],
    ) -> tuple[np.ndarray, np.ndarray, float]:
        n_v = len(uv)
        n_lm = len(landmarks)
        gd_f64 = np.maximum(geo_dists.astype(np.float64), 2.0 * mean_elen)
        w_mat1 = 1.0 / gd_f64
        for li in range(n_lm):
            w_mat1[li, landmarks[li]] = 0.0
        w_ss = 0.5 * (w_mat1[:, landmarks] + w_mat1[:, landmarks].T)
        np.fill_diagonal(w_ss, 0.0)
        w_mat1[:, landmarks] = w_ss

        mean_lm_weight = max(float(np.mean(np.sum(w_mat1[:, non_lm], axis=0))), 1e-12)
        lg1 = float(cfg.stage1_geo_ratio) / mean_lm_weight

        dg = np.zeros(n_v, dtype=np.float64)
        dg[non_lm] = np.sum(w_mat1[:, non_lm], axis=0)
        dg[landmarks] = np.sum(w_mat1[:, non_lm], axis=1) + np.sum(w_ss, axis=1)

        a_tilde = (l_arap_raw + sp.diags(lg1 * dg, format="csc")).tocsc()
        mq1 = igl.min_quad_with_fixed_data()
        igl.min_quad_with_fixed_precompute(
            a_tilde, landmarks.astype(np.int64), sp.csc_matrix((0, n_v)), True, mq1
        )

        l_is = a_tilde[non_lm, :][:, landmarks].toarray() - lg1 * w_mat1[:, non_lm].T
        l_ss = a_tilde[landmarks, :][:, landmarks].toarray() - lg1 * w_ss
        # Small gauge anchor breaks global translation nullspace cleanly on Schur block.
        l_ss[0, 0] += 1.0

        b_prep = np.zeros((n_v, n_lm), dtype=np.float64)
        b_prep[non_lm, :] = -l_is
        z_mat = igl.min_quad_with_fixed_solve(
            mq1,
            np.ascontiguousarray(b_prep),
            np.zeros((n_lm, n_lm), dtype=np.float64),
            np.zeros((0, n_lm), dtype=np.float64),
        )[non_lm, :]
        schur = l_ss - l_is.T @ z_mat
        sc = la.cho_factor(0.5 * (schur + schur.T))

        zero_k2 = np.zeros((n_lm, 2), dtype=np.float64)
        zero_02 = np.zeros((0, 2), dtype=np.float64)

        def _solve1(rhs: np.ndarray) -> np.ndarray:
            b_rhs = np.zeros((n_v, 2), dtype=np.float64)
            b_rhs[non_lm, :] = -rhs[non_lm, :]
            y_i = igl.min_quad_with_fixed_solve(mq1, b_rhs, zero_k2, zero_02)[non_lm, :]
            u_s = la.cho_solve(sc, rhs[landmarks, :] - l_is.T @ y_i)
            uo = np.empty((n_v, 2), dtype=np.float64)
            uo[landmarks, :] = u_s
            uo[non_lm, :] = y_i - z_mat @ u_s
            uo -= uo.mean(axis=0, keepdims=True)
            return uo

        e_curr, rhs = compute_mm_rhs_parallel(
            uv,
            faces,
            m00,
            m01,
            m11,
            tri_areas,
            landmarks,
            is_lm_idx,
            geo_dists,
            w_mat1,
            lg1,
            buf_chunks,
        )
        g_hist: list[np.ndarray] = []
        f_hist: list[np.ndarray] = []
        max_hist = max(2, int(cfg.anderson_memory) + 1)

        for it in range(cfg.stage1_iters):
            uv_mm = _solve1(rhs)
            fr = uv_mm - uv
            g_hist.append(uv_mm.ravel().copy())
            f_hist.append(fr.ravel().copy())
            if len(g_hist) > max_hist:
                g_hist.pop(0)
                f_hist.pop(0)

            uv_next = uv_mm
            e_next, r_next = compute_mm_rhs_parallel(
                uv_mm,
                faces,
                m00,
                m01,
                m11,
                tri_areas,
                landmarks,
                is_lm_idx,
                geo_dists,
                w_mat1,
                lg1,
                buf_chunks,
            )
            ua = _anderson_extrapolate(g_hist, f_hist, n_v, center=True)
            if ua is not None:
                ea2, ra2 = compute_mm_rhs_parallel(
                    ua,
                    faces,
                    m00,
                    m01,
                    m11,
                    tri_areas,
                    landmarks,
                    is_lm_idx,
                    geo_dists,
                    w_mat1,
                    lg1,
                    buf_chunks,
                )
                if ea2 < e_next:
                    uv_next, e_next, r_next = ua, ea2, ra2

            uv, e_curr, rhs = uv_next, e_next, r_next
            cb = _emit_snapshot(cb, uv, iteration=it + 1, energy=float(e_curr))

        if cfg.verbose:
            print(f"  Stage 1 (Global Schur Geodesic-ARAP): E={e_curr:.4f}")
        return uv, w_mat1, lg1

    def _run_stage2(
        self,
        uv: np.ndarray,
        uv_macro: np.ndarray,
        faces: np.ndarray,
        face_hops: np.ndarray,
        orig_area: float,
        m00: np.ndarray,
        m01: np.ndarray,
        m11: np.ndarray,
        tri_areas: np.ndarray,
        buf_chunks: np.ndarray,
        cfg: RigaConfig,
        cb: Optional[Callable],
    ) -> tuple[
        np.ndarray, igl.min_quad_with_fixed_data, sp.csc_matrix, np.ndarray, np.ndarray
    ]:
        n_v = len(uv)
        rim_boost = 1.0 + float(cfg.rim_boost_amplitude) * np.exp(
            -face_hops / max(float(cfg.rim_boost_decay_hops), 1e-6)
        )
        w_areas = tri_areas * rim_boost
        rows2, cols2, vals2 = build_exact_jacobian_laplacian_coo(
            faces, m00, m01, m11, w_areas
        )
        l_arap_w = sp.csc_matrix((vals2, (rows2, cols2)), shape=(n_v, n_v))
        m_v = np.bincount(
            faces.ravel(), weights=np.repeat(tri_areas / 3.0, 3), minlength=n_v
        )
        mu_t = float(cfg.stage2_tether_weight) / max(orig_area, 1e-12)
        mu_m = mu_t * m_v
        q2 = (l_arap_w + sp.diags(mu_m, format="csc")).tocsc()
        mq2 = igl.min_quad_with_fixed_data()
        igl.min_quad_with_fixed_precompute(
            q2, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq2
        )

        empty_f = np.zeros((0, 2), dtype=np.float64)
        g_hist: list[np.ndarray] = []
        f_hist: list[np.ndarray] = []
        max_hist = max(2, int(cfg.anderson_memory))
        e_curr = 0.0

        for it in range(cfg.stage2_iters):
            e_curr, r2 = compute_arap_rhs_parallel(
                uv, faces, m00, m01, m11, w_areas, mu_m, uv_macro, buf_chunks
            )
            uv_mm = igl.min_quad_with_fixed_solve(mq2, -r2, empty_f, empty_f)
            fr = uv_mm - uv
            g_hist.append(uv_mm.ravel().copy())
            f_hist.append(fr.ravel().copy())
            if len(g_hist) > max_hist:
                g_hist.pop(0)
                f_hist.pop(0)

            uv_next = uv_mm
            ua = _anderson_extrapolate(g_hist, f_hist, n_v, center=False)
            if ua is not None:
                en, _ = compute_arap_rhs_parallel(
                    uv_mm, faces, m00, m01, m11, w_areas, mu_m, uv_macro, buf_chunks
                )
                ea2, _ = compute_arap_rhs_parallel(
                    ua, faces, m00, m01, m11, w_areas, mu_m, uv_macro, buf_chunks
                )
                if ea2 < en:
                    uv_next = ua
            uv = uv_next
            cb = _emit_snapshot(cb, uv, iteration=it + 1, energy=float(e_curr))

        if cfg.verbose:
            n_flips_pre = count_flipped_triangles_np(uv, faces)
            print(
                f"  Stage 2 (Rim-Balanced ARAP): E={e_curr:.4f}, "
                f"flips_before_untangle={n_flips_pre}"
            )
        return uv, mq2, q2, w_areas, mu_m

    def _run_stage3(
        self,
        uv: np.ndarray,
        uv_macro: np.ndarray,
        faces: np.ndarray,
        m00: np.ndarray,
        m01: np.ndarray,
        m11: np.ndarray,
        w_areas: np.ndarray,
        mu_m: np.ndarray,
        mq2: igl.min_quad_with_fixed_data,
        q2_mat: sp.csc_matrix,
        buf_chunks: np.ndarray,
        cfg: RigaConfig,
        cb: Optional[Callable],
    ) -> np.ndarray:
        c_sd = float(cfg.stage3_symdir_weight)
        c_sd2 = float(cfg.stage3_symdir_quad_weight)
        empty_f = np.zeros((0, 2), dtype=np.float64)

        f_val, grad = polish_symdir_fg_parallel(
            uv,
            faces,
            m00,
            m01,
            m11,
            w_areas,
            c_sd,
            c_sd2,
            mu_m,
            uv_macro,
            buf_chunks,
            True,
        )
        s_list: list[np.ndarray] = []
        y_list: list[np.ndarray] = []
        rho_list: list[float] = []
        gamma_bb = 1.0

        for it in range(cfg.stage3_iters):
            q = grad.copy()
            alphas: list[float] = []
            for s_i, y_i, rho_i in zip(
                reversed(s_list), reversed(y_list), reversed(rho_list)
            ):
                a_i = rho_i * float(np.sum(s_i * q))
                alphas.append(a_i)
                q -= a_i * y_i
            alphas.reverse()

            z = gamma_bb * igl.min_quad_with_fixed_solve(mq2, -q, empty_f, empty_f)
            for s_i, y_i, rho_i, a_i in zip(s_list, y_list, rho_list, alphas):
                b_i = rho_i * float(np.sum(y_i * z))
                z += (a_i - b_i) * s_i

            p = -z
            gtp = float(np.sum(grad * p))
            if gtp >= 0.0:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                gamma_bb = 1.0
                p = -igl.min_quad_with_fixed_solve(mq2, -grad, empty_f, empty_f)
                gtp = float(np.sum(grad * p))
                if gtp >= 0.0:
                    break

            alpha_flip = max_flipfree_step(uv, p, faces)
            alpha = min(1.0, 0.9 * alpha_flip)
            accepted = False
            uv_try = uv
            f_try = f_val
            for _ in range(12):
                cand = uv + alpha * p
                cand_f, _ = polish_symdir_fg_parallel(
                    cand,
                    faces,
                    m00,
                    m01,
                    m11,
                    w_areas,
                    c_sd,
                    c_sd2,
                    mu_m,
                    uv_macro,
                    buf_chunks,
                    False,
                )
                if cand_f <= f_val + 1e-4 * alpha * gtp:
                    uv_try = cand
                    f_try = cand_f
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted:
                break

            _, grad_new = polish_symdir_fg_parallel(
                uv_try,
                faces,
                m00,
                m01,
                m11,
                w_areas,
                c_sd,
                c_sd2,
                mu_m,
                uv_macro,
                buf_chunks,
                True,
            )
            s_vec = uv_try - uv
            y_vec = grad_new - grad
            sy = float(np.sum(s_vec * y_vec))
            if sy > 1e-12:
                s_q_s = float(np.sum(s_vec * q2_mat.dot(s_vec)))
                if s_q_s > 1e-12:
                    gamma_bb = float(np.clip(s_q_s / sy, 1e-3, 10.0))
                if len(s_list) >= cfg.lbfgs_memory:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(s_vec)
                y_list.append(y_vec)
                rho_list.append(1.0 / sy)

            uv = uv_try
            f_val = f_try
            grad = grad_new
            cb = _emit_snapshot(cb, uv, iteration=it + 1, energy=float(f_val))

        if cfg.verbose:
            print(f"  Stage 3 (Flip-Free Sobolev Polish): E={f_val:.4f}")
        return uv

    def _apply_geodesic_scale_and_score(
        self,
        uv: np.ndarray,
        geo_dists: np.ndarray,
        landmarks: np.ndarray,
        mean_elen: float,
        cfg: RigaConfig,
    ) -> tuple[np.ndarray, float]:
        d_2d_list = []
        d_3d_list = []
        for li in range(len(landmarks)):
            s = int(landmarks[li])
            g3s = geo_dists[li].astype(np.float64)
            mask = (g3s > mean_elen) & (g3s < 1e10)
            if np.any(mask):
                d_2d_list.append(
                    np.hypot(uv[:, 0] - uv[s, 0], uv[:, 1] - uv[s, 1])[mask]
                )
                d_3d_list.append(g3s[mask])

        if not d_2d_list:
            return uv, 0.0

        d2_all = np.concatenate(d_2d_list)
        d3_all = np.concatenate(d_3d_list)
        if cfg.distance_optimal_scale:
            s_opt = _optimal_scale_grid(d2_all, d3_all)
            if np.isfinite(s_opt) and s_opt > 0.0 and s_opt != 1.0:
                centroid = uv.mean(axis=0, keepdims=True)
                uv = (uv - centroid) * s_opt + centroid
                d2_all = d2_all * s_opt
            if cfg.verbose:
                print(f"Distance-optimal output scale: x{s_opt:.4f}")

        total_d3 = float(np.sum(d3_all))
        mean_pct_error = (
            100.0 * float(np.sum(np.abs(d2_all - d3_all))) / total_d3
            if total_d3 > 0.0
            else 0.0
        )
        return uv, mean_pct_error

    @staticmethod
    def _print_final_summary(
        n_flipped_init: int,
        n_flipped_final: int,
        mean_pct_error: float,
        total_elapsed: float,
    ) -> None:
        print(f"\n{'=' * 85}")
        print("FINAL RESULT")
        print(f"{'=' * 85}")
        print(f"Flipped triangles: {n_flipped_init} -> {n_flipped_final}")
        print(f"Mean % distance error: {mean_pct_error:.2f}%")
        hours = int(total_elapsed // 3600)
        minutes = int((total_elapsed % 3600) // 60)
        seconds = total_elapsed % 60
        if hours > 0:
            print(f"Total elapsed time: {hours}h {minutes}m {seconds:.1f}s")
        elif minutes > 0:
            print(f"Total elapsed time: {minutes}m {seconds:.1f}s")
        else:
            print(f"Total elapsed time: {seconds:.2f}s")

    def save_result(self, uv: np.ndarray, output_path: str) -> None:
        """Save flattened patch to FreeSurfer binary format."""
        if self.orig_indices is None:
            raise RuntimeError("Must call load_data before save_result")

        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        flat_vertices = np.column_stack([uv, np.zeros(len(uv))])
        write_patch(output_path, flat_vertices, self.orig_indices, self.is_border)

        if self.config.verbose:
            print(f"Saved flattened patch to {output_path}")
