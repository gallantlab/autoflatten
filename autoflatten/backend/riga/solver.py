"""Rapid Injective Geodesic-ARAP (RIGA) cortical surface flattening.

Implements a multiscale second-order solver that flattens cortical patches
in a few seconds with zero flipped triangles, crisp anatomical boundaries,
and spatially uniform local distortion:

1. **Coarse Exact-Fine-Geodesic SMACOF (Stage 1a)**: Decimates large patches
   to a coarse scaffold, evaluates exact fine-mesh truncated Dijkstra geodesics
   between coarse ``k``-ring pairs, and unfolds globally from a positive-cotangent
   Tutte map using Anderson-accelerated sparse-Cholesky SMACOF + ARAP.
2. **Guarded Coarse Equiareal Sobolev L-BFGS (Stage 1b)**: Subpatch-untangles
   the coarse scaffold (local-only, guarded by displacement check) and refines
   coarse coordinates with multi-hop geodesic + equiareal ``(log det J)^2`` +
   ARAP + Symmetric Dirichlet Sobolev-preconditioned L-BFGS.
3. **Harmonic Prolongation & Untangling (Stage 2)**: Lifts coarse coordinates
   via positive-cotangent harmonic prolongation, smooths anchor pins with
   soft-tethered local ARAP solves, and applies Garanzha et al. (SIGGRAPH 2021)
   regularized subpatch untangling to guarantee ``0`` flipped triangles.
4. **Untethered Fine Multi-Hop & Equiareal Sobolev Polish (Stage 3)**: Optimizes
   fine ``k``-ring geodesic springs with quartic stretch stiffening, equiareal
   area preservation, ARAP, and Symmetric Dirichlet using flip-free Sobolev L-BFGS,
   followed by ``SO(2)`` FreeSurfer orientation alignment and optimal geodesic
   scaling. Small meshes bypass decimation via an equivalent direct-mesh path.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Callable, Optional

import igl
import numba
import numpy as np
import scipy.linalg as la
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from numba import njit, prange

from ...distance import _optimal_scale_grid
from ...io import extract_patch_faces, read_patch, read_surface, write_patch
from ...mesh import (
    TopologyError,
    _emit_snapshot,
    _wrap_callback,
    align_to_freesurfer_orientation_ccw,
    compute_3d_surface_area_np,
    count_boundary_loops,
    count_flipped_triangles_np,
    remove_isolated_vertices,
    remove_small_components,
    scale_to_area,
    validate_topology,
)
from ..base import FlattenCancelledError
from .config import RigaConfig


RigaCancelledError = FlattenCancelledError


# =============================================================================
# Numba Kernels (cached module-level functions)
# =============================================================================


@njit(parallel=True, cache=True)
def build_kring_fast(
    indptr: np.ndarray,
    indices: np.ndarray,
    ew: np.ndarray,
    k_hops: int,
    corr: float,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute undirected upper-triangular k-ring geodesic distances in parallel."""
    n_v = len(indptr) - 1
    nt = max(1, min(n_threads, n_v))
    q_cap = min(max(8192, 128 * k_hops * k_hops), n_v + 1)
    h_cap = q_cap
    counts = np.zeros(n_v, dtype=np.int64)
    stamps = np.zeros((nt, n_v), dtype=np.int32)
    chunk = (n_v + nt - 1) // nt

    for tid in prange(nt):
        s0 = tid * chunk
        s1 = min(n_v, s0 + chunk)
        st = stamps[tid]
        q_v = np.empty(q_cap, dtype=np.int32)
        q_h = np.empty(q_cap, dtype=np.int32)
        tok = 0
        for s in range(s0, s1):
            tok += 1
            st[s] = tok
            q_v[0] = s
            q_h[0] = 0
            head = 0
            tail = 1
            cnt = 0
            while head < tail:
                u = q_v[head]
                h = q_h[head]
                head += 1
                if h >= k_hops:
                    continue
                for idx in range(indptr[u], indptr[u + 1]):
                    nb = indices[idx]
                    if st[nb] != tok and tail < q_cap:
                        st[nb] = tok
                        q_v[tail] = nb
                        q_h[tail] = h + 1
                        tail += 1
                        if nb > s:
                            cnt += 1
            counts[s] = cnt

    offsets = np.empty(n_v + 1, dtype=np.int64)
    offsets[0] = 0
    for i in range(n_v):
        offsets[i + 1] = offsets[i] + counts[i]
    tot = offsets[n_v]
    eu = np.empty(tot, dtype=np.int32)
    ev = np.empty(tot, dtype=np.int32)
    ed = np.empty(tot, dtype=np.float64)

    stamps[:, :] = 0
    lidx_arr = np.zeros((nt, n_v), dtype=np.int32)
    for tid in prange(nt):
        s0 = tid * chunk
        s1 = min(n_v, s0 + chunk)
        st = stamps[tid]
        lmap = lidx_arr[tid]
        q_v = np.empty(q_cap, dtype=np.int32)
        q_h = np.empty(q_cap, dtype=np.int32)
        dist = np.empty(q_cap, dtype=np.float64)
        h_d = np.empty(h_cap, dtype=np.float64)
        h_p = np.empty(h_cap, dtype=np.int32)
        h_pos = np.full(q_cap, -1, dtype=np.int32)
        tok = 0
        for s in range(s0, s1):
            tok += 1
            st[s] = tok
            lmap[s] = 0
            q_v[0] = s
            q_h[0] = 0
            head = 0
            tail = 1
            while head < tail:
                u = q_v[head]
                h = q_h[head]
                head += 1
                if h >= k_hops:
                    continue
                for idx in range(indptr[u], indptr[u + 1]):
                    nb = indices[idx]
                    if st[nb] != tok and tail < q_cap:
                        st[nb] = tok
                        lmap[nb] = tail
                        q_v[tail] = nb
                        q_h[tail] = h + 1
                        tail += 1
            for p in range(tail):
                dist[p] = 1e30
                h_pos[p] = -1
            dist[0] = 0.0
            h_d[0] = 0.0
            h_p[0] = 0
            h_pos[0] = 0
            h_sz = 1
            while h_sz > 0:
                d = h_d[0]
                p_u = h_p[0]
                h_pos[p_u] = -1
                h_sz -= 1
                if h_sz > 0:
                    ld = h_d[h_sz]
                    lp = h_p[h_sz]
                    pos = 0
                    while True:
                        left = 2 * pos + 1
                        if left >= h_sz:
                            break
                        right = left + 1
                        best = (
                            right if (right < h_sz and h_d[right] < h_d[left]) else left
                        )
                        if h_d[best] < ld:
                            bp = h_p[best]
                            h_d[pos] = h_d[best]
                            h_p[pos] = bp
                            h_pos[bp] = pos
                            pos = best
                        else:
                            break
                    h_d[pos] = ld
                    h_p[pos] = lp
                    h_pos[lp] = pos
                u = q_v[p_u]
                for idx in range(indptr[u], indptr[u + 1]):
                    nb = indices[idx]
                    if st[nb] == tok:
                        p_nb = lmap[nb]
                        nd = d + ew[idx]
                        if nd < dist[p_nb]:
                            dist[p_nb] = nd
                            pos = h_pos[p_nb]
                            if pos < 0:
                                if h_sz >= h_cap:
                                    continue
                                pos = h_sz
                                h_sz += 1
                            else:
                                h_d[pos] = nd
                            while pos > 0:
                                par = (pos - 1) >> 1
                                if nd < h_d[par]:
                                    pp = h_p[par]
                                    h_d[pos] = h_d[par]
                                    h_p[pos] = pp
                                    h_pos[pp] = pos
                                    pos = par
                                else:
                                    break
                            h_d[pos] = nd
                            h_p[pos] = p_nb
                            h_pos[p_nb] = pos
            op = offsets[s]
            for p in range(1, tail):
                nb = q_v[p]
                if nb > s:
                    eu[op] = s
                    ev[op] = nb
                    ed[op] = dist[p] / corr if dist[p] < 1e29 else 0.0
                    op += 1
    return eu, ev, ed


@njit(parallel=True, cache=True)
def exact_fine_dijkstra_for_coarse_pairs(
    indptr: np.ndarray,
    indices: np.ndarray,
    ew: np.ndarray,
    anchor_fine_idx: np.ndarray,
    c_nbr_ptr: np.ndarray,
    c_nbr_idx: np.ndarray,
    max_dist: float,
    corr: float,
    n_threads: int,
) -> np.ndarray:
    """Compute exact fine-mesh truncated Dijkstra distances for coarse pairs."""
    n_c = len(anchor_fine_idx)
    n_v = len(indptr) - 1
    nt = max(1, min(n_threads, n_c))
    fine_to_c = np.full(n_v, -1, dtype=np.int32)
    for c in range(n_c):
        fi = anchor_fine_idx[c]
        if 0 <= fi < n_v:
            fine_to_c[fi] = c

    out_d = np.zeros(len(c_nbr_idx), dtype=np.float64)
    stamps = np.zeros((nt, n_v), dtype=np.int32)
    dists = np.zeros((nt, n_v), dtype=np.float64)
    h_pos_all = np.full((nt, n_v), -1, dtype=np.int32)
    h_d_all = np.empty((nt, n_v), dtype=np.float64)
    h_v_all = np.empty((nt, n_v), dtype=np.int32)
    chunk = (n_c + nt - 1) // nt

    for tid in prange(nt):
        c0 = tid * chunk
        c1 = min(n_c, c0 + chunk)
        st = stamps[tid]
        dist = dists[tid]
        h_pos = h_pos_all[tid]
        h_d = h_d_all[tid]
        h_v = h_v_all[tid]
        tok = 0
        for c in range(c0, c1):
            p0 = c_nbr_ptr[c]
            p1 = c_nbr_ptr[c + 1]
            need = p1 - p0
            if need == 0:
                continue
            src = anchor_fine_idx[c]
            if src < 0 or src >= n_v:
                continue
            tok += 1
            st[src] = tok
            dist[src] = 0.0
            h_d[0] = 0.0
            h_v[0] = src
            h_pos[src] = 0
            h_sz = 1
            found = 0
            while h_sz > 0:
                d = h_d[0]
                u = h_v[0]
                h_pos[u] = -1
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
                        best = (
                            right if (right < h_sz and h_d[right] < h_d[left]) else left
                        )
                        if h_d[best] < ld:
                            bv = h_v[best]
                            h_d[pos] = h_d[best]
                            h_v[pos] = bv
                            h_pos[bv] = pos
                            pos = best
                        else:
                            break
                    h_d[pos] = ld
                    h_v[pos] = lv
                    h_pos[lv] = pos
                if d > max_dist:
                    break
                fc = fine_to_c[u]
                if fc > c:
                    for k in range(p0, p1):
                        if c_nbr_idx[k] == fc:
                            out_d[k] = d / corr
                            found += 1
                            break
                    if found == need:
                        break
                for j in range(indptr[u], indptr[u + 1]):
                    nb = indices[j]
                    nd = d + ew[j]
                    if nd > max_dist:
                        continue
                    if st[nb] != tok:
                        st[nb] = tok
                        dist[nb] = nd
                        pos = h_sz
                        h_sz += 1
                    elif nd < dist[nb]:
                        dist[nb] = nd
                        pos = h_pos[nb]
                        if pos < 0:
                            pos = h_sz
                            h_sz += 1
                    else:
                        continue
                    while pos > 0:
                        par = (pos - 1) >> 1
                        if nd < h_d[par]:
                            pv = h_v[par]
                            h_d[pos] = h_d[par]
                            h_v[pos] = pv
                            h_pos[pv] = pos
                            pos = par
                        else:
                            break
                    h_d[pos] = nd
                    h_v[pos] = nb
                    h_pos[nb] = pos
    return out_d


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

    sum_e1 = 0.0
    for t in prange(n_f):
        i0, i1 = faces[t, 0], faces[t, 1]
        ex = v3d[i1, 0] - v3d[i0, 0]
        ey = v3d[i1, 1] - v3d[i0, 1]
        ez = v3d[i1, 2] - v3d[i0, 2]
        sum_e1 += np.sqrt(ex * ex + ey * ey + ez * ez)
    l_ref = max(sum_e1 / max(n_f, 1), 1e-300)
    eps_l = 1e-12 * l_ref
    eps_a = 1e-12 * l_ref * l_ref

    for t in prange(n_f):
        i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
        e1x = v3d[i1, 0] - v3d[i0, 0]
        e1y = v3d[i1, 1] - v3d[i0, 1]
        e1z = v3d[i1, 2] - v3d[i0, 2]
        e2x = v3d[i2, 0] - v3d[i0, 0]
        e2y = v3d[i2, 1] - v3d[i0, 1]
        e2z = v3d[i2, 2] - v3d[i0, 2]

        x10 = max(np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z), eps_l)
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        area = max(0.5 * np.sqrt(cx * cx + cy * cy + cz * cz), eps_a)

        x20 = (e1x * e2x + e1y * e2y + e1z * e2z) / x10
        y20 = max(2.0 * area / x10, 1e-5 * x10)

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


@njit(cache=True)
def smacof_coarse_rhs(
    uv: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    ew: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    lam_arap: float,
) -> tuple[float, float, float, np.ndarray]:
    """Compute Stage-1 coupled multi-hop geodesic SMACOF + ARAP energy and RHS."""
    n_v = len(uv)
    rhs = np.zeros((n_v, 2), dtype=np.float64)
    e_geo = 0.0
    for e in range(len(eu)):
        i = eu[e]
        j = ev[e]
        w = ew[e]
        tgt = ed[e]
        dx = uv[i, 0] - uv[j, 0]
        dy = uv[i, 1] - uv[j, 1]
        d = np.sqrt(dx * dx + dy * dy)
        diff = d - tgt
        e_geo += 0.5 * w * diff * diff
        if d > 1e-15 * max(tgt, 1e-300):
            fac = w * (tgt / d)
            fx = fac * dx
            fy = fac * dy
            rhs[i, 0] += fx
            rhs[i, 1] += fy
            rhs[j, 0] -= fx
            rhs[j, 1] -= fy

    e_arap = 0.0
    for t in range(len(faces)):
        a = lam_arap * w_areas[t]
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
        c = uc / rn if rn > 1e-15 else 1.0
        s = us / rn if rn > 1e-15 else 0.0

        d00 = j00 - c
        d01 = j01 + s
        d10 = j10 - s
        d11 = j11 - c
        e_arap += 0.5 * a * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11)

        g1x = m00[t]
        g1y = m01[t]
        g2y = m11[t]
        r1x = a * (c * g1x - s * g1y)
        r1y = a * (s * g1x + c * g1y)
        r2x = a * (-s * g2y)
        r2y = a * (c * g2y)
        rhs[i1, 0] += r1x
        rhs[i1, 1] += r1y
        rhs[i2, 0] += r2x
        rhs[i2, 1] += r2y
        rhs[i0, 0] -= r1x + r2x
        rhs[i0, 1] -= r1y + r2y

    return e_geo + e_arap, e_geo, e_arap, rhs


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
    e_arap_c = np.zeros(n_c, dtype=np.float64)
    chunk_sz = (n_f + n_c - 1) // n_c

    for c_id in prange(n_c):
        loc = buf_chunks[c_id]
        loc[:, :] = 0.0
        t_start = c_id * chunk_sz
        t_end = min(n_f, t_start + chunk_sz)
        ea = 0.0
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
def per_face_flipfree_steps(
    uv: np.ndarray, step: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Compute exact per-face maximum step alpha > 0 before triangle inversion."""
    n_f = len(faces)
    if n_f == 0:
        return np.empty(0, dtype=np.float64)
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
        if c0 <= 0.0:
            best = 0.0
        elif c1 < 0.0:
            disc = c1 * c1 - 4.0 * c2 * c0
            if disc >= 0.0:
                q = 0.5 * (-c1 + np.sqrt(disc))
                if q > 0.0:
                    r1 = c0 / q
                    if r1 > 0.0 and r1 < best:
                        best = r1
        else:
            if c2 < 0.0:
                disc = c1 * c1 - 4.0 * c2 * c0
                q = 0.5 * (c1 + np.sqrt(disc))
                r1 = q / (-c2)
                if r1 > 0.0 and r1 < best:
                    best = r1
        min_per_face[t] = best

    return min_per_face


@njit(cache=True)
def max_flipfree_step(uv: np.ndarray, step: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact maximum step size alpha > 0 before any triangle flips."""
    if len(faces) == 0:
        return 1e30
    return float(np.min(per_face_flipfree_steps(uv, step, faces)))


@njit(cache=True)
def sparse_local_velocity_smooth(
    uv: np.ndarray,
    cur_dir: np.ndarray,
    faces: np.ndarray,
    seed_faces: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    expand_rings: int = 5,
    max_sweeps: int = 10,
    n_jacobi: int = 3,
    omega: float = 0.75,
) -> None:
    """Apply translation-invariant Jacobi velocity smoothing around flip-limiting faces."""
    n_v = len(uv)
    if len(seed_faces) == 0 or n_v == 0 or len(faces) == 0:
        return

    visited = np.zeros(n_v, dtype=np.int8)
    q_v = np.empty(n_v, dtype=np.int32)
    q_r = np.empty(n_v, dtype=np.int32)
    tail = 0
    for k in range(len(seed_faces)):
        t = seed_faces[k]
        for c in range(3):
            v = faces[t, c]
            if visited[v] == 0 and tail < n_v:
                visited[v] = 1
                q_v[tail] = v
                q_r[tail] = 0
                tail += 1

    head = 0
    while head < tail:
        u = q_v[head]
        r = q_r[head]
        head += 1
        if r >= expand_rings:
            continue
        for idx in range(indptr[u], indptr[u + 1]):
            nb = indices[idx]
            if visited[nb] == 0 and tail < n_v:
                visited[nb] = 1
                q_v[tail] = nb
                q_r[tail] = r + 1
                tail += 1

    roi_verts = q_v[:tail]
    sub_f_idx = np.empty(len(faces), dtype=np.int32)
    n_sf = 0
    for t in range(len(faces)):
        if visited[faces[t, 0]] or visited[faces[t, 1]] or visited[faces[t, 2]]:
            sub_f_idx[n_sf] = t
            n_sf += 1
    if n_sf == 0:
        return
    sub_faces = faces[sub_f_idx[:n_sf]]

    active = np.zeros(n_v, dtype=np.int8)
    act_list = np.empty(tail, dtype=np.int32)
    tmp = np.empty((tail, 2), dtype=np.float64)

    for _ in range(max_sweeps):
        af_sub = per_face_flipfree_steps(uv, cur_dir, sub_faces)
        min_af = 1e30
        for k in range(tail):
            active[roi_verts[k]] = 0
        n_act = 0
        for k in range(n_sf):
            a = af_sub[k]
            if a < min_af:
                min_af = a
            if a < 1.15:
                for c in range(3):
                    v = sub_faces[k, c]
                    # Only ROI vertices may be activated: act_list and tmp hold
                    # ``tail`` entries and the reset above clears ROI vertices only.
                    if visited[v] and active[v] == 0:
                        active[v] = 1
                        act_list[n_act] = v
                        n_act += 1
        if min_af >= 1.12 or n_act == 0:
            break
        for _ in range(2):
            prev_n = n_act
            for k in range(prev_n):
                u = act_list[k]
                for idx in range(indptr[u], indptr[u + 1]):
                    nb = indices[idx]
                    if visited[nb] and active[nb] == 0 and n_act < tail:
                        active[nb] = 1
                        act_list[n_act] = nb
                        n_act += 1

        for _ in range(n_jacobi):
            for k in range(n_act):
                v = act_list[k]
                p0 = indptr[v]
                p1 = indptr[v + 1]
                deg = p1 - p0
                if deg <= 0:
                    tmp[k, 0] = cur_dir[v, 0]
                    tmp[k, 1] = cur_dir[v, 1]
                    continue
                sx = 0.0
                sy = 0.0
                for idx in range(p0, p1):
                    nb = indices[idx]
                    sx += cur_dir[nb, 0]
                    sy += cur_dir[nb, 1]
                tmp[k, 0] = (1.0 - omega) * cur_dir[v, 0] + omega * (sx / deg)
                tmp[k, 1] = (1.0 - omega) * cur_dir[v, 1] + omega * (sy / deg)
            for k in range(n_act):
                v = act_list[k]
                cur_dir[v, 0] = tmp[k, 0]
                cur_dir[v, 1] = tmp[k, 1]


@njit(parallel=True, cache=True)
def fine_coupled_fg(
    uv: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    ew: np.ndarray,
    beta_stiff: float,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    areas: np.ndarray,
    c_arap: float,
    c_area: float,
    c_sd: float,
    buf_chunks: np.ndarray,
    want_grad: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate coupled multi-hop geodesic + equiareal + ARAP + SymDir energy & grad."""
    n_v = len(uv)
    n_e = len(eu)
    n_f = len(faces)
    n_c = buf_chunks.shape[0]
    e_tri_c = np.zeros(n_c, dtype=np.float64)
    e_arap_c = np.zeros(n_c, dtype=np.float64)
    e_area_c = np.zeros(n_c, dtype=np.float64)
    e_sd_c = np.zeros(n_c, dtype=np.float64)
    bad_flag = np.zeros(n_c, dtype=np.int32)
    f_chunk = (n_f + n_c - 1) // n_c

    for c_id in prange(n_c):
        loc = buf_chunks[c_id]
        if want_grad:
            loc[:, :] = 0.0
        ts = c_id * f_chunk
        te = min(n_f, ts + f_chunk)
        et = 0.0
        ea_sum = 0.0
        el_sum = 0.0
        es_sum = 0.0
        for t in range(ts, te):
            a = areas[t]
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
            e_ar = 0.5 * (frob_sq + 2.0 - 2.0 * tr_r)
            log_d = np.log(det_j)
            e_la = 0.5 * log_d * log_d
            inv_d2 = 1.0 / (det_j * det_j)
            e_sd = 0.25 * (frob_sq * (1.0 + inv_d2) - 4.0)
            wa_ar = a * c_arap * e_ar
            wa_la = a * c_area * e_la
            wa_sd = a * c_sd * e_sd
            ea_sum += wa_ar
            el_sum += wa_la
            es_sum += wa_sd
            et += wa_ar + wa_la + wa_sd

            if want_grad:
                psi_s = c_arap * 0.5 * (1.0 - 1.0 / tr_r) + c_sd * 0.25 * (1.0 + inv_d2)
                psi_d = (
                    -c_arap / tr_r
                    + c_area * (log_d / det_j)
                    - c_sd * 0.5 * frob_sq * inv_d2 / det_j
                )
                cs = 2.0 * a * psi_s
                cd = a * psi_d
                p00 = cs * j00 + cd * j11
                p01 = cs * j01 - cd * j10
                p10 = cs * j10 - cd * j01
                p11 = cs * j11 + cd * j00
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
        e_arap_c[c_id] = ea_sum
        e_area_c[c_id] = el_sum
        e_sd_c[c_id] = es_sum

    if np.sum(bad_flag) > 0:
        bad_grad = (
            np.zeros((n_v, 2), dtype=np.float64)
            if want_grad
            else np.zeros((1, 2), dtype=np.float64)
        )
        return np.inf, bad_grad, np.full(4, np.inf, dtype=np.float64)

    e_edge_c = np.zeros(n_c, dtype=np.float64)
    e_chunk = (n_e + n_c - 1) // n_c
    for c_id in prange(n_c):
        es = c_id * e_chunk
        ee = min(n_e, es + e_chunk)
        eg = 0.0
        loc = buf_chunks[c_id]
        for e in range(es, ee):
            i = eu[e]
            j = ev[e]
            w = ew[e]
            tgt = ed[e]
            if tgt <= 1e-12:
                continue
            dx = uv[i, 0] - uv[j, 0]
            dy = uv[i, 1] - uv[j, 1]
            d = np.sqrt(dx * dx + dy * dy)
            diff = d - tgt
            d_min_valid = 1e-15 * tgt
            if diff > 0.0 and beta_stiff > 0.0:
                rel = diff / tgt
                eg += 0.5 * w * diff * diff * (1.0 + beta_stiff * rel * rel)
                if want_grad and d > d_min_valid:
                    gf = w * diff * (1.0 + 2.0 * beta_stiff * rel * rel) / d
                    gx = gf * dx
                    gy = gf * dy
                    loc[i, 0] += gx
                    loc[i, 1] += gy
                    loc[j, 0] -= gx
                    loc[j, 1] -= gy
            else:
                eg += 0.5 * w * diff * diff
                if want_grad and d > d_min_valid:
                    gf = w * diff / d
                    gx = gf * dx
                    gy = gf * dy
                    loc[i, 0] += gx
                    loc[i, 1] += gy
                    loc[j, 0] -= gx
                    loc[j, 1] -= gy
        e_edge_c[c_id] = eg

    grad = (
        np.empty((n_v, 2), dtype=np.float64)
        if want_grad
        else np.zeros((1, 2), dtype=np.float64)
    )
    if want_grad:
        v_chunk = (n_v + n_c - 1) // n_c
        for c_id in prange(n_c):
            vs = c_id * v_chunk
            ve = min(n_v, vs + v_chunk)
            for v in range(vs, ve):
                gx = 0.0
                gy = 0.0
                for k_id in range(n_c):
                    gx += buf_chunks[k_id, v, 0]
                    gy += buf_chunks[k_id, v, 1]
                grad[v, 0] = gx
                grad[v, 1] = gy

    e_ring_tot = float(np.sum(e_edge_c))
    terms = np.empty(4, dtype=np.float64)
    terms[0] = e_ring_tot
    terms[1] = float(np.sum(e_arap_c))
    terms[2] = float(np.sum(e_area_c))
    terms[3] = float(np.sum(e_sd_c))
    return float(np.sum(e_tri_c)) + e_ring_tot, grad, terms


# =============================================================================
# Pure-NumPy Geometry, Graph & Solver Helpers
# =============================================================================


def _min_normalized_det(
    uv: np.ndarray, faces: np.ndarray, tri_areas: np.ndarray
) -> float:
    """Return minimum normalized Jacobian determinant ``A_2D / A_3D`` over faces."""
    if len(faces) == 0:
        return 1.0
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    return float(np.min(areas / np.maximum(tri_areas, 1e-300)))


def untangle_garanzha_all(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    tri_areas: np.ndarray,
    max_passes: int = 6,
    uv_fallback: Optional[np.ndarray] = None,
    local_only: bool = False,
    min_det_tol: float = 1e-12,
    min_det_margin: float = 0.03,
) -> np.ndarray:
    """Eliminate inverted or nearly collapsed triangles via Garanzha untangling.

    Solves each disconnected pocket independently with a decaying continuation
    schedule, safeguards degenerate micro-triangles, and optionally lifts
    barely-positive triangles above ``min_det_margin``. Falls back to a
    full-mesh pass (fixing 1 translation anchor, or returning ``uv_fallback``
    if provided) unless ``local_only=True``.
    """
    if len(faces) == 0:
        return uv.copy()
    v0_init, v1_init, v2_init = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    areas_init = 0.5 * (
        (v1_init[:, 0] - v0_init[:, 0]) * (v2_init[:, 1] - v0_init[:, 1])
        - (v2_init[:, 0] - v0_init[:, 0]) * (v1_init[:, 1] - v0_init[:, 1])
    )
    ndet0 = areas_init / np.maximum(tri_areas, 1e-300)
    effective_margin = 0.0 if local_only else max(0.0, float(min_det_margin))
    # Local-only callers (warm start, Stage 1b) accept the result only when the
    # displacement stays small, so they keep the minimal 1e-4 untangling target.
    main_stop_det = 1e-4 if local_only else max(0.02, effective_margin)
    if float(np.min(ndet0)) > max(1e-4, effective_margin):
        return uv.copy()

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

    # Regularize ultra-tiny 3D defect triangles (< 0.1% of mean area) with equilateral
    # frames so neighbors cannot crush them during barrier untangling.
    mean_a_global = float(np.mean(tri_areas))
    micro_mask = tri_areas < (1e-3 * mean_a_global)
    if np.any(micro_mask):
        u_areas = np.maximum(tri_areas, 1e-3 * mean_a_global)
        u_m00, u_m01, u_m11 = m00.copy(), m01.copy(), m11.copy()
        side = np.sqrt((4.0 / np.sqrt(3.0)) * u_areas[micro_mask])
        u_m00[micro_mask] = 1.0 / side
        u_m01[micro_mask] = -1.0 / (np.sqrt(3.0) * side)
        u_m11[micro_mask] = 2.0 / (np.sqrt(3.0) * side)
    else:
        u_areas, u_m00, u_m01, u_m11 = tri_areas, m00, m01, m11

    # Number of faces incident to each vertex, used to find subpatch vertices that
    # also touch faces outside the subpatch without scanning the whole mesh.
    vf_count = np.bincount(faces.ravel(), minlength=n_v)

    def _solve_subpatch(
        cur_uv: np.ndarray,
        in_f_idx: np.ndarray,
        stop_det: float = 1e-4,
        maxiter: int = 90,
    ) -> np.ndarray:
        if len(in_f_idx) == 0:
            return cur_uv
        cf = faces[in_f_idx]
        sv, sf_flat = np.unique(cf, return_inverse=True)
        sf = sf_flat.reshape(cf.shape).astype(np.int64)
        # A vertex is pinned when some incident face lies outside the subpatch.
        in_count = np.bincount(sf_flat.ravel(), minlength=len(sv))
        out_touch_sv = vf_count[sv] > in_count
        free_idx = np.flatnonzero(~out_touch_sv).astype(np.int64)
        if len(free_idx) == len(sv) and len(free_idx) > 1:
            # Whole mesh selected on small synthetic meshes: pin 1 vertex for translation.
            free_idx = free_idx[1:]
        if len(free_idx) == 0:
            return cur_uv

        sm00, sm01, sm11 = u_m00[in_f_idx], u_m01[in_f_idx], u_m11[in_f_idx]
        sareas = u_areas[in_f_idx]
        true_sareas = tri_areas[in_f_idx]
        # Rescale coordinates and inverse frames by l_sub so L-BFGS-B is strictly scale-invariant.
        l_sub = float(np.sqrt(max(float(np.mean(sareas)), 1e-300)))
        uv_sub = cur_uv[sv] / l_sub
        sm00_nd = sm00 * l_sub
        sm01_nd = sm01 * l_sub
        sm11_nd = sm11 * l_sub
        sareas_nd = np.maximum(sareas / (l_sub * l_sub), 0.1)
        true_sareas_nd = np.maximum(true_sareas / (l_sub * l_sub), 1e-300)

        def _eval_min_det(u_s: np.ndarray) -> float:
            sv0, sv1, sv2 = u_s[sf[:, 0]], u_s[sf[:, 1]], u_s[sf[:, 2]]
            return float(
                np.min(
                    0.5
                    * (
                        (sv1[:, 0] - sv0[:, 0]) * (sv2[:, 1] - sv0[:, 1])
                        - (sv2[:, 0] - sv0[:, 0]) * (sv1[:, 1] - sv0[:, 1])
                    )
                    / true_sareas_nd
                )
            )

        d_min_init = _eval_min_det(uv_sub)
        x = uv_sub[free_idx].ravel().copy()
        best_x = x.copy()
        best_d = d_min_init

        for round_k in range(10):
            uv_sub[free_idx, 0] = x[0::2]
            uv_sub[free_idx, 1] = x[1::2]
            d_min = _eval_min_det(uv_sub)
            if d_min > best_d:
                best_d = d_min
                best_x = x.copy()
            if d_min > stop_det and round_k >= 1:
                break
            if d_min <= 0.0:
                eps = max(1e-11, float(np.sqrt(1e-16 + 0.04 * (d_min * d_min))))
            else:
                eps = max(1e-8, 0.2 * d_min)
            if round_k >= 3:
                # Enter Theorem 3 regime eps in (0, 1) with monotone decay down to ~3e-5.
                eps = min(eps, 0.45 * (0.20 ** (round_k - 3)))
            res = opt.minimize(
                garanzha_subpatch_fg,
                x,
                args=(free_idx, uv_sub, sf, sm00_nd, sm01_nd, sm11_nd, sareas_nd, eps),
                method="L-BFGS-B",
                jac=True,
                options={"maxiter": maxiter, "ftol": 1e-12, "gtol": 1e-8},
            )
            x = res.x

        uv_sub[free_idx, 0] = x[0::2]
        uv_sub[free_idx, 1] = x[1::2]
        d_final = _eval_min_det(uv_sub)
        if best_d > d_final:
            uv_sub[free_idx, 0] = best_x[0::2]
            uv_sub[free_idx, 1] = best_x[1::2]
            d_final = best_d

        if d_min_init > 0.0 and d_final <= d_min_init:
            return cur_uv
        cur_uv = cur_uv.copy()
        cur_uv[sv] = uv_sub * l_sub
        return cur_uv

    def _solve_components(
        cur_uv: np.ndarray,
        seed_faces: np.ndarray,
        ring_r: int,
        stop_det: float,
        maxiter: int,
    ) -> np.ndarray:
        mask_v = np.zeros(n_v, dtype=bool)
        mask_v[faces[seed_faces].ravel()] = True
        for _ in range(ring_r):
            mask_v = mask_v | (v_adj.dot(mask_v.astype(np.int32)) > 0)
        sel_v = np.flatnonzero(mask_v)
        if len(sel_v) == 0:
            return cur_uv
        sub_adj = v_adj[sel_v][:, sel_v]
        _, labels = csgraph.connected_components(sub_adj, directed=False)
        # Faces with all three vertices selected belong to exactly one component,
        # because their edges connect those vertices in ``sub_adj``.
        in_sel = mask_v[faces[:, 0]] & mask_v[faces[:, 1]] & mask_v[faces[:, 2]]
        sel_f = np.flatnonzero(in_sel)
        if len(sel_f) == 0:
            return cur_uv
        v_label = np.full(n_v, -1, dtype=np.int64)
        v_label[sel_v] = labels
        f_label = v_label[faces[sel_f, 0]]
        order = np.argsort(f_label, kind="stable")
        sel_f = sel_f[order]
        f_label = f_label[order]
        bounds = np.flatnonzero(np.diff(f_label)) + 1
        for comp_f in np.split(sel_f, bounds):
            cur_uv = _solve_subpatch(cur_uv, comp_f, stop_det=stop_det, maxiter=maxiter)
        return cur_uv

    for p_idx in range(max_passes):
        v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
        areas = 0.5 * (
            (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
            - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
        )
        bad_f = np.flatnonzero(areas / np.maximum(tri_areas, 1e-300) <= 1e-4)
        if len(bad_f) == 0:
            break
        ring_r = 5 + 5 * p_idx
        uv = _solve_components(
            uv,
            bad_f,
            ring_r=ring_r,
            stop_det=main_stop_det,
            maxiter=90,
        )

    if (
        effective_margin > 0.0
        and _min_normalized_det(uv, faces, tri_areas) > min_det_tol
    ):
        for m_pass in range(2):
            v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
            areas = 0.5 * (
                (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
                - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
            )
            sliver_f = np.flatnonzero(
                areas / np.maximum(tri_areas, 1e-300) < effective_margin
            )
            if len(sliver_f) == 0:
                break
            uv = _solve_components(
                uv,
                sliver_f,
                ring_r=5 + 4 * m_pass,
                stop_det=max(0.06, 1.8 * effective_margin),
                maxiter=60,
            )

    if not local_only and _min_normalized_det(uv, faces, tri_areas) <= min_det_tol:
        uv_full = _solve_subpatch(
            uv.copy(), np.arange(len(faces)), stop_det=0.01, maxiter=100
        )
        if _min_normalized_det(uv_full, faces, tri_areas) > min_det_tol:
            return uv_full
        if (
            uv_fallback is not None
            and _min_normalized_det(uv_fallback, faces, tri_areas) > min_det_tol
        ):
            return uv_fallback.copy()
        if count_flipped_triangles_np(uv_full, faces) < count_flipped_triangles_np(
            uv, faces
        ):
            return uv_full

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
    if not np.isfinite(tr) or tr <= 1e-300:
        return None
    reg = max(1e-10 * tr / ka, 1e-300)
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


def _build_positive_cot_laplacian(
    l_arap: sp.csc_matrix, n_v: int, min_weight: float
) -> sp.csc_matrix:
    """Build SPD-clamped positive cotangent Laplacian from an ARAP stiffness matrix."""
    l_coo = l_arap.tocoo()
    off = l_coo.row != l_coo.col
    r_o = l_coo.row[off]
    c_o = l_coo.col[off]
    w_o = np.maximum(-l_coo.data[off], float(min_weight))
    return sp.csc_matrix(
        (
            np.concatenate([-w_o, np.bincount(r_o, weights=w_o, minlength=n_v)]),
            (
                np.concatenate([r_o, np.arange(n_v)]),
                np.concatenate([c_o, np.arange(n_v)]),
            ),
        ),
        shape=(n_v, n_v),
    )


def _build_edge_graph_csr(v3d: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """Build symmetric CSR adjacency graph weighted by Euclidean 3D edge lengths."""
    n_v = len(v3d)
    edges = igl.edges(faces)
    elen = np.linalg.norm(v3d[edges[:, 0]] - v3d[edges[:, 1]], axis=1)
    return sp.csr_matrix(
        (
            np.concatenate([elen, elen]),
            (
                np.concatenate([edges[:, 0], edges[:, 1]]),
                np.concatenate([edges[:, 1], edges[:, 0]]),
            ),
        ),
        shape=(n_v, n_v),
    )


def _degree_balanced_weights(
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    n_v: int,
    orig_area: float,
    scale_mult: float = 1.0,
) -> np.ndarray:
    """Compute dimensionless degree-balanced geodesic spring weights."""
    deg = np.bincount(eu, minlength=n_v) + np.bincount(ev, minlength=n_v)
    mdeg = float(np.mean(deg))
    ew = 0.5 * (mdeg / np.maximum(deg[eu], 1) + mdeg / np.maximum(deg[ev], 1))
    denom = max(float(np.sum(ew * ed * ed)), 1e-300)
    return float(scale_mult) * ew * (orig_area / denom)


def _map_boundary_to_circle(v3d: np.ndarray, bnd: np.ndarray) -> np.ndarray:
    """Map ordered boundary loop onto the unit circle with strict positive angular spacing."""
    nb = len(bnd)
    nxt = np.roll(bnd, -1)
    elen = np.linalg.norm(v3d[nxt] - v3d[bnd], axis=1)
    tot = float(np.sum(elen))
    if not np.isfinite(tot) or tot <= 1e-300:
        angles = np.linspace(0.0, 2.0 * np.pi, nb, endpoint=False)
    else:
        floor = 1e-7 * (tot / nb)
        elen = np.maximum(elen, floor)
        cum = np.concatenate([[0.0], np.cumsum(elen[:-1])])
        angles = 2.0 * np.pi * (cum / float(np.sum(elen)))
    return np.column_stack([np.cos(angles), np.sin(angles)])


def _tutte_init_positive_cot(
    v3d: np.ndarray,
    faces: np.ndarray,
    bnd: np.ndarray,
    l_pos: sp.csc_matrix,
    orig_area: float,
    ref_verts: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute strictly flip-free Tutte initialization from a positive cot Laplacian."""
    n_v = len(v3d)
    bc = _map_boundary_to_circle(v3d, bnd.astype(np.int64))
    if len(bnd) >= n_v:
        uv = np.zeros((n_v, 2), dtype=np.float64)
        uv[bnd.astype(np.int64)] = bc
    else:
        mq_t = igl.min_quad_with_fixed_data()
        ok = igl.min_quad_with_fixed_precompute(
            l_pos, bnd.astype(np.int64), sp.csc_matrix((0, n_v)), True, mq_t
        )
        if ok is False:
            raise RuntimeError(
                "Tutte positive-cotangent Cholesky factorization failed."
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
    if float(np.sum(signed)) < 0.0:
        uv[:, 0] = -uv[:, 0]
    uv = scale_to_area(uv, faces, orig_area)
    if ref_verts is not None:
        uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
    return uv


def _run_smacof_loop(
    uv: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    ew: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    l_arap: sp.csc_matrix,
    lam_arap: float,
    n_iters: int,
    anderson_mem: int,
    orig_area: float = 1.0,
    tol: float = 1e-6,
    cb: Optional[Callable] = None,
    prolong_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    snap_stride: int = 1,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Optional[Callable[[], bool]] = None,
    history: Optional[list[dict]] = None,
    stage_name: str = "stage1a",
    t0_wall: Optional[float] = None,
) -> tuple[np.ndarray, float]:
    """Run Anderson-accelerated coupled k-ring SMACOF + ARAP fixed-point loop."""
    if should_cancel is not None and should_cancel():
        raise RigaCancelledError()
    uv = uv - uv.mean(axis=0, keepdims=True)
    n_v = len(uv)
    lw_r = np.concatenate([eu, ev, np.arange(n_v, dtype=np.int32)])
    lw_col = np.concatenate([ev, eu, np.arange(n_v, dtype=np.int32)])
    diag_w = np.bincount(eu, weights=ew, minlength=n_v) + np.bincount(
        ev, weights=ew, minlength=n_v
    )
    lw = sp.csc_matrix((np.concatenate([-ew, -ew, diag_w]), (lw_r, lw_col)), (n_v, n_v))
    hc = (lw + lam_arap * l_arap).tocsc()

    mq = igl.min_quad_with_fixed_data()
    ok = igl.min_quad_with_fixed_precompute(
        hc, np.array([0], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq
    )
    if ok is False:
        raise RuntimeError("SMACOF Cholesky precompute failed (disconnected mesh?).")
    z1 = np.zeros((1, 2), dtype=np.float64)
    z0 = np.zeros((0, 2), dtype=np.float64)

    g_hist: list[np.ndarray] = []
    f_hist: list[np.ndarray] = []
    max_hist = max(2, int(anderson_mem))
    e_curr, e_geo, e_arap, rhs = smacof_coarse_rhs(
        uv, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
    )
    if history is not None:
        history.append(
            {
                "stage": stage_name,
                "iter": 0,
                "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                "energy": float(e_curr),
                "e_geo": float(e_geo),
                "e_arap": float(e_arap),
                "rel_dE": 0.0,
                "step_rms": 0.0,
                "aa_accepted": False,
            }
        )

    small_streak = 0
    area_scale = max(float(orig_area), 1e-300)
    last_snap_t = -1e30

    for it in range(n_iters):
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()
        uv_next = igl.min_quad_with_fixed_solve(mq, -rhs, z1, z0)
        uv_next -= uv_next.mean(axis=0, keepdims=True)
        fr = (uv_next - uv).ravel()
        g_hist.append(uv_next.ravel().copy())
        f_hist.append(fr.copy())
        if len(g_hist) > max_hist:
            g_hist.pop(0)
            f_hist.pop(0)

        e_next, e_geo_next, e_arap_next, r_next = smacof_coarse_rhs(
            uv_next, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
        )
        aa_accepted = False
        ua = _anderson_extrapolate(g_hist, f_hist, n_v, center=True)
        if ua is not None:
            ea, ega, eaa, ra = smacof_coarse_rhs(
                ua, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
            )
            if ea < e_next:
                uv_next, e_next, e_geo_next, e_arap_next, r_next = (
                    ua,
                    ea,
                    ega,
                    eaa,
                    ra,
                )
                aa_accepted = True

        step_rms = float(
            np.sqrt(np.mean(np.sum((uv_next - uv) ** 2, axis=1)) / area_scale)
        )
        rel_de = (e_curr - e_next) / max(abs(e_curr), area_scale * 1e-12)

        uv, e_curr, e_geo, e_arap, rhs = (
            uv_next,
            e_next,
            e_geo_next,
            e_arap_next,
            r_next,
        )

        if history is not None:
            history.append(
                {
                    "stage": stage_name,
                    "iter": it + 1,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "energy": float(e_curr),
                    "e_geo": float(e_geo),
                    "e_arap": float(e_arap),
                    "rel_dE": float(rel_de),
                    "step_rms": float(step_rms),
                    "aa_accepted": aa_accepted,
                }
            )

        if tol > 0.0 and it >= 4 and 0.0 <= rel_de < tol and step_rms < tol:
            small_streak += 1
        else:
            small_streak = 0
        done = small_streak >= 2 or it == n_iters - 1

        if cb is not None and (it == 0 or (it + 1) % max(1, snap_stride) == 0 or done):
            now_t = time.perf_counter()
            if (
                snapshot_min_interval_s <= 0.0
                or it == 0
                or done
                or (now_t - last_snap_t) >= snapshot_min_interval_s
            ):
                last_snap_t = now_t
                uv_snap = prolong_fn(uv) if prolong_fn is not None else uv
                cb = _emit_snapshot(
                    cb,
                    uv_snap,
                    iteration=it + 1,
                    max_iters=int(n_iters),
                    energy=float(e_curr),
                )

        if small_streak >= 2:
            break

    return uv, float(e_curr)


def _run_sobolev_lbfgs(
    uv: np.ndarray,
    mq_s: igl.min_quad_with_fixed_data,
    q_prec: sp.csc_matrix,
    fg_fn: Callable[[np.ndarray, bool], tuple[float, np.ndarray, np.ndarray]],
    faces: np.ndarray,
    tri_areas: np.ndarray,
    orig_area: float,
    n_iters: int,
    lbfgs_mem: int,
    gtol: float = 1e-6,
    ftol: float = 1e-7,
    cb: Optional[Callable] = None,
    prolong_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    snap_stride: int = 1,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Optional[Callable[[], bool]] = None,
    history: Optional[list[dict]] = None,
    stage_name: str = "stage3",
    t0_wall: Optional[float] = None,
    enable_local_step_smoothing: bool = False,
    stats_out: Optional[dict] = None,
) -> tuple[np.ndarray, float]:
    """Run flip-free Sobolev-preconditioned L-BFGS with steepest reset & Armijo."""
    if should_cancel is not None and should_cancel():
        raise RigaCancelledError()
    z0 = np.zeros((0, 2), dtype=np.float64)
    area_scale = max(float(orig_area), 1e-300)
    eps_area = 1e-16 * area_scale
    alphas_taken: list[float] = []
    flip_capped_iters = 0
    local_smoothed_iters = 0
    converged_tol = False
    # Why the loop ended: "max_iters", "gtol", "ftol", "line_search" or "no_descent".
    exit_reason = "max_iters"
    # Flip-free step bound of the search that failed, when exit_reason is "line_search".
    failed_a_flip = np.inf

    def _populate_stats(*, nonfinite_abort: bool = False) -> None:
        if stats_out is None:
            return
        step_sum = float(sum(alphas_taken))
        median_step = float(np.median(alphas_taken)) if alphas_taken else 0.0
        small_steps = len(alphas_taken) == 0 or (step_sum < 1.0 and median_step < 1e-2)
        # A stall means the flip-free bound kept the steps small. A line search that
        # fails with a loose bound, or a non-descent exit, means the energy is already
        # at a numerical minimum, which is convergence rather than a stall.
        cap_binding = (exit_reason == "line_search" and failed_a_flip < 1e-2) or (
            len(alphas_taken) > 0 and 2 * flip_capped_iters >= len(alphas_taken)
        )
        stalled = bool(
            nonfinite_abort
            or (
                n_iters >= 10
                and not converged_tol
                and exit_reason in ("max_iters", "line_search")
                and small_steps
                and cap_binding
            )
        )
        stats_out.clear()
        stats_out.update(
            {
                "iters_run": len(alphas_taken),
                "step_sum": step_sum,
                "median_step": median_step,
                "flip_capped_iters": int(flip_capped_iters),
                "local_smoothed_iters": int(local_smoothed_iters),
                "converged_tol": bool(converged_tol),
                "exit_reason": "nonfinite" if nonfinite_abort else exit_reason,
                "nonfinite_abort": bool(nonfinite_abort),
                "stalled": stalled,
            }
        )

    f_val, grad, terms = fg_fn(uv, True)
    if not np.isfinite(f_val):
        _populate_stats(nonfinite_abort=True)
        return uv, float(f_val)

    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rho_list: list[float] = []
    gamma_bb = 1.0
    small_f_streak = 0
    cap_streak = 0
    indptr_nb: Optional[np.ndarray] = None
    indices_nb: Optional[np.ndarray] = None

    if history is not None:
        grad_rms0 = float(np.sqrt(np.sum(grad * grad) / area_scale))
        history.append(
            {
                "stage": stage_name,
                "iter": 0,
                "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                "energy": float(f_val),
                "e_ring": float(terms[0]),
                "e_arap": float(terms[1]),
                "e_area": float(terms[2]),
                "e_sd": float(terms[3]),
                "grad_rms": grad_rms0,
                "gtp_norm": 0.0,
                "rel_dE": 0.0,
                "alpha": 0.0,
                "alpha_flip": 0.0,
                "gamma_bb": float(gamma_bb),
                "reset_used": False,
                "local_smoothed": False,
                "min_det_j": _min_normalized_det(uv, faces, tri_areas),
            }
        )

    last_snap_t = -1e30
    for it in range(n_iters):
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()
        grad_rms = float(np.sqrt(np.sum(grad * grad) / area_scale))
        if gtol > 0.0 and grad_rms < gtol:
            converged_tol = True
            exit_reason = "gtol"
            break

        q = grad.copy()
        alphas: list[float] = []
        for s_i, y_i, rho_i in zip(
            reversed(s_list), reversed(y_list), reversed(rho_list)
        ):
            a_i = rho_i * float(np.sum(s_i * q))
            alphas.append(a_i)
            q -= a_i * y_i
        alphas.reverse()

        z = gamma_bb * igl.min_quad_with_fixed_solve(mq_s, -q, z0, z0)
        for s_i, y_i, rho_i, a_i in zip(s_list, y_list, rho_list, alphas):
            b_i = rho_i * float(np.sum(y_i * z))
            z += (a_i - b_i) * s_i

        p = -z
        p -= p.mean(axis=0, keepdims=True)
        gtp = float(np.sum(grad * p))
        reset_used = False
        if gtp >= 0.0:
            reset_used = True
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            gamma_bb = 1.0
            p = -igl.min_quad_with_fixed_solve(mq_s, -grad, z0, z0)
            p -= p.mean(axis=0, keepdims=True)
            gtp = float(np.sum(grad * p))
            if gtp >= 0.0:
                exit_reason = "no_descent"
                break

        def _armijo_search(search_dir: np.ndarray, dir_deriv: float):
            nonlocal indptr_nb, indices_nb
            af_raw = max_flipfree_step(uv, search_dir, faces)
            al_raw = min(1.0, 0.92 * af_raw)

            if (
                enable_local_step_smoothing
                and len(faces) > 1
                and al_raw < 0.05
                and (cap_streak >= 1 or af_raw < 1e-4)
            ):
                if indptr_nb is None:
                    q_csr = q_prec.tocsr()
                    q_nodiag = (q_csr - sp.diags(q_csr.diagonal())).tocsr()
                    q_nodiag.eliminate_zeros()
                    indptr_nb = q_nodiag.indptr.astype(np.int32)
                    indices_nb = q_nodiag.indices.astype(np.int32)
                s_centered = search_dir - search_dir.mean(axis=0, keepdims=True)
                af_f = per_face_flipfree_steps(uv, s_centered, faces)
                kth_bulk = max(1, min(len(faces) - 1, len(faces) // 1000))
                af_bulk = float(np.partition(af_f, kth_bulk)[kth_bulk])
                al_bulk = min(1.0, 0.90 * af_bulk)
                if al_bulk > 4.0 * max(al_raw, 1e-30):
                    seed_f = np.flatnonzero(af_f < (1.25 * al_bulk)).astype(np.int32)
                    if 0 < len(seed_f) < max(50, len(faces) // 20):
                        cur_dir = (al_bulk * s_centered).copy()
                        sparse_local_velocity_smooth(
                            uv,
                            cur_dir,
                            faces,
                            seed_f,
                            indptr_nb,
                            indices_nb,
                            expand_rings=5,
                            max_sweeps=10,
                            n_jacobi=3,
                            omega=0.75,
                        )
                        af_loc = max_flipfree_step(uv, cur_dir, faces)
                        gtp_loc = float(np.sum(grad * cur_dir))
                        al_loc = min(1.0, 0.90 * af_loc)
                        if gtp_loc < 0.0 and (al_loc * gtp_loc) < (al_raw * dir_deriv):
                            al = al_loc
                            for _ in range(8):
                                if al <= 0.0:
                                    break
                                cand = uv + al * cur_dir
                                cf, _, cterms = fg_fn(cand, False)
                                if (
                                    np.isfinite(cf)
                                    and cf <= f_val + 1e-4 * al * gtp_loc
                                ):
                                    return (
                                        True,
                                        cand,
                                        cf,
                                        cterms,
                                        al * al_bulk,
                                        af_raw,
                                        True,
                                    )
                                al *= 0.5

            al = al_raw
            for _ in range(20):
                if al <= 0.0:
                    break
                cand = uv + al * search_dir
                cf, _, cterms = fg_fn(cand, False)
                if np.isfinite(cf) and cf <= f_val + 1e-4 * al * dir_deriv:
                    return True, cand, cf, cterms, al, af_raw, False
                al *= 0.5
            return False, uv, f_val, terms, al, af_raw, False

        accepted, uv_try, f_try, terms_try, alpha, a_flip, used_local = _armijo_search(
            p, gtp
        )
        if not accepted and (len(s_list) > 0 or gamma_bb != 1.0):
            reset_used = True
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            gamma_bb = 1.0
            p = -igl.min_quad_with_fixed_solve(mq_s, -grad, z0, z0)
            p -= p.mean(axis=0, keepdims=True)
            gtp = float(np.sum(grad * p))
            if gtp < 0.0:
                accepted, uv_try, f_try, terms_try, alpha, a_flip, used_local = (
                    _armijo_search(p, gtp)
                )

        if not accepted:
            exit_reason = "line_search"
            failed_a_flip = float(a_flip)
            break

        alphas_taken.append(float(alpha))
        if a_flip < 0.1 and alpha >= 0.85 * a_flip:
            flip_capped_iters += 1
        if used_local:
            local_smoothed_iters += 1
        if not used_local and a_flip < 0.06 and alpha >= 0.90 * a_flip:
            cap_streak += 1
        else:
            cap_streak = 0

        _, grad_new, terms_try = fg_fn(uv_try, True)
        s_vec = uv_try - uv
        y_vec = grad_new - grad
        sy = float(np.sum(s_vec * y_vec))
        s_q_s = float(np.sum(s_vec * q_prec.dot(s_vec)))
        if lbfgs_mem > 0 and s_q_s > eps_area and sy > 1e-8 * s_q_s:
            gamma_bb = float(np.clip(s_q_s / sy, 1e-3, 25.0))
            if len(s_list) >= lbfgs_mem:
                s_list.pop(0)
                y_list.pop(0)
                rho_list.pop(0)
            s_list.append(s_vec)
            y_list.append(y_vec)
            rho_list.append(1.0 / sy)
        elif s_q_s > eps_area and sy > 1e-8 * s_q_s:
            gamma_bb = float(np.clip(s_q_s / sy, 1e-3, 25.0))

        rel_f = (f_val - f_try) / max(abs(f_val), area_scale * 1e-12)
        uv = uv_try
        f_val = f_try
        grad = grad_new
        terms = terms_try

        if history is not None:
            grad_rms_new = float(np.sqrt(np.sum(grad * grad) / area_scale))
            history.append(
                {
                    "stage": stage_name,
                    "iter": it + 1,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "energy": float(f_val),
                    "e_ring": float(terms[0]),
                    "e_arap": float(terms[1]),
                    "e_area": float(terms[2]),
                    "e_sd": float(terms[3]),
                    "grad_rms": grad_rms_new,
                    "gtp_norm": float(gtp / area_scale),
                    "rel_dE": float(rel_f),
                    "alpha": float(alpha),
                    "alpha_flip": float(a_flip),
                    "gamma_bb": float(gamma_bb),
                    "reset_used": reset_used,
                    "local_smoothed": bool(used_local),
                    "min_det_j": _min_normalized_det(uv, faces, tri_areas),
                }
            )

        if ftol > 0.0 and alpha >= 0.5 and 0.0 <= rel_f < ftol:
            small_f_streak += 1
        else:
            small_f_streak = 0
        done = small_f_streak >= 2 or it == n_iters - 1

        if cb is not None and (it == 0 or (it + 1) % max(1, snap_stride) == 0 or done):
            now_t = time.perf_counter()
            if (
                snapshot_min_interval_s <= 0.0
                or it == 0
                or done
                or (now_t - last_snap_t) >= snapshot_min_interval_s
            ):
                last_snap_t = now_t
                uv_snap = prolong_fn(uv) if prolong_fn is not None else uv
                snap_kwargs: dict = {
                    "iteration": it + 1,
                    "max_iters": int(n_iters),
                    "energy": float(f_val),
                }
                if prolong_fn is None:
                    snap_kwargs["n_flipped"] = 0
                cb = _emit_snapshot(
                    cb,
                    uv_snap,
                    **snap_kwargs,
                )

        if small_f_streak >= 2:
            converged_tol = True
            exit_reason = "ftol"
            break

    _populate_stats(nonfinite_abort=False)
    return uv, float(f_val)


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


def warmup_riga_numba() -> None:
    """Warm up RIGA's cached Numba kernels on a tiny 4-vertex disk mesh."""
    v3d = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 0.866, 0.0],
            [0.5, 0.289, 0.3],
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    cfg = RigaConfig(
        coarse_target_faces=100,
        coarse_smacof_iters=2,
        stage3_iters=2,
        fine_k_ring=2,
        verbose=False,
    )
    flattener = RigaFlattener(cfg)
    flattener.load_arrays(v3d, faces)
    uv_w = flattener.run()
    # Warm up Stage 3 local-step smoothing kernels on the 4-vertex disk mesh
    step_w = np.ones_like(uv_w) * 0.05
    _ = per_face_flipfree_steps(uv_w, step_w, faces)
    ip_w = np.array([0, 3, 6, 9, 12], dtype=np.int32)
    ix_w = np.array([1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2], dtype=np.int32)
    sparse_local_velocity_smooth(
        uv_w, step_w, faces, np.array([0], dtype=np.int32), ip_w, ix_w
    )


# =============================================================================
# Main Solver Class
# =============================================================================


class RigaFlattener:
    """Multiscale second-order Rapid Injective Geodesic-ARAP surface flattener.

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
        self.history: list[dict] = []
        self.last_kring: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self.last_mean_pct_error: float = 0.0
        self.last_optimal_scale: Optional[float] = None
        self.last_flipped_init: Optional[int] = None
        self.last_flipped_final: Optional[int] = None
        self.used_warm_start: bool = False
        self.last_stage3_stats: dict = {}
        self.last_stage3_stalled: bool = False

    def load_arrays(
        self,
        vertices_fiducial: np.ndarray,
        faces: np.ndarray,
        ref_vertices: Optional[np.ndarray] = None,
        orig_indices: Optional[np.ndarray] = None,
        is_border: Optional[np.ndarray] = None,
        validate: bool = False,
    ) -> None:
        """Load an in-memory disk-topology patch without reading files from disk."""
        v_fid = np.ascontiguousarray(vertices_fiducial, dtype=np.float64)
        f_arr = np.ascontiguousarray(faces, dtype=np.int64)
        v_ref = (
            np.ascontiguousarray(ref_vertices, dtype=np.float64)
            if ref_vertices is not None
            else v_fid
        )
        self.fiducial_vertices = v_fid
        self.vertices = v_ref
        self.faces = f_arr
        self.orig_indices = (
            np.asarray(orig_indices, dtype=np.int64)
            if orig_indices is not None
            else np.arange(len(v_fid), dtype=np.int64)
        )
        self.is_border = (
            np.asarray(is_border, dtype=np.int32)
            if is_border is not None
            else np.zeros(len(v_fid), dtype=np.int32)
        )
        if validate:
            validate_topology(v_ref, f_arr, strict=self.config.strict_topology)
        self._boundary_loop = igl.boundary_loop(f_arr)
        self.orig_area = compute_3d_surface_area_np(v_fid, f_arr)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )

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
                raise TopologyError(msg)
            print(f"WARNING: {msg}")

        if self.config.verbose:
            print(
                f"Euler characteristic: {euler}, "
                f"Boundary vertices: {len(self._boundary_loop)}"
            )

        self.orig_area = compute_3d_surface_area_np(self.fiducial_vertices, self.faces)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )
        if self.config.verbose:
            print(f"Original 3D patch surface area: {self.orig_area:.2f}")

    def run(
        self,
        snapshot_callback: Optional[Callable] = None,
        uv_init: Optional[np.ndarray] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        snapshot_min_interval_s: float = 0.0,
    ) -> np.ndarray:
        """Run the multiscale RIGA flattening optimization."""
        if self.faces is None or (
            self.fiducial_vertices is None and self.vertices is None
        ):
            raise RuntimeError("Must call load_data before run")

        cfg = self.config
        prev_numba_threads = int(numba.get_num_threads())
        threads_overridden = False
        if cfg.n_jobs is not None and cfg.n_jobs > 0:
            cap = int(getattr(numba.config, "NUMBA_NUM_THREADS", prev_numba_threads))
            target_threads = max(1, min(int(cfg.n_jobs), cap))
            if target_threads != prev_numba_threads:
                numba.set_num_threads(target_threads)
                threads_overridden = True

        try:
            return self._run_impl(
                snapshot_callback=snapshot_callback,
                uv_init=uv_init,
                should_cancel=should_cancel,
                snapshot_min_interval_s=snapshot_min_interval_s,
            )
        finally:
            if threads_overridden:
                numba.set_num_threads(prev_numba_threads)

    def _run_impl(
        self,
        snapshot_callback: Optional[Callable] = None,
        uv_init: Optional[np.ndarray] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
        snapshot_min_interval_s: float = 0.0,
    ) -> np.ndarray:
        """Execute RIGA solver stages inside configured threading scope."""
        t_start = time.perf_counter()
        cfg = self.config
        cfg.validate()
        if not hasattr(igl, "min_quad_with_fixed_data"):
            raise RuntimeError(
                "RIGA requires libigl>=2.6.0 (missing igl.min_quad_with_fixed_data)."
            )
        self.history = []
        self.last_kring = None
        self.last_mean_pct_error = 0.0
        self.last_optimal_scale = None
        self.last_flipped_init = None
        self.last_flipped_final = None
        self.used_warm_start = False
        self.last_stage3_stats = {}
        self.last_stage3_stalled = False
        history = self.history if cfg.record_history else None

        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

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
            else compute_3d_surface_area_np(v3d, faces)
        )

        if len(faces) == 1 and n_v == 3:
            uv = _trivial_single_triangle_uv(v3d, faces)
            if cfg.align_orientation:
                uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
            if snapshot_callback is not None:
                cb_init = _wrap_callback(snapshot_callback, "initial")
                _emit_snapshot(cb_init, uv, iteration=0, energy=0.0, n_flipped=0)
            if history is not None:
                history.append(
                    {
                        "stage": "final",
                        "iter": 0,
                        "elapsed_s": time.perf_counter() - t_start,
                        "flips": 0,
                        "mean_pct_error": 0.0,
                    }
                )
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

        n_threads = max(1, min(16, int(numba.get_num_threads())))
        buf_chunks = np.zeros((n_threads, n_v, 2), dtype=np.float64)

        m00, m01, m11, tri_areas = precompute_arap_frames(v3d, faces)
        m_v = np.bincount(
            faces.ravel(), weights=np.repeat(tri_areas / 3.0, 3), minlength=n_v
        )
        rf, cf, vf = build_exact_jacobian_laplacian_coo(faces, m00, m01, m11, tri_areas)
        l_arap_f = sp.csc_matrix((vf, (rf, cf)), shape=(n_v, n_v))
        l_pos_f = _build_positive_cot_laplacian(l_arap_f, n_v, cfg.tutte_min_cot_weight)

        g_csr_f = _build_edge_graph_csr(v3d, faces)
        indptr_f = g_csr_f.indptr.astype(np.int32)
        indices_f = g_csr_f.indices.astype(np.int32)

        if cfg.verbose:
            print(
                f"RIGA init: {n_v:,} verts, {len(faces):,} faces, "
                f"threads={n_threads} ({time.perf_counter() - t_start:.2f}s)"
            )

        # Optional flip-free warm-start: bypass Tutte + global SMACOF when a valid
        # initial UV is provided and locally untangles cleanly.
        eu_f = ev_f = ed_f = None
        n_flipped_init = 0
        uv: Optional[np.ndarray] = None

        if uv_init is not None:
            cand = np.asarray(uv_init, dtype=np.float64)
            if cand.shape == (n_v, 2) and np.all(np.isfinite(cand)):
                cand = cand.copy()
                # Ensure positive CCW orientation before barrier check
                v0_w, v1_w, v2_w = (
                    cand[faces[:, 0]],
                    cand[faces[:, 1]],
                    cand[faces[:, 2]],
                )
                signed_w = 0.5 * (
                    (v1_w[:, 0] - v0_w[:, 0]) * (v2_w[:, 1] - v0_w[:, 1])
                    - (v2_w[:, 0] - v0_w[:, 0]) * (v1_w[:, 1] - v0_w[:, 1])
                )
                if float(np.sum(signed_w)) < 0.0:
                    cand[:, 0] = -cand[:, 0]
                if _min_normalized_det(cand, faces, tri_areas) <= 1e-12:
                    cand_unt = untangle_garanzha_all(
                        cand,
                        faces,
                        m00,
                        m01,
                        m11,
                        tri_areas,
                        max_passes=3,
                        local_only=True,
                    )
                    disp_rms = float(
                        np.sqrt(np.mean(np.sum((cand_unt - cand) ** 2, axis=1)))
                    )
                    if _min_normalized_det(
                        cand_unt, faces, tri_areas
                    ) > 1e-12 and disp_rms < 0.08 * np.sqrt(max(orig_area, 1e-300)):
                        cand = cand_unt
                if _min_normalized_det(cand, faces, tri_areas) > 1e-12:
                    uv = cand
                    n_flipped_init = count_flipped_triangles_np(cand, faces)
                    self.used_warm_start = True
                    if snapshot_callback is not None:
                        cb_init = _wrap_callback(snapshot_callback, "warm_start")
                        _emit_snapshot(
                            cb_init, uv, iteration=0, energy=0.0, n_flipped=0
                        )

        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        if uv is None:
            # Check multiscale coarse-to-fine eligibility and topological disk validity.
            coarse_data = None
            if len(faces) > int(cfg.coarse_target_faces * 1.5):
                coarse_data = self._decimate_coarse_disk(v3d, faces, cfg)

            if should_cancel is not None and should_cancel():
                raise RigaCancelledError()

            if coarse_data is not None:
                u_c, g_c, idx_i = coarse_data
                mq_p = igl.min_quad_with_fixed_data()
                try:
                    ok_p = igl.min_quad_with_fixed_precompute(
                        l_pos_f,
                        idx_i.astype(np.int64),
                        sp.csc_matrix((0, n_v)),
                        True,
                        mq_p,
                    )
                except RuntimeError:
                    ok_p = False
                if ok_p is False:
                    coarse_data = None

            if coarse_data is not None:
                u_c, g_c, idx_i = coarse_data
                z0_p = np.zeros((0, 2), dtype=np.float64)
                z_rhs_p = np.zeros((n_v, 2), dtype=np.float64)

                def _prolong(uv_coarse: np.ndarray) -> np.ndarray:
                    return igl.min_quad_with_fixed_solve(
                        mq_p,
                        z_rhs_p,
                        np.ascontiguousarray(uv_coarse, dtype=np.float64),
                        z0_p,
                    )

                uv_c, _, _, _, _ = self._run_coarse_stages(
                    u_c,
                    g_c,
                    idx_i,
                    ref_verts,
                    indptr_f,
                    indices_f,
                    g_csr_f.data,
                    orig_area,
                    n_threads,
                    cfg,
                    snapshot_callback=snapshot_callback,
                    prolong_fn=_prolong if snapshot_callback is not None else None,
                    fine_faces=faces,
                    snapshot_min_interval_s=snapshot_min_interval_s,
                    should_cancel=should_cancel,
                    history=history,
                    t0_wall=t_start,
                )

                if should_cancel is not None and should_cancel():
                    raise RigaCancelledError()

                # Stage 2: Harmonic positive-cotangent prolongation + soft ARAP + untangle
                uv = _prolong(uv_c)
                flips_prolong = count_flipped_triangles_np(uv, faces)
                if snapshot_callback is not None:
                    cb_pro = _wrap_callback(snapshot_callback, "stage2_prolong")
                    _emit_snapshot(
                        cb_pro, uv, iteration=0, energy=0.0, n_flipped=flips_prolong
                    )

                uv = self._run_stage2_relax(
                    uv,
                    faces,
                    l_arap_f,
                    m00,
                    m01,
                    m11,
                    tri_areas,
                    m_v,
                    orig_area,
                    buf_chunks,
                    cfg,
                    _wrap_callback(snapshot_callback, "stage2_local"),
                    should_cancel=should_cancel,
                    history=history,
                    t0_wall=t_start,
                )
                if should_cancel is not None and should_cancel():
                    raise RigaCancelledError()
                flips_pre_untangle = count_flipped_triangles_np(uv, faces)
                uv = untangle_garanzha_all(
                    uv,
                    faces,
                    m00,
                    m01,
                    m11,
                    tri_areas,
                    max_passes=cfg.untangle_max_passes,
                    min_det_margin=float(cfg.untangle_min_det_margin),
                )
                if _min_normalized_det(uv, faces, tri_areas) <= 1e-12:
                    msg = (
                        "RIGA Stage 2 untangling could not eliminate all degeneracies; "
                        "falling back to positive-cotangent Tutte initialization."
                    )
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
                    if cfg.verbose:
                        print(f"  WARNING: {msg}")
                    uv = _tutte_init_positive_cot(
                        v3d,
                        faces,
                        bnd,
                        l_pos_f,
                        orig_area,
                        ref_verts=ref_verts if cfg.align_orientation else None,
                    )
                    if _min_normalized_det(uv, faces, tri_areas) <= 1e-9:
                        uv = untangle_garanzha_all(
                            uv,
                            faces,
                            m00,
                            m01,
                            m11,
                            tri_areas,
                            max_passes=3,
                            local_only=True,
                            min_det_margin=0.0,
                        )
                flips_post_untangle = count_flipped_triangles_np(uv, faces)
                if history is not None:
                    history.append(
                        {
                            "stage": "stage2_untangle",
                            "iter": 0,
                            "elapsed_s": time.perf_counter() - t_start,
                            "flips_prolong": int(flips_prolong),
                            "flips_pre_untangle": int(flips_pre_untangle),
                            "flips_post_untangle": int(flips_post_untangle),
                            "min_det_j": _min_normalized_det(uv, faces, tri_areas),
                        }
                    )
                if snapshot_callback is not None:
                    cb_unt = _wrap_callback(snapshot_callback, "untangle")
                    _emit_snapshot(
                        cb_unt, uv, iteration=0, n_flipped=int(flips_post_untangle)
                    )
            else:
                # Direct-mesh path for small synthetic meshes or non-disk coarse fallback
                uv = _tutte_init_positive_cot(
                    v3d,
                    faces,
                    bnd,
                    l_pos_f,
                    orig_area,
                    ref_verts=ref_verts if cfg.align_orientation else None,
                )
                uv_tutte = uv.copy()
                n_flipped_init = count_flipped_triangles_np(uv, faces)
                if snapshot_callback is not None:
                    cb_init = _wrap_callback(snapshot_callback, "initial")
                    _emit_snapshot(cb_init, uv, iteration=0, n_flipped=n_flipped_init)

                eu_f, ev_f, ed_f = build_kring_fast(
                    indptr_f,
                    indices_f,
                    g_csr_f.data,
                    int(cfg.fine_k_ring),
                    float(cfg.graph_distance_correction),
                    n_threads,
                )
                ew_base = _degree_balanced_weights(
                    eu_f, ev_f, ed_f, n_v, orig_area, 1.0
                )
                uv, e_s1 = _run_smacof_loop(
                    uv,
                    eu_f,
                    ev_f,
                    ed_f,
                    ew_base,
                    faces,
                    m00,
                    m01,
                    m11,
                    tri_areas,
                    l_arap_f,
                    float(cfg.coarse_arap_weight),
                    min(int(cfg.coarse_smacof_iters), 80),
                    cfg.anderson_memory,
                    orig_area=orig_area,
                    tol=float(cfg.smacof_tol),
                    cb=_wrap_callback(snapshot_callback, "stage1_global"),
                    snapshot_min_interval_s=snapshot_min_interval_s,
                    should_cancel=should_cancel,
                    history=history,
                    stage_name="stage1_global",
                    t0_wall=t_start,
                )
                if cfg.verbose:
                    print(f"  Stage 1 (Direct k-ring SMACOF): E={e_s1:.4f}")

                if should_cancel is not None and should_cancel():
                    raise RigaCancelledError()
                uv = untangle_garanzha_all(
                    uv,
                    faces,
                    m00,
                    m01,
                    m11,
                    tri_areas,
                    max_passes=cfg.untangle_max_passes,
                    uv_fallback=uv_tutte,
                    min_det_margin=float(cfg.untangle_min_det_margin),
                )
                if _min_normalized_det(uv, faces, tri_areas) <= 1e-12:
                    msg = (
                        "RIGA direct-path untangling could not eliminate all degeneracies; "
                        "falling back to positive-cotangent Tutte initialization."
                    )
                    warnings.warn(msg, RuntimeWarning, stacklevel=2)
                    if cfg.verbose:
                        print(f"  WARNING: {msg}")
                    uv = uv_tutte.copy()
                    if _min_normalized_det(uv, faces, tri_areas) <= 1e-9:
                        uv = untangle_garanzha_all(
                            uv,
                            faces,
                            m00,
                            m01,
                            m11,
                            tri_areas,
                            max_passes=3,
                            local_only=True,
                            min_det_margin=0.0,
                        )
                flips_post_untangle = count_flipped_triangles_np(uv, faces)
                if snapshot_callback is not None:
                    cb_unt = _wrap_callback(snapshot_callback, "untangle")
                    _emit_snapshot(
                        cb_unt, uv, iteration=0, n_flipped=int(flips_post_untangle)
                    )

        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        # Stage 3: Untethered fine k-ring geodesic + equiareal flip-free Sobolev L-BFGS
        if eu_f is None or ev_f is None or ed_f is None:
            eu_f, ev_f, ed_f = build_kring_fast(
                indptr_f,
                indices_f,
                g_csr_f.data,
                int(cfg.fine_k_ring),
                float(cfg.graph_distance_correction),
                n_threads,
            )
        self.last_kring = (eu_f, ev_f, ed_f)
        ew_f = _degree_balanced_weights(
            eu_f, ev_f, ed_f, n_v, orig_area, float(cfg.stage3_ring_weight)
        )
        q_prec = (
            l_pos_f + sp.diags((0.4 / max(orig_area, 1e-300)) * m_v, format="csc")
        ).tocsc()
        mq_s = igl.min_quad_with_fixed_data()
        ok_s = igl.min_quad_with_fixed_precompute(
            q_prec, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq_s
        )
        if ok_s is False:
            raise RuntimeError("Stage 3 Sobolev preconditioner factorization failed.")
        s3_stats: dict = {}
        uv, e_s3 = _run_sobolev_lbfgs(
            uv,
            mq_s,
            q_prec,
            lambda u_in, wg: fine_coupled_fg(
                u_in,
                eu_f,
                ev_f,
                ed_f,
                ew_f,
                float(cfg.stage3_stiff_beta),
                faces,
                m00,
                m01,
                m11,
                tri_areas,
                float(cfg.stage3_arap_weight),
                float(cfg.stage3_area_weight),
                float(cfg.stage3_symdir_weight),
                buf_chunks,
                wg,
            ),
            faces,
            tri_areas,
            orig_area,
            int(cfg.stage3_iters),
            int(cfg.lbfgs_memory),
            gtol=float(cfg.lbfgs_gtol),
            ftol=float(cfg.lbfgs_ftol),
            cb=_wrap_callback(snapshot_callback, "stage3_polish"),
            snap_stride=1,
            snapshot_min_interval_s=snapshot_min_interval_s,
            should_cancel=should_cancel,
            history=history,
            stage_name="stage3",
            t0_wall=t_start,
            enable_local_step_smoothing=bool(cfg.stage3_local_step_smoothing),
            stats_out=s3_stats,
        )
        self.last_stage3_stats = s3_stats
        self.last_stage3_stalled = bool(s3_stats.get("stalled", False))
        if self.last_stage3_stalled:
            warn_msg = (
                "RIGA Stage 3 optimization stalled/skipped "
                f"(nonfinite_abort={s3_stats.get('nonfinite_abort', False)}, "
                f"step_sum={s3_stats.get('step_sum', 0.0):.3e}, "
                f"median_step={s3_stats.get('median_step', 0.0):.3e}, "
                f"flip_capped_iters={s3_stats.get('flip_capped_iters', 0)}/"
                f"{s3_stats.get('iters_run', 0)})."
            )
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
            if cfg.verbose:
                print(f"  WARNING: {warn_msg}")
        if cfg.verbose:
            print(f"  Stage 3 (Untethered Sobolev Equiareal L-BFGS): E={e_s3:.4f}")

        n_flipped_final = count_flipped_triangles_np(uv, faces)
        self.last_flipped_init = int(n_flipped_init)
        self.last_flipped_final = int(n_flipped_final)

        # Proper SO(2) alignment + fine k-ring geodesic optimal scale
        if cfg.align_orientation:
            uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
            if cfg.verbose:
                print("Aligned output to FreeSurfer-projection orientation (CCW)")

        d2_k = np.hypot(uv[eu_f, 0] - uv[ev_f, 0], uv[eu_f, 1] - uv[ev_f, 1])
        pos_e = ed_f > 1e-12
        s_opt = 1.0
        if cfg.distance_optimal_scale and np.any(pos_e):
            s_opt = _optimal_scale_grid(d2_k[pos_e], ed_f[pos_e])
            if np.isfinite(s_opt) and s_opt > 0.0 and s_opt != 1.0:
                centroid = uv.mean(axis=0, keepdims=True)
                uv = (uv - centroid) * s_opt + centroid
                d2_k = d2_k * s_opt
            self.last_optimal_scale = float(s_opt)
            if cfg.verbose:
                print(f"Distance-optimal output scale: x{s_opt:.4f}")

        total_d3 = float(np.sum(ed_f[pos_e])) if np.any(pos_e) else 0.0
        mean_pct_error = (
            100.0 * float(np.sum(np.abs(d2_k[pos_e] - ed_f[pos_e]))) / total_d3
            if total_d3 > 0.0
            else 0.0
        )
        self.last_mean_pct_error = float(mean_pct_error)

        if snapshot_callback is not None:
            cb_final = _wrap_callback(snapshot_callback, "final")
            _emit_snapshot(
                cb_final,
                uv,
                iteration=0,
                energy=float(e_s3),
                n_flipped=int(n_flipped_final),
            )

        if history is not None:
            history.append(
                {
                    "stage": "final",
                    "iter": 0,
                    "elapsed_s": time.perf_counter() - t_start,
                    "flips": int(n_flipped_final),
                    "s_opt": float(s_opt),
                    "mean_pct_error": float(mean_pct_error),
                    "min_det_j": _min_normalized_det(uv, faces, tri_areas),
                }
            )

        if cfg.verbose:
            self._print_final_summary(
                n_flipped_init,
                n_flipped_final,
                mean_pct_error,
                time.perf_counter() - t_start,
            )

        return uv

    @staticmethod
    def _decimate_coarse_disk(
        v3d: np.ndarray, faces: np.ndarray, cfg: RigaConfig
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decimate patch and verify disk topology for coarse multiscale stage."""
        try:
            u_c, g_c, _, idx_i = igl.decimate(
                np.asfortranarray(v3d),
                np.asfortranarray(faces.astype(np.int32)),
                int(cfg.coarse_target_faces),
            )
            u_c, g_c, c2 = remove_isolated_vertices(u_c, g_c)
            idx_i = idx_i[c2]
            g_c = np.ascontiguousarray(g_c, dtype=np.int64)

            if len(g_c) < 4 or len(u_c) < 4:
                return None

            adj_c = _build_edge_graph_csr(u_c, g_c)
            n_comp, _ = csgraph.connected_components(adj_c, directed=False)
            if n_comp != 1:
                if cfg.verbose:
                    print(
                        f"Coarse decimation produced {n_comp} components; "
                        "falling back to direct fine-mesh path."
                    )
                return None

            n_loops, _ = count_boundary_loops(g_c)
            if n_loops != 1:
                return None
            bnd_c = igl.boundary_loop(g_c)
            if bnd_c is None or len(bnd_c) < 3 or len(bnd_c) >= len(u_c):
                return None
            euler = len(u_c) - len(igl.edges(g_c)) + len(g_c)
            if euler != 1:
                return None
            return u_c, g_c, idx_i
        except Exception as exc:
            if cfg.verbose:
                print(
                    f"Coarse decimation failed ({exc}); "
                    "falling back to direct fine-mesh path."
                )
            return None

    def _run_coarse_stages(
        self,
        u_c: np.ndarray,
        g_c: np.ndarray,
        idx_i: np.ndarray,
        ref_verts: np.ndarray,
        indptr_f: np.ndarray,
        indices_f: np.ndarray,
        elen_f_data: np.ndarray,
        orig_area: float,
        n_threads: int,
        cfg: RigaConfig,
        snapshot_callback: Optional[Callable] = None,
        prolong_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        fine_faces: Optional[np.ndarray] = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Optional[Callable[[], bool]] = None,
        history: Optional[list[dict]] = None,
        t0_wall: Optional[float] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run Stage 1a (Coarse SMACOF) and Stage 1b (Guarded Coarse L-BFGS)."""
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()
        n_vc = len(u_c)
        m00_c, m01_c, m11_c, areas_c = precompute_arap_frames(u_c, g_c)
        rc, cc, vc = build_exact_jacobian_laplacian_coo(
            g_c, m00_c, m01_c, m11_c, areas_c
        )
        l_arap_c0 = sp.csc_matrix((vc, (rc, cc)), shape=(n_vc, n_vc))
        l_pos_c = _build_positive_cot_laplacian(
            l_arap_c0, n_vc, cfg.tutte_min_cot_weight
        )
        bnd_c = igl.boundary_loop(g_c)
        uv_c = _tutte_init_positive_cot(
            u_c,
            g_c,
            bnd_c,
            l_pos_c,
            orig_area,
            ref_verts=ref_verts[idx_i] if cfg.align_orientation else None,
        )
        if snapshot_callback is not None and prolong_fn is not None:
            uv_init_p = prolong_fn(uv_c)
            n_fl_init = (
                count_flipped_triangles_np(uv_init_p, fine_faces)
                if fine_faces is not None
                else 0
            )
            cb_init = _wrap_callback(snapshot_callback, "initial")
            _emit_snapshot(
                cb_init, uv_init_p, iteration=0, energy=0.0, n_flipped=n_fl_init
            )
        elif snapshot_callback is not None:
            n_fl_c = count_flipped_triangles_np(uv_c, g_c)
            cb_init = _wrap_callback(snapshot_callback, "initial")
            _emit_snapshot(cb_init, uv_c, iteration=0, energy=0.0, n_flipped=n_fl_c)

        g_csr_c = _build_edge_graph_csr(u_c, g_c)
        eu_c0, ev_c0, ed_c_approx = build_kring_fast(
            g_csr_c.indptr.astype(np.int32),
            g_csr_c.indices.astype(np.int32),
            g_csr_c.data,
            int(cfg.coarse_k_ring),
            float(cfg.coarse_graph_distance_correction),
            n_threads,
        )
        c_csr = sp.csr_matrix(
            (np.arange(len(eu_c0), dtype=np.int32), (eu_c0, ev_c0)),
            shape=(n_vc, n_vc),
        )
        max_d = (
            float(np.max(ed_c_approx)) * 6.0 * float(cfg.graph_distance_correction)
            if len(ed_c_approx) > 0
            else 0.0
        )
        ed_exact = exact_fine_dijkstra_for_coarse_pairs(
            indptr_f,
            indices_f,
            elen_f_data,
            idx_i.astype(np.int32),
            c_csr.indptr.astype(np.int32),
            c_csr.indices.astype(np.int32),
            max_d,
            float(cfg.graph_distance_correction),
            n_threads,
        )
        eu_c = np.repeat(np.arange(n_vc, dtype=np.int32), np.diff(c_csr.indptr))
        ev_c = c_csr.indices.astype(np.int32)
        asc = np.sqrt(orig_area / max(float(np.sum(areas_c)), 1e-300))
        ed_c = np.where(
            ed_exact > 0.0,
            ed_exact,
            np.maximum(
                ed_c_approx[c_csr.data] * asc,
                max_d / max(float(cfg.graph_distance_correction), 1e-12),
            ),
        )

        ew_c = _degree_balanced_weights(eu_c, ev_c, ed_c, n_vc, orig_area, 1.0)
        m00_cs = m00_c / asc
        m01_cs = m01_c / asc
        m11_cs = m11_c / asc
        areas_cs = areas_c * (asc * asc)
        rcs, ccs, vcs = build_exact_jacobian_laplacian_coo(
            g_c, m00_cs, m01_cs, m11_cs, areas_cs
        )
        l_arap_cs = sp.csc_matrix((vcs, (rcs, ccs)), shape=(n_vc, n_vc))

        uv_c, e_s1a = _run_smacof_loop(
            uv_c,
            eu_c,
            ev_c,
            ed_c,
            ew_c,
            g_c,
            m00_cs,
            m01_cs,
            m11_cs,
            areas_cs,
            l_arap_cs,
            float(cfg.coarse_arap_weight),
            int(cfg.coarse_smacof_iters),
            int(cfg.anderson_memory),
            orig_area=orig_area,
            tol=float(cfg.smacof_tol),
            cb=_wrap_callback(snapshot_callback, "stage1a_coarse"),
            prolong_fn=prolong_fn,
            snap_stride=1 if cfg.smacof_tol > 0.0 else 4,
            snapshot_min_interval_s=snapshot_min_interval_s,
            should_cancel=should_cancel,
            history=history,
            stage_name="stage1a",
            t0_wall=t0_wall,
        )
        if cfg.verbose:
            print(
                f"  Stage 1a (Coarse Exact-Geodesic SMACOF, {n_vc:,}v): E={e_s1a:.4f}"
            )

        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        # Stage 1b: Guarded Coarse Equiareal Sobolev L-BFGS (local-only untangle)
        flips_c_pre = count_flipped_triangles_np(uv_c, g_c)
        uv_c_unt = untangle_garanzha_all(
            uv_c,
            g_c,
            m00_cs,
            m01_cs,
            m11_cs,
            areas_cs,
            max_passes=3,
            local_only=True,
        )
        disp_rms = float(np.sqrt(np.mean(np.sum((uv_c_unt - uv_c) ** 2, axis=1))))
        min_det_c = _min_normalized_det(uv_c_unt, g_c, areas_cs)
        guard_ok = min_det_c > 1e-12 and disp_rms < 0.04 * np.sqrt(orig_area)
        if history is not None:
            history.append(
                {
                    "stage": "stage1b_guard",
                    "iter": 0,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "flips_pre": int(flips_c_pre),
                    "flips_post": count_flipped_triangles_np(uv_c_unt, g_c),
                    "min_det_j": float(min_det_c),
                    "disp_rms_rel": float(disp_rms / np.sqrt(max(orig_area, 1e-300))),
                    "accepted": bool(guard_ok),
                }
            )
        if guard_ok:
            uv_c = uv_c_unt
            l_pos_cs = _build_positive_cot_laplacian(
                l_arap_cs, n_vc, cfg.tutte_min_cot_weight
            )
            mc_v = np.bincount(
                g_c.ravel(), weights=np.repeat(areas_cs / 3.0, 3), minlength=n_vc
            )
            qc_prec = (
                l_pos_cs
                + sp.diags((0.25 / max(orig_area, 1e-300)) * mc_v, format="csc")
            ).tocsc()
            mq_cs = igl.min_quad_with_fixed_data()
            ok_cs = igl.min_quad_with_fixed_precompute(
                qc_prec,
                np.array([], dtype=np.int64),
                sp.csc_matrix((0, n_vc)),
                True,
                mq_cs,
            )
            if ok_cs is not False:
                nt_c = max(1, min(4, n_threads))
                buf_cc = np.zeros((nt_c, n_vc, 2), dtype=np.float64)
                ew_c_s1b = float(cfg.coarse_polish_ring_weight) * ew_c
                uv_c, e_s1b = _run_sobolev_lbfgs(
                    uv_c,
                    mq_cs,
                    qc_prec,
                    lambda u_in, wg: fine_coupled_fg(
                        u_in,
                        eu_c,
                        ev_c,
                        ed_c,
                        ew_c_s1b,
                        float(cfg.coarse_polish_stiff_beta),
                        g_c,
                        m00_cs,
                        m01_cs,
                        m11_cs,
                        areas_cs,
                        float(cfg.coarse_polish_arap_weight),
                        float(cfg.coarse_polish_area_weight),
                        float(cfg.coarse_polish_symdir_weight),
                        buf_cc,
                        wg,
                    ),
                    g_c,
                    areas_cs,
                    orig_area,
                    int(cfg.coarse_polish_iters),
                    max(int(cfg.lbfgs_memory), 10),
                    gtol=float(cfg.lbfgs_gtol),
                    ftol=float(cfg.lbfgs_ftol),
                    cb=_wrap_callback(snapshot_callback, "stage1b_coarse"),
                    prolong_fn=prolong_fn,
                    snap_stride=2,
                    snapshot_min_interval_s=snapshot_min_interval_s,
                    should_cancel=should_cancel,
                    history=history,
                    stage_name="stage1b",
                    t0_wall=t0_wall,
                )
                if cfg.verbose:
                    print(
                        f"  Stage 1b (Coarse Equiareal Sobolev L-BFGS): E={e_s1b:.4f}"
                    )

        return uv_c, m00_cs, m01_cs, m11_cs, areas_cs

    def _run_stage2_relax(
        self,
        uv: np.ndarray,
        faces: np.ndarray,
        l_arap_f: sp.csc_matrix,
        m00: np.ndarray,
        m01: np.ndarray,
        m11: np.ndarray,
        tri_areas: np.ndarray,
        m_v: np.ndarray,
        orig_area: float,
        buf_chunks: np.ndarray,
        cfg: RigaConfig,
        cb: Optional[Callable],
        should_cancel: Optional[Callable[[], bool]] = None,
        history: Optional[list[dict]] = None,
        t0_wall: Optional[float] = None,
    ) -> np.ndarray:
        """Relax prolonged pin tent-poles with lightly tethered local ARAP solves."""
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()
        n_v = len(uv)
        mu_soft = (float(cfg.prolong_tether_weight) / max(orig_area, 1e-300)) * m_v
        q_s2 = (l_arap_f + sp.diags(mu_soft, format="csc")).tocsc()
        mq_s2 = igl.min_quad_with_fixed_data()
        ok_s2 = igl.min_quad_with_fixed_precompute(
            q_s2, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq_s2
        )
        if ok_s2 is False:
            raise RuntimeError("Stage 2 ARAP Cholesky factorization failed.")
        z0 = np.zeros((0, 2), dtype=np.float64)
        uv_anchor = uv.copy()
        e_curr, r2 = compute_arap_rhs_parallel(
            uv, faces, m00, m01, m11, tri_areas, mu_soft, uv_anchor, buf_chunks
        )
        if history is not None:
            history.append(
                {
                    "stage": "stage2_local",
                    "iter": 0,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "energy": float(e_curr),
                    "flips": count_flipped_triangles_np(uv, faces),
                }
            )
        for it in range(int(cfg.prolong_arap_iters)):
            if should_cancel is not None and should_cancel():
                raise RigaCancelledError()
            uv = igl.min_quad_with_fixed_solve(mq_s2, -r2, z0, z0)
            e_curr, r2 = compute_arap_rhs_parallel(
                uv, faces, m00, m01, m11, tri_areas, mu_soft, uv_anchor, buf_chunks
            )
            n_fl = count_flipped_triangles_np(uv, faces)
            if history is not None:
                history.append(
                    {
                        "stage": "stage2_local",
                        "iter": it + 1,
                        "elapsed_s": (time.perf_counter() - t0_wall)
                        if t0_wall
                        else 0.0,
                        "energy": float(e_curr),
                        "flips": int(n_fl),
                    }
                )
            cb = _emit_snapshot(
                cb, uv, iteration=it + 1, energy=float(e_curr), n_flipped=int(n_fl)
            )

        if cfg.verbose:
            n_flips_pre = count_flipped_triangles_np(uv, faces)
            print(
                f"  Stage 2 (Prolong + Soft ARAP): E={e_curr:.4f}, "
                f"flips_before_untangle={n_flips_pre}"
            )
        return uv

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
