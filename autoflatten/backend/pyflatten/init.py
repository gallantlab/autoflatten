"""Flip-free (Tutte / LSCM) initial 2D projections for PyFlatten."""

from __future__ import annotations

import numpy as np

from ...mesh import count_flipped_triangles_np


def _solve_positive_tutte(
    v: np.ndarray,
    f: np.ndarray,
    bnd: np.ndarray,
    bc: np.ndarray,
    *,
    uniform: bool = False,
    min_weight: float = 1e-6,
) -> np.ndarray:
    """Solve Dirichlet harmonic map on interior vertices with strictly positive weights."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    n_v = len(v)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    if uniform:
        w01 = w12 = w20 = np.ones(len(f), dtype=np.float64)
    else:
        e0 = v[i2] - v[i1]
        e1 = v[i0] - v[i2]
        e2 = v[i1] - v[i0]
        # Cotangent at vertex opposite each edge:
        c0 = np.sum((-e1) * e2, axis=1) / np.maximum(
            np.linalg.norm(np.cross(-e1, e2), axis=1), 1e-12
        )
        c1 = np.sum((-e2) * e0, axis=1) / np.maximum(
            np.linalg.norm(np.cross(-e2, e0), axis=1), 1e-12
        )
        c2 = np.sum((-e0) * e1, axis=1) / np.maximum(
            np.linalg.norm(np.cross(-e0, e1), axis=1), 1e-12
        )
        w01 = np.maximum(0.5 * c2, min_weight)
        w12 = np.maximum(0.5 * c0, min_weight)
        w20 = np.maximum(0.5 * c1, min_weight)

    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    vals = np.concatenate([w01, w01, w12, w12, w20, w20])
    w_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_v, n_v))
    deg = np.asarray(w_mat.sum(axis=1)).ravel()
    lap = (sp.diags(deg, format="csr") - w_mat).tocsc()

    bnd_i = np.asarray(bnd, dtype=np.int64)
    is_bnd = np.zeros(n_v, dtype=bool)
    is_bnd[bnd_i] = True
    int_idx = np.flatnonzero(~is_bnd)
    uv = np.zeros((n_v, 2), dtype=np.float64)
    uv[bnd_i] = bc
    if len(int_idx) > 0:
        rhs = -lap[int_idx][:, bnd_i].dot(bc)
        uv[int_idx] = spla.spsolve(lap[int_idx][:, int_idx], rhs)
    return ensure_positive_ccw(uv, f)


def flipfree_init(
    vertices: np.ndarray,
    faces: np.ndarray,
    method: str = "tutte",
    boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a flip-free 2D embedding of a disk-topology patch."""
    import igl

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    bnd = igl.boundary_loop(f) if boundary is None else np.asarray(boundary)
    if bnd is None or len(bnd) == 0:
        raise ValueError("No boundary loop found; patch is not a disk.")

    if method == "tutte":
        bc = np.ascontiguousarray(
            igl.map_vertices_to_circle(v, bnd.astype(np.int32)), dtype=np.float64
        )
        uv = ensure_positive_ccw(
            np.asarray(
                igl.harmonic(v, f, bnd.astype(np.int64), bc, 1), dtype=np.float64
            ),
            f,
        )
        # Cotangent harmonic weights can become negative on obtuse triangles,
        # breaking Tutte's flip-free guarantee; fall back to strictly positive weights.
        if count_flipped_triangles_np(uv, f) > 0:
            uv_pos = _solve_positive_tutte(v, f, bnd, bc, uniform=False)
            if count_flipped_triangles_np(uv_pos, f) == 0:
                return uv_pos
            return _solve_positive_tutte(v, f, bnd, bc, uniform=True)
    elif method == "lscm":
        b = np.array([bnd[0], bnd[len(bnd) // 2]], dtype=np.int64)
        bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        uv, _ = igl.lscm(v, f, b, bc)
    else:
        raise ValueError(f"Unknown init method: {method!r}")
    return np.asarray(uv, dtype=np.float64)


def ensure_positive_ccw(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip X if the median signed triangle area is negative."""
    if len(faces) == 0:
        return uv
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]
    signed = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    if len(signed) > 0:
        med = float(np.median(signed))
        if med < 0.0 or (med == 0.0 and float(np.sum(signed)) < 0.0):
            uv = uv.copy()
            uv[:, 0] = -uv[:, 0]
    return uv
