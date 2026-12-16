"""Flip-free (Tutte / LSCM) initial 2D projections for PyFlatten."""

from __future__ import annotations

import numpy as np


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
        bc = igl.map_vertices_to_circle(v, bnd.astype(np.int32))
        uv = igl.harmonic(v, f, bnd.astype(np.int64), np.ascontiguousarray(bc), 1)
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
