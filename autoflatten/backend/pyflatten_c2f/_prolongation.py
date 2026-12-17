"""Intrinsic graph-Voronoi and Jacobi harmonic prolongation helpers.

Provides strictly JAX-free mesh prolongation utilities used by the
``pyflatten_c2f`` coarse-to-fine solver to lift solved coarse anchor UV
coordinates onto the fine mesh without relying on 3D Euclidean nearest-neighbor
projection:

1. **Multi-source BFS graph-Voronoi initialization**: seeds all valid coarse
   anchors on the fine-mesh CSR graph and propagates each anchor's UV
   coordinates outward by hop distance, assigning any unvisited disconnected
   vertices to the coarse anchor centroid.
2. **Jacobi harmonic smoothing**: refines interior vertices toward the uniform
   graph Laplacian average while pinning anchors, then relaxes anchors slightly
   during the tail iterations to smooth local cusps.
3. **Component coverage check**: verifies that every connected component of the
   fine mesh contains at least one coarse anchor before prolongation.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_DEFAULT_JACOBI_ITERS = 30
_ANCHOR_RELAX_TAIL_ITERS = 4
_ANCHOR_RELAX_WEIGHT = 0.5

__all__ = [
    "prolongate_intrinsic_numba",
    "verify_coarse_anchors_cover_components",
]


@njit(cache=True)
def prolongate_intrinsic_numba(
    adj_flat: np.ndarray,
    adj_offsets: np.ndarray,
    anchor_fine_idx: np.ndarray,
    anchor_uv: np.ndarray,
    n_fine: int,
    n_jacobi: int = _DEFAULT_JACOBI_ITERS,
) -> np.ndarray:
    """Prolongate coarse anchor UV coordinates onto the fine mesh intrinsically.

    Executes a two-stage graph-based lifting algorithm on the fine mesh CSR
    adjacency structure:

    1. Multi-source BFS graph-Voronoi initialization assigns each reachable
       fine vertex the UV coordinates of its topologically closest coarse
       anchor; unvisited vertices (isolated or in anchor-free components)
       fall back to the arithmetic mean of the valid coarse anchor UVs.
    2. Jacobi harmonic smoothing applies ``n_jacobi`` uniform graph-Laplacian
       averaging sweeps on interior vertices while keeping anchors fixed. When
       ``n_jacobi > 4``, the final 4 iterations also blend each positive-degree
       anchor evenly with its neighbor average (weight ``0.5``) to reduce local
       distortion around decimated anchor vertices.

    Parameters
    ----------
    adj_flat : ndarray of shape (2 * E,)
        Flattened CSR adjacency target vertex indices for the fine mesh.
    adj_offsets : ndarray of shape (n_fine + 1,)
        CSR row pointer offsets into ``adj_flat`` such that the neighbors of
        vertex ``v`` are stored in ``adj_flat[adj_offsets[v]:adj_offsets[v + 1]]``.
    anchor_fine_idx : ndarray of shape (n_anchors,)
        Fine-mesh vertex indices corresponding to the coarse anchors.
        Out-of-range indices (``< 0`` or ``>= n_fine``) are ignored, and
        duplicate valid indices keep the UV coordinates of their first
        occurrence for BFS seeding.
    anchor_uv : ndarray of shape (n_anchors, 2)
        2D UV coordinates solved at the coarse anchor vertices.
    n_fine : int
        Total number of vertices in the fine mesh. When ``n_fine <= 0``, an
        empty ``(0, 2)`` ``float64`` array is returned immediately.
    n_jacobi : int, default=30
        Number of Jacobi harmonic smoothing iterations after BFS
        initialization. When ``n_jacobi <= 0``, the piecewise-constant
        graph-Voronoi partition is returned directly.

    Returns
    -------
    uv : ndarray of shape (n_fine, 2) of float64
        Prolongated 2D UV coordinates for every vertex in the fine mesh.

    Raises
    ------
    ValueError
        If ``anchor_fine_idx`` contains no valid indices in ``[0, n_fine)``.

    Notes
    -----
    Decorated with ``@numba.njit(cache=True)`` using NumPy-only operations so
    that this module stays strictly JAX-free.

    When ``n_jacobi > _ANCHOR_RELAX_TAIL_ITERS`` (4), the final 4 iterations
    update each positive-degree anchor via
    ``0.5 * uv[v] + 0.5 * mean(uv[neighbors(v)])``, whereas degree-0 vertices
    always preserve their coordinates.
    """
    if n_fine <= 0:
        return np.zeros((0, 2), dtype=np.float64)

    uv = np.zeros((n_fine, 2), dtype=np.float64)
    is_anchor = np.zeros(n_fine, dtype=np.bool_)
    visited = np.zeros(n_fine, dtype=np.bool_)
    queue = np.empty(n_fine, dtype=np.int64)
    queue_head = 0
    queue_tail = 0
    anchor_sum_u = 0.0
    anchor_sum_v = 0.0
    anchor_count = 0

    # Stage 1: Multi-source BFS graph-Voronoi initialization from coarse anchors.
    for anchor_pos in range(len(anchor_fine_idx)):
        fine_vertex = anchor_fine_idx[anchor_pos]
        if fine_vertex < 0 or fine_vertex >= n_fine:
            continue
        is_anchor[fine_vertex] = True
        if not visited[fine_vertex]:
            visited[fine_vertex] = True
            anchor_u = anchor_uv[anchor_pos, 0]
            anchor_v = anchor_uv[anchor_pos, 1]
            uv[fine_vertex, 0] = anchor_u
            uv[fine_vertex, 1] = anchor_v
            anchor_sum_u += anchor_u
            anchor_sum_v += anchor_v
            anchor_count += 1
            queue[queue_tail] = fine_vertex
            queue_tail += 1

    if anchor_count == 0:
        raise ValueError("No valid anchor indices for intrinsic prolongation.")

    # Propagate nearest-anchor coordinates across fine graph edges in BFS order.
    while queue_head < queue_tail:
        vertex = queue[queue_head]
        queue_head += 1
        src_u = uv[vertex, 0]
        src_v = uv[vertex, 1]
        for edge_idx in range(adj_offsets[vertex], adj_offsets[vertex + 1]):
            neighbor = adj_flat[edge_idx]
            if not visited[neighbor]:
                visited[neighbor] = True
                uv[neighbor, 0] = src_u
                uv[neighbor, 1] = src_v
                queue[queue_tail] = neighbor
                queue_tail += 1

    # Disconnected vertex centroid fallback for any unvisited fine vertices.
    if queue_tail < n_fine:
        mean_u = anchor_sum_u / anchor_count
        mean_v = anchor_sum_v / anchor_count
        for vertex in range(n_fine):
            if not visited[vertex]:
                uv[vertex, 0] = mean_u
                uv[vertex, 1] = mean_v

    if n_jacobi <= 0:
        return uv

    # Stage 2: Jacobi harmonic interior smoothing with anchor pinning, followed
    # by relaxed anchor blending in the final _ANCHOR_RELAX_TAIL_ITERS steps.
    uv_next = uv.copy()
    for iter_idx in range(n_jacobi):
        relax_anchors = (n_jacobi > _ANCHOR_RELAX_TAIL_ITERS) and (
            iter_idx >= (n_jacobi - _ANCHOR_RELAX_TAIL_ITERS)
        )
        for vertex in range(n_fine):
            if is_anchor[vertex] and not relax_anchors:
                uv_next[vertex, 0] = uv[vertex, 0]
                uv_next[vertex, 1] = uv[vertex, 1]
                continue
            degree = adj_offsets[vertex + 1] - adj_offsets[vertex]
            if degree == 0:
                uv_next[vertex, 0] = uv[vertex, 0]
                uv_next[vertex, 1] = uv[vertex, 1]
                continue
            sum_u = 0.0
            sum_v = 0.0
            for edge_idx in range(adj_offsets[vertex], adj_offsets[vertex + 1]):
                neighbor = adj_flat[edge_idx]
                sum_u += uv[neighbor, 0]
                sum_v += uv[neighbor, 1]
            avg_u = sum_u / degree
            avg_v = sum_v / degree
            if is_anchor[vertex] and relax_anchors:
                uv_next[vertex, 0] = (
                    _ANCHOR_RELAX_WEIGHT * uv[vertex, 0]
                    + (1.0 - _ANCHOR_RELAX_WEIGHT) * avg_u
                )
                uv_next[vertex, 1] = (
                    _ANCHOR_RELAX_WEIGHT * uv[vertex, 1]
                    + (1.0 - _ANCHOR_RELAX_WEIGHT) * avg_v
                )
            else:
                uv_next[vertex, 0] = avg_u
                uv_next[vertex, 1] = avg_v
        uv, uv_next = uv_next, uv
    return uv


def verify_coarse_anchors_cover_components(
    faces: np.ndarray,
    anchor_fine_idx: np.ndarray,
) -> None:
    """Verify every connected component of the fine mesh has a coarse anchor.

    Computes the undirected vertex-adjacency connected components of ``faces``
    and confirms that at least one coarse anchor in ``anchor_fine_idx`` belongs
    to each component whenever the fine mesh is disconnected.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Fine-mesh triangle vertex indices.
    anchor_fine_idx : ndarray of shape (n_anchors,)
        Fine-mesh vertex indices corresponding to the coarse anchors.

    Raises
    ------
    ValueError
        If the fine mesh contains more than one connected component and at least
        one component lacks any coarse anchor vertex.

    Notes
    -----
    Imports ``igl`` and ``scipy.sparse.csgraph`` locally to avoid heavy
    module-import side effects and keep this module strictly JAX-free.
    """
    import igl
    from scipy.sparse import csgraph

    faces_arr = np.asarray(faces, dtype=np.int64)
    if len(faces_arr) == 0:
        return
    anchor_idx = np.asarray(anchor_fine_idx, dtype=np.int64)

    fine_adj = igl.adjacency_matrix(faces_arr)
    n_comp_fine, comp_labels = csgraph.connected_components(fine_adj, directed=False)
    if n_comp_fine > 1:
        valid_anchors = anchor_idx[(anchor_idx >= 0) & (anchor_idx < len(comp_labels))]
        anchor_comps = set(comp_labels[valid_anchors].tolist())
        if len(anchor_comps) < n_comp_fine:
            raise ValueError(
                "Fine mesh has disconnected components without coarse anchors"
            )
