"""Flip-free (Tutte/LSCM) initial projection for surface flattening.

The FreeSurfer-style normal-axis projection (:func:`freesurfer_projection` in
:mod:`.algorithm`) produces many flipped triangles, which the initial negative-area-removal
(NAR) phase then spends time un-flipping. A **Tutte embedding** (harmonic map with the
boundary pinned to a convex circle) is *guaranteed flip-free* for disk topology, so starting
from it lets the initial-NAR phase be skipped entirely and feeds a clean map straight into
the existing geodesic-stress refinement (epochs + final NAR + spring).

This is the default initial projection used by :class:`SurfaceFlattener`
(``FlattenConfig.init_method == "tutte"``); the validation that motivated shipping it
is in ``benchmark/FINDINGS.md`` of the gallantlab/autoflatten-paper repository.
"""

from __future__ import annotations

import warnings

import numpy as np
from numba import njit


def flipfree_init(
    vertices: np.ndarray,
    faces: np.ndarray,
    method: str = "tutte",
    boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a flip-free 2D embedding of a disk-topology patch.

    Parameters
    ----------
    vertices : (V, 3) float
        3D patch vertices (use the smoothed/fiducial surface for intrinsic weights).
    faces : (F, 3) int
        Triangles (single boundary loop / disk topology).
    method : {"tutte", "lscm"}
        ``tutte`` — harmonic map with the boundary pinned to a circle. Guaranteed
        injective (Tutte's theorem) → no flipped triangles.
        ``lscm`` — least-squares conformal map (2 pinned boundary vertices). Lower angle
        distortion but *not* guaranteed flip-free.
    boundary : ndarray of int, optional
        Precomputed boundary loop vertex indices (from ``igl.boundary_loop``).
        If None, computed from ``faces``.

    Returns
    -------
    (V, 2) float
        2D coordinates (unscaled).
    """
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
        # Pin the two most distant boundary vertices to (0,0) and (1,0).
        b = np.array([bnd[0], bnd[len(bnd) // 2]], dtype=np.int64)
        bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        uv, _ = igl.lscm(v, f, b, bc)
    else:
        raise ValueError(f"Unknown init method: {method!r}")
    return np.asarray(uv, dtype=np.float64)


def scale_to_area(uv: np.ndarray, faces: np.ndarray, target_area: float) -> np.ndarray:
    """Uniformly scale ``uv`` so its total (unsigned) 2D area matches ``target_area``.

    Tutte/LSCM map to ~unit scale, while the geodesic targets are in mm; matching the 3D
    patch area gives the refinement a sensible starting scale.
    """
    v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    area2d = float(
        np.abs(
            0.5
            * (
                (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
                - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
            )
        ).sum()
    )
    if not (
        np.isfinite(area2d)
        and np.isfinite(target_area)
        and area2d > 0
        and target_area > 0
    ):
        return uv
    s = np.sqrt(target_area / area2d)
    centroid = uv.mean(axis=0)
    return (uv - centroid) * s + centroid


def _ensure_positive_ccw(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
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


@njit(cache=True)
def prolongate_intrinsic_numba(
    adj_flat: np.ndarray,
    adj_offsets: np.ndarray,
    anchor_fine_idx: np.ndarray,
    anchor_uv: np.ndarray,
    n_fine: int,
    n_jacobi: int = 30,
) -> np.ndarray:
    """Intrinsic graph-Voronoi + Jacobi harmonic prolongation from coarse anchors.

    Propagation and harmonic relaxation operate strictly along edges of the
    cut fine-patch graph so coordinates never interpolate across cuts or sulci.
    Duplicate entries in ``anchor_fine_idx`` preserve the first anchor's
    coordinate (first-wins).

    Parameters
    ----------
    adj_flat : ndarray of shape (2*E,) of int
        CSR neighbor indices for the fine patch graph.
    adj_offsets : ndarray of shape (n_fine + 1,) of int
        CSR row pointer offsets for the fine patch graph.
    anchor_fine_idx : ndarray of shape (C,) of int
        Fine-mesh vertex indices corresponding to coarse anchors.
    anchor_uv : ndarray of shape (C, 2) of float
        2D coordinates of the coarse anchor vertices.
    n_fine : int
        Total number of vertices in the fine patch.
    n_jacobi : int, default=30
        Number of intrinsic Jacobi harmonic smoothing iterations.

    Returns
    -------
    uv : ndarray of shape (n_fine, 2) of float64
        Prolonged 2D coordinates on the fine patch.
    """
    if n_fine <= 0:
        return np.zeros((0, 2), dtype=np.float64)

    uv = np.zeros((n_fine, 2), dtype=np.float64)
    is_anchor = np.zeros(n_fine, dtype=np.bool_)
    visited = np.zeros(n_fine, dtype=np.bool_)
    queue = np.empty(n_fine, dtype=np.int64)
    q_head = 0
    q_tail = 0
    anchor_sum0 = 0.0
    anchor_sum1 = 0.0
    anchor_cnt = 0

    for c in range(len(anchor_fine_idx)):
        fi = anchor_fine_idx[c]
        if fi < 0 or fi >= n_fine:
            continue
        is_anchor[fi] = True
        if not visited[fi]:
            visited[fi] = True
            u0 = anchor_uv[c, 0]
            u1 = anchor_uv[c, 1]
            uv[fi, 0] = u0
            uv[fi, 1] = u1
            anchor_sum0 += u0
            anchor_sum1 += u1
            anchor_cnt += 1
            queue[q_tail] = fi
            q_tail += 1

    if anchor_cnt == 0:
        raise ValueError("No valid anchor indices for intrinsic prolongation.")

    while q_head < q_tail:
        u = queue[q_head]
        q_head += 1
        ux = uv[u, 0]
        uy = uv[u, 1]
        for j in range(adj_offsets[u], adj_offsets[u + 1]):
            nb = adj_flat[j]
            if not visited[nb]:
                visited[nb] = True
                uv[nb, 0] = ux
                uv[nb, 1] = uy
                queue[q_tail] = nb
                q_tail += 1

    # Guard disconnected vertices without anchors against collapsing to (0, 0)
    if q_tail < n_fine:
        mean0 = anchor_sum0 / anchor_cnt
        mean1 = anchor_sum1 / anchor_cnt
        for v in range(n_fine):
            if not visited[v]:
                uv[v, 0] = mean0
                uv[v, 1] = mean1

    if n_jacobi <= 0:
        return uv

    uv_next = uv.copy()
    for it in range(n_jacobi):
        relax_anchors = (n_jacobi > 4) and (it >= (n_jacobi - 4))
        for v in range(n_fine):
            if is_anchor[v] and not relax_anchors:
                uv_next[v, 0] = uv[v, 0]
                uv_next[v, 1] = uv[v, 1]
                continue
            deg = adj_offsets[v + 1] - adj_offsets[v]
            if deg == 0:
                uv_next[v, 0] = uv[v, 0]
                uv_next[v, 1] = uv[v, 1]
                continue
            s0 = 0.0
            s1 = 0.0
            for j in range(adj_offsets[v], adj_offsets[v + 1]):
                nb = adj_flat[j]
                s0 += uv[nb, 0]
                s1 += uv[nb, 1]
            if is_anchor[v] and relax_anchors:
                uv_next[v, 0] = 0.5 * uv[v, 0] + 0.5 * (s0 / deg)
                uv_next[v, 1] = 0.5 * uv[v, 1] + 0.5 * (s1 / deg)
            else:
                uv_next[v, 0] = s0 / deg
                uv_next[v, 1] = s1 / deg
        uv, uv_next = uv_next, uv
    return uv


def coarse_to_fine_init(
    fiducial_vertices: np.ndarray,
    patch_vertices: np.ndarray,
    faces: np.ndarray,
    orig_area: float,
    c2f_config,
    boundary: np.ndarray | None = None,
    fallback_method: str = "tutte",
    verbose: bool = False,
    boundary_degree_balance: bool = False,
    metric_length_power: float = 0.0,
    stretch_stiffening: float = 0.0,
) -> tuple[np.ndarray, bool]:
    """Compute a coarse-to-fine intrinsic initialization for ``SurfaceFlattener``.

    Parameters
    ----------
    fiducial_vertices : ndarray of shape (V, 3)
        3D fiducial coordinates of the fine patch used for decimation and metric proxy.
    patch_vertices : ndarray of shape (V, 3)
        3D patch coordinates used if falling back to single-scale init.
    faces : ndarray of shape (F, 3)
        Fine patch triangle face indices.
    orig_area : float
        Original 3D surface area of the fine patch.
    c2f_config : CoarseToFineConfig
        Coarse-to-fine configuration parameters.
    boundary : ndarray of int, optional
        Precomputed boundary loop indices of the fine patch.
    fallback_method : {"tutte", "lscm"}, default="tutte"
        Init method used when the mesh is below threshold or decimation fails.
    verbose : bool, default=False
        Whether to log decimation statistics.

    Returns
    -------
    uv : (V, 2) float64
        Initial 2D coordinates scaled to ``orig_area`` with positive CCW winding.
    used_coarse : bool
        True if the coarse decimation + prolongation path ran; False if the
        mesh was below the size threshold or decimation fell back to Tutte/LSCM.
    """
    faces_i = np.asarray(faces, dtype=np.int64)
    if int(c2f_config.target_faces) <= 0 or len(faces_i) <= int(
        c2f_config.target_faces * 1.5
    ):
        uv = flipfree_init(
            patch_vertices, faces_i, method=fallback_method, boundary=boundary
        )
        uv = _ensure_positive_ccw(uv, faces_i)
        uv = scale_to_area(uv, faces_i, orig_area)
        return uv, False

    import igl
    from scipy.sparse import csgraph

    from .algorithm import (
        SurfaceFlattener,
        count_boundary_loops,
        remove_isolated_vertices,
        remove_small_components,
    )
    from .config import (
        FinalNegativeAreaRemovalConfig,
        FlattenConfig,
        KRingConfig,
        LineSearchConfig,
        PhaseConfig,
    )
    from .distance import _build_adj_csr
    from .energy import compute_3d_surface_area

    try:
        u_c, g_c, _, idx_i = igl.decimate(
            np.asfortranarray(fiducial_vertices, dtype=np.float64),
            np.asfortranarray(faces_i, dtype=np.int32),
            int(c2f_config.target_faces),
        )
        u_c, g_c, c1 = remove_small_components(
            u_c, g_c, max_small_component_size=50, warn_medium_threshold=500
        )
        idx_i = idx_i[c1]
        u_c, g_c, c2 = remove_isolated_vertices(u_c, g_c)
        idx_i = idx_i[c2]
        if len(u_c) == 0 or len(g_c) == 0 or len(idx_i) == 0:
            raise ValueError("Decimated coarse mesh is empty")
        n_edges = int(igl.edges(g_c).shape[0])
        euler = len(u_c) - n_edges + len(g_c)
        n_loops, _ = count_boundary_loops(g_c)
        coarse_area = compute_3d_surface_area(u_c, g_c)
        if euler != 1 or n_loops != 1 or coarse_area <= 0:
            raise ValueError(
                f"Coarse mesh failed disk check "
                f"(euler={euler}, n_loops={n_loops}, area={coarse_area:.4f})"
            )

        sched = []
        n = max(0, int(c2f_config.coarse_max_smooth))
        while n >= 1:
            sched.append(n)
            n //= 4
        sched.append(0)

        coarse_cfg = FlattenConfig(
            kring=KRingConfig(
                k_ring=int(c2f_config.coarse_k_ring),
                n_neighbors_per_ring=c2f_config.coarse_n_neighbors_per_ring,
            ),
            line_search=LineSearchConfig(
                n_coarse_steps=int(c2f_config.coarse_n_coarse_steps)
            ),
            phases=[
                PhaseConfig(
                    "epoch_1",
                    l_nlarea=1.0,
                    l_dist=0.1,
                    smoothing_schedule=sched,
                    iters_per_level=20,
                ),
                PhaseConfig(
                    "epoch_2",
                    l_nlarea=1.0,
                    l_dist=1.0,
                    smoothing_schedule=sched,
                    iters_per_level=20,
                ),
                PhaseConfig(
                    "epoch_3",
                    l_nlarea=0.1,
                    l_dist=1.0,
                    smoothing_schedule=sched,
                    iters_per_level=int(c2f_config.coarse_iters_per_level),
                ),
            ],
            final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                enabled=True,
                base_averages=min(8, max(0, int(c2f_config.coarse_max_smooth))),
                iters_per_level=15,
            ),
            verbose=False,
            align_orientation=False,
            boundary_degree_balance=boundary_degree_balance,
            metric_length_power=metric_length_power,
            stretch_stiffening=stretch_stiffening,
        )
        coarse_cfg.distance_optimal_scale.enabled = False
        coarse_cfg.coarse_to_fine.enabled = False

        if verbose:
            print(
                f"Coarse-to-fine init: decimated {len(faces_i):,} -> "
                f"{len(g_c):,} faces ({len(u_c):,} vertices)"
            )

        fl_c = SurfaceFlattener(coarse_cfg)
        fl_c.vertices = u_c
        fl_c.fiducial_vertices = u_c
        fl_c.faces = g_c
        fl_c._boundary_loop = igl.boundary_loop(g_c)
        fl_c.orig_area = coarse_area
        fl_c.compute_kring_distances()
        fl_c.prepare_optimization()
        uv_c = fl_c.run()

        adj_flat, adj_offsets = _build_adj_csr(
            np.asarray(faces_i, dtype=np.int32), len(fiducial_vertices)
        )
        # Ensure coarse anchors cover every connected component of the fine mesh
        fine_adj = igl.adjacency_matrix(faces_i)
        n_comp_fine, comp_labels = csgraph.connected_components(
            fine_adj, directed=False
        )
        if n_comp_fine > 1:
            anchor_comps = set(comp_labels[idx_i].tolist())
            if len(anchor_comps) < n_comp_fine:
                raise ValueError(
                    "Fine mesh has disconnected components without coarse anchors"
                )

        uv_lifted = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            np.asarray(idx_i, dtype=np.int64),
            np.asarray(uv_c, dtype=np.float64),
            len(fiducial_vertices),
            int(c2f_config.prolongation_jacobi_iters),
        )
    except Exception as exc:
        warnings.warn(
            f"Coarse-to-fine decimation fallback to {fallback_method!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        uv = flipfree_init(
            patch_vertices, faces_i, method=fallback_method, boundary=boundary
        )
        uv = _ensure_positive_ccw(uv, faces_i)
        uv = scale_to_area(uv, faces_i, orig_area)
        return uv, False

    uv_lifted = _ensure_positive_ccw(uv_lifted, faces_i)
    uv_lifted = scale_to_area(uv_lifted, faces_i, orig_area)
    return uv_lifted, True
