"""Coarse-to-fine multigrid initialization and solver runner."""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Callable

import numpy as np
from numba import njit

from ...distance import _build_adj_csr
from ...mesh import (
    compute_3d_surface_area_np,
    count_boundary_loops,
    remove_isolated_vertices,
    remove_small_components,
    scale_to_area,
)
from ..base import FlattenCancelledError
from ..pyflatten.config import (
    FinalNegativeAreaRemovalConfig,
    KRingConfig,
    LineSearchConfig,
    PhaseConfig,
    PyflattenConfig,
    _default_phases,
)
from ..pyflatten.init import ensure_positive_ccw, flipfree_init
from ..pyflatten.solver import SurfaceFlattener
from .config import CoarseToFineConfig, PyflattenC2FConfig


@njit(cache=True)
def prolongate_intrinsic_numba(
    adj_flat: np.ndarray,
    adj_offsets: np.ndarray,
    anchor_fine_idx: np.ndarray,
    anchor_uv: np.ndarray,
    n_fine: int,
    n_jacobi: int = 30,
) -> np.ndarray:
    """Intrinsic graph-Voronoi + Jacobi harmonic prolongation from coarse anchors."""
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
    c2f_config: CoarseToFineConfig,
    boundary: np.ndarray | None = None,
    fallback_method: str = "tutte",
    verbose: bool = False,
    boundary_degree_balance: bool = False,
    metric_length_power: float = 0.0,
    stretch_stiffening: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, bool]:
    """Compute a coarse-to-fine intrinsic initialization."""
    faces_i = np.asarray(faces, dtype=np.int64)
    if int(c2f_config.target_faces) <= 0 or len(faces_i) <= int(
        c2f_config.target_faces * 1.5
    ):
        uv = flipfree_init(
            patch_vertices, faces_i, method=fallback_method, boundary=boundary
        )
        uv = ensure_positive_ccw(uv, faces_i)
        uv = scale_to_area(uv, faces_i, orig_area)
        return uv, False

    import igl
    from scipy.sparse import csgraph

    if should_cancel is not None and should_cancel():
        raise FlattenCancelledError()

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
        coarse_area = compute_3d_surface_area_np(u_c, g_c)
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

        coarse_cfg = PyflattenConfig(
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
        uv_c = fl_c.run(should_cancel=should_cancel)

        adj_flat, adj_offsets = _build_adj_csr(
            np.asarray(faces_i, dtype=np.int32), len(fiducial_vertices)
        )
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
    except FlattenCancelledError:
        raise
    except Exception as exc:
        warnings.warn(
            f"Coarse-to-fine decimation fallback to {fallback_method!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        uv = flipfree_init(
            patch_vertices, faces_i, method=fallback_method, boundary=boundary
        )
        uv = ensure_positive_ccw(uv, faces_i)
        uv = scale_to_area(uv, faces_i, orig_area)
        return uv, False

    uv_lifted = ensure_positive_ccw(uv_lifted, faces_i)
    uv_lifted = scale_to_area(uv_lifted, faces_i, orig_area)
    return uv_lifted, True


def run_c2f_flattener(
    flattener: SurfaceFlattener,
    config: PyflattenC2FConfig,
    *,
    cache_path: str | None = None,
    snapshot_callback=None,
    uv_init: np.ndarray | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Execute coarse-to-fine initialization followed by fine SurfaceFlattener polish."""
    if config.init_method == "freesurfer":
        warnings.warn(
            "init_method='freesurfer' is ignored for pyflatten_c2f "
            "(using coarse-to-fine init with 'tutte' fallback).",
            UserWarning,
            stacklevel=2,
        )

    flattener.compute_kring_distances(
        cache_path=cache_path, tqdm_position=config.tqdm_position
    )
    flattener.prepare_optimization()

    if uv_init is not None:
        uv_start = np.asarray(uv_init, dtype=np.float64)
        used_coarse = True
    else:
        fallback = (
            config.init_method if config.init_method in ("tutte", "lscm") else "tutte"
        )
        ref_v = (
            flattener.fiducial_vertices
            if flattener.fiducial_vertices is not None
            else flattener.vertices
        )
        t0_c2f = time.perf_counter()
        uv_start, used_coarse = coarse_to_fine_init(
            fiducial_vertices=ref_v,
            patch_vertices=flattener.vertices,
            faces=np.asarray(flattener.faces),
            orig_area=flattener.orig_area,
            c2f_config=config.coarse,
            boundary=flattener._boundary_loop,
            fallback_method=fallback,
            verbose=config.verbose,
            should_cancel=should_cancel,
        )
        flattener._last_coarse_init_time_s = time.perf_counter() - t0_c2f
        flattener._last_coarse_init_used = used_coarse

    run_cfg = copy.copy(config)
    if (
        not used_coarse
        and any(p.enabled for p in config.phases)
        and max(
            (
                max(p.smoothing_schedule)
                for p in config.phases
                if p.enabled and p.smoothing_schedule
            ),
            default=0,
        )
        < 256
    ):
        warnings.warn(
            "Coarse-to-fine init fell back to single-scale init; running default "
            "coarse smoothing schedule to guarantee global unfolding.",
            RuntimeWarning,
            stacklevel=2,
        )
        disabled_names = {p.name for p in config.phases if not p.enabled}
        fallback_phases = _default_phases()
        for p in fallback_phases:
            if p.name in disabled_names:
                p.enabled = False
        run_cfg.phases = fallback_phases

    flattener.config = run_cfg
    return flattener.run(
        snapshot_callback=snapshot_callback,
        uv_init=uv_start,
        should_cancel=should_cancel,
    )
