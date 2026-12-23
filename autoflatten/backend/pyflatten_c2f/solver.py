"""Coarse-to-fine multigrid initialization and solver runner.

Provides the JAX-accelerated coarse-to-fine optimization pipeline for
``pyflatten_c2f``:

1. **Coarse-level decimation and flattening**: decimates the fiducial surface
   to a disk-topology coarse patch via ``igl.decimate``, solves a fast
   three-epoch ``SurfaceFlattener`` problem on the coarse mesh, and lifts the
   resulting 2D UV coordinates back to the fine mesh via intrinsic
   graph-Voronoi and Jacobi harmonic prolongation.
2. **Fallback protection**: falls back cleanly to single-scale flip-free
   initialization (Tutte or LSCM) whenever the patch is already small,
   coarse decimation loses disk topology, or prolongation fails, restoring
   the default fine-scale smoothing schedule if needed for global unfolding.
"""

from __future__ import annotations

import copy
import time
import warnings
from collections.abc import Callable
from typing import Any

import igl
import numpy as np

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
    DistanceOptimalScaleConfig,
    FinalNegativeAreaRemovalConfig,
    KRingConfig,
    LineSearchConfig,
    PhaseConfig,
    PyflattenConfig,
    _default_phases,
)
from ..pyflatten.init import ensure_positive_ccw, flipfree_init
from ..pyflatten.solver import SurfaceFlattener
from ._prolongation import (
    prolongate_intrinsic_numba,
    verify_coarse_anchors_cover_components,
)
from .config import CoarseToFineConfig, PyflattenC2FConfig

_MIN_DECIMATION_FACE_RATIO = 1.5
_COARSE_SMALL_COMPONENT_MAX_VERTS = 50
_COARSE_MEDIUM_COMPONENT_WARN_VERTS = 500
_COARSE_SCHEDULE_DIVISOR = 4
_COARSE_EARLY_EPOCH_ITERS = 20
_COARSE_FINAL_NAR_MAX_AVERAGES = 8
_COARSE_FINAL_NAR_ITERS = 15
_MIN_GLOBAL_UNFOLD_SMOOTHING = 256

__all__ = [
    "coarse_to_fine_init",
    "prolongate_intrinsic_numba",
    "run_c2f_flattener",
]


# =============================================================================
# Coarse-scale decimation, optimization, and single-scale fallback helpers
# =============================================================================


def _build_coarse_smoothing_schedule(max_smooth: int) -> list[int]:
    """Build a geometric coarse-to-fine smoothing schedule ending at zero.

    Parameters
    ----------
    max_smooth : int
        Initial number of gradient-averaging passes for the coarsest level.
        Values ``<= 0`` yield ``[0]``.

    Returns
    -------
    schedule : list of int
        Descending integer smoothing counts divided repeatedly by
        ``_COARSE_SCHEDULE_DIVISOR`` (4) down to ``1``, followed by ``0``.
    """
    schedule: list[int] = []
    n_averages = max(0, int(max_smooth))
    while n_averages >= 1:
        schedule.append(n_averages)
        n_averages //= _COARSE_SCHEDULE_DIVISOR
    schedule.append(0)
    return schedule


def _decimate_to_coarse_disk(
    fiducial_vertices: np.ndarray,
    faces: np.ndarray,
    target_faces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Decimate a fine surface patch into a validated disk-topology coarse mesh.

    Parameters
    ----------
    fiducial_vertices : ndarray of shape (V, 3)
        Fine-mesh 3D vertex coordinates used for geometry-preserving
        decimation and area computation.
    faces : ndarray of shape (F, 3)
        Fine-mesh triangle vertex indices.
    target_faces : int
        Target triangle count passed to ``igl.decimate``.

    Returns
    -------
    coarse_vertices : ndarray of shape (V_c, 3) of float64
        Cleaned coarse-mesh 3D vertex positions.
    coarse_faces : ndarray of shape (F_c, 3) of int64
        Cleaned coarse-mesh triangle indices.
    anchor_fine_indices : ndarray of shape (V_c,) of int64
        Mapping from each coarse vertex to its birth vertex index in the fine
        mesh.
    coarse_area : float
        Total 3D surface area of the cleaned coarse mesh.

    Raises
    ------
    ValueError
        If ``target_faces <= 0``, the input or decimated mesh is empty, or the
        decimated mesh violates disk topology (``euler != 1``,
        ``n_loops != 1``, or ``coarse_area <= 0``).
    TopologyError
        If ``remove_small_components`` encounters a secondary disconnected
        component larger than ``_COARSE_MEDIUM_COMPONENT_WARN_VERTS`` vertices.
    """
    if int(target_faces) <= 0:
        raise ValueError(f"target_faces must be positive, got {target_faces}.")
    if len(fiducial_vertices) == 0 or len(faces) == 0:
        raise ValueError("Input mesh for coarse decimation is empty.")

    coarse_vertices, coarse_faces, _, anchor_fine_indices = igl.decimate(
        np.asfortranarray(fiducial_vertices, dtype=np.float64),
        np.asfortranarray(faces, dtype=np.int32),
        int(target_faces),
    )
    if (
        len(coarse_vertices) == 0
        or len(coarse_faces) == 0
        or len(anchor_fine_indices) == 0
    ):
        raise ValueError("Decimated coarse mesh is empty")

    coarse_vertices, coarse_faces, kept_comp_idx = remove_small_components(
        coarse_vertices,
        coarse_faces,
        max_small_component_size=_COARSE_SMALL_COMPONENT_MAX_VERTS,
        warn_medium_threshold=_COARSE_MEDIUM_COMPONENT_WARN_VERTS,
    )
    anchor_fine_indices = anchor_fine_indices[kept_comp_idx]

    coarse_vertices, coarse_faces, kept_used_idx = remove_isolated_vertices(
        coarse_vertices, coarse_faces
    )
    anchor_fine_indices = anchor_fine_indices[kept_used_idx]

    if (
        len(coarse_vertices) == 0
        or len(coarse_faces) == 0
        or len(anchor_fine_indices) == 0
    ):
        raise ValueError("Decimated coarse mesh is empty")

    n_edges = int(igl.edges(coarse_faces).shape[0])
    euler = len(coarse_vertices) - n_edges + len(coarse_faces)
    n_loops, _ = count_boundary_loops(coarse_faces)
    coarse_area = compute_3d_surface_area_np(coarse_vertices, coarse_faces)
    if euler != 1 or n_loops != 1 or coarse_area <= 0:
        raise ValueError(
            f"Coarse mesh failed disk check "
            f"(euler={euler}, n_loops={n_loops}, area={coarse_area:.4f})"
        )

    return (
        np.ascontiguousarray(coarse_vertices, dtype=np.float64),
        np.ascontiguousarray(coarse_faces, dtype=np.int64),
        np.asarray(anchor_fine_indices, dtype=np.int64),
        float(coarse_area),
    )


def _build_coarse_flattener_config(
    c2f_config: CoarseToFineConfig,
    *,
    boundary_degree_balance: bool,
    metric_length_power: float,
    stretch_stiffening: float,
) -> PyflattenConfig:
    """Construct the ``PyflattenConfig`` used for coarse-level flattening.

    Parameters
    ----------
    c2f_config : CoarseToFineConfig
        Coarse-level optimization and prolongation parameters.
    boundary_degree_balance : bool
        Whether to normalize metric edge weights by local vertex degree to
        suppress boundary hotspots.
    metric_length_power : float
        Exponent controlling edge-length metric weighting during coarse
        flattening.
    stretch_stiffening : float
        One-sided stretch stiffening factor applied to over-stretched edges.

    Returns
    -------
    coarse_config : PyflattenConfig
        Three-epoch coarse optimization configuration with silent logging,
        disabled post-hoc orientation alignment, and disabled distance-optimal
        rescaling.
    """
    smoothing_schedule = _build_coarse_smoothing_schedule(c2f_config.coarse_max_smooth)
    return PyflattenConfig(
        kring=KRingConfig(
            k_ring=int(c2f_config.coarse_k_ring),
            n_neighbors_per_ring=c2f_config.coarse_n_neighbors_per_ring,
        ),
        line_search=LineSearchConfig(
            n_coarse_steps=int(c2f_config.coarse_n_coarse_steps),
        ),
        phases=[
            PhaseConfig(
                "epoch_1",
                l_nlarea=1.0,
                l_dist=0.1,
                smoothing_schedule=list(smoothing_schedule),
                iters_per_level=_COARSE_EARLY_EPOCH_ITERS,
            ),
            PhaseConfig(
                "epoch_2",
                l_nlarea=1.0,
                l_dist=1.0,
                smoothing_schedule=list(smoothing_schedule),
                iters_per_level=_COARSE_EARLY_EPOCH_ITERS,
            ),
            PhaseConfig(
                "epoch_3",
                l_nlarea=0.1,
                l_dist=1.0,
                smoothing_schedule=list(smoothing_schedule),
                iters_per_level=int(c2f_config.coarse_iters_per_level),
            ),
        ],
        final_negative_area_removal=FinalNegativeAreaRemovalConfig(
            enabled=True,
            base_averages=min(
                _COARSE_FINAL_NAR_MAX_AVERAGES,
                max(0, int(c2f_config.coarse_max_smooth)),
            ),
            iters_per_level=_COARSE_FINAL_NAR_ITERS,
        ),
        distance_optimal_scale=DistanceOptimalScaleConfig(enabled=False),
        verbose=False,
        align_orientation=False,
        boundary_degree_balance=boundary_degree_balance,
        metric_length_power=metric_length_power,
        stretch_stiffening=stretch_stiffening,
    )


def _solve_coarse_patch(
    coarse_vertices: np.ndarray,
    coarse_faces: np.ndarray,
    coarse_area: float,
    coarse_config: PyflattenConfig,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Flatten the decimated coarse mesh with ``SurfaceFlattener``.

    Parameters
    ----------
    coarse_vertices : ndarray of shape (V_c, 3)
        Coarse-mesh 3D vertex coordinates.
    coarse_faces : ndarray of shape (F_c, 3)
        Coarse-mesh triangle vertex indices.
    coarse_area : float
        Total 3D surface area of the coarse mesh.
    coarse_config : PyflattenConfig
        Configuration governing the coarse-level optimization.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate checked by
        ``SurfaceFlattener.run``.

    Returns
    -------
    coarse_uv : ndarray of shape (V_c, 2) of float64
        Optimized 2D UV coordinates on the coarse mesh.

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel`` returns ``True`` during coarse optimization.
    """
    coarse_flattener = SurfaceFlattener(coarse_config)
    coarse_flattener.vertices = coarse_vertices
    coarse_flattener.fiducial_vertices = coarse_vertices
    coarse_flattener.faces = coarse_faces
    coarse_flattener._boundary_loop = igl.boundary_loop(coarse_faces)
    coarse_flattener.orig_area = coarse_area
    coarse_flattener.compute_kring_distances()
    coarse_flattener.prepare_optimization()
    return coarse_flattener.run(should_cancel=should_cancel)


def _compute_single_scale_fallback_uv(
    patch_vertices: np.ndarray,
    faces: np.ndarray,
    orig_area: float,
    *,
    fallback_method: str,
    boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Compute area-scaled, CCW-oriented single-scale fallback UV coordinates.

    Parameters
    ----------
    patch_vertices : ndarray of shape (V, 3)
        Fine-mesh 3D coordinates passed to ``flipfree_init``.
    faces : ndarray of shape (F, 3)
        Fine-mesh triangle vertex indices.
    orig_area : float
        Target 3D surface area used to rescale the resulting 2D patch.
    fallback_method : str
        Initial parameterization method passed to ``flipfree_init``
        (``"tutte"`` or ``"lscm"``).
    boundary : ndarray of shape (B,) or None, default=None
        Optional precomputed ordered boundary vertex loop.

    Returns
    -------
    uv : ndarray of shape (V, 2) of float64
        Flip-free, counter-clockwise 2D initialization scaled to
        ``orig_area``.

    Raises
    ------
    ValueError
        If ``fallback_method`` is unknown or the patch lacks a valid boundary
        loop.
    """
    uv = flipfree_init(patch_vertices, faces, method=fallback_method, boundary=boundary)
    uv = ensure_positive_ccw(uv, faces)
    return scale_to_area(uv, faces, orig_area)


# =============================================================================
# Public coarse-to-fine initialization and solver execution
# =============================================================================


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
    """Compute a coarse-to-fine intrinsic initialization for a surface patch.

    Decimates ``fiducial_vertices`` to approximately ``c2f_config.target_faces``
    triangles, flattens the coarse disk mesh with ``SurfaceFlattener``, and
    lifts the coarse UV solution onto the fine mesh via intrinsic graph-Voronoi
    and Jacobi harmonic prolongation. Falls back to single-scale
    ``flipfree_init`` if the fine mesh is too small to decimate or if coarse
    decimation, flattening, or prolongation fails.

    Parameters
    ----------
    fiducial_vertices : ndarray of shape (V, 3)
        Fine-mesh 3D fiducial coordinates used for decimation and area
        reference.
    patch_vertices : ndarray of shape (V, 3)
        Fine-mesh 3D coordinates passed to ``flipfree_init`` on fallback.
    faces : ndarray of shape (F, 3)
        Fine-mesh triangle vertex indices.
    orig_area : float
        Target 3D surface area of the fine patch used to rescale the final
        2D initialization.
    c2f_config : CoarseToFineConfig
        Coarse-to-fine decimation, coarse-solver, and prolongation settings.
    boundary : ndarray of shape (B,) or None, default=None
        Optional precomputed ordered boundary vertex loop for fallback
        parameterization.
    fallback_method : str, default="tutte"
        Single-scale initialization method (``"tutte"`` or ``"lscm"``) used
        when coarse initialization is skipped or falls back.
    verbose : bool, default=False
        Whether to print coarse decimation face and vertex counts to stdout.
    boundary_degree_balance : bool, default=False
        Whether to enable topological boundary-degree weight balancing during
        coarse-level optimization.
    metric_length_power : float, default=0.0
        Edge-length weighting exponent forwarded to the coarse optimizer.
    stretch_stiffening : float, default=0.0
        One-sided stretch stiffening factor forwarded to the coarse optimizer.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate.

    Returns
    -------
    uv_init : ndarray of shape (V, 2) of float64
        2D initial UV coordinates with positive CCW median triangle orientation
        and total unsigned area scaled to ``orig_area``.
    used_coarse : bool
        ``True`` if coarse-to-fine decimation, optimization, and prolongation
        succeeded; ``False`` if single-scale fallback initialization was used.

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel`` returns ``True`` before or during coarse
        optimization.
    ValueError
        If single-scale fallback is invoked with an invalid ``fallback_method``
        or non-disk patch boundary.

    Warns
    -----
    RuntimeWarning
        If coarse decimation, disk validation, coarse optimization, or
        prolongation raises a non-cancellation exception and falls back to
        single-scale initialization.

    Notes
    -----
    Coarse-to-fine initialization is skipped immediately (returning
    ``used_coarse=False``) when ``c2f_config.target_faces <= 0`` or
    ``len(faces) <= int(c2f_config.target_faces * _MIN_DECIMATION_FACE_RATIO)``.
    """
    faces_i = np.asarray(faces, dtype=np.int64)
    if int(c2f_config.target_faces) <= 0 or len(faces_i) <= int(
        c2f_config.target_faces * _MIN_DECIMATION_FACE_RATIO
    ):
        uv = _compute_single_scale_fallback_uv(
            patch_vertices,
            faces_i,
            orig_area,
            fallback_method=fallback_method,
            boundary=boundary,
        )
        return uv, False

    if should_cancel is not None and should_cancel():
        raise FlattenCancelledError()

    try:
        coarse_vertices, coarse_faces, anchor_fine_indices, coarse_area = (
            _decimate_to_coarse_disk(
                fiducial_vertices,
                faces_i,
                int(c2f_config.target_faces),
            )
        )
        coarse_config = _build_coarse_flattener_config(
            c2f_config,
            boundary_degree_balance=boundary_degree_balance,
            metric_length_power=metric_length_power,
            stretch_stiffening=stretch_stiffening,
        )
        if verbose:
            print(
                f"Coarse-to-fine init: decimated {len(faces_i):,} -> "
                f"{len(coarse_faces):,} faces ({len(coarse_vertices):,} vertices)"
            )

        coarse_uv = _solve_coarse_patch(
            coarse_vertices,
            coarse_faces,
            coarse_area,
            coarse_config,
            should_cancel=should_cancel,
        )

        adj_flat, adj_offsets = _build_adj_csr(
            np.asarray(faces_i, dtype=np.int32), len(fiducial_vertices)
        )
        verify_coarse_anchors_cover_components(faces_i, anchor_fine_indices)
        uv_lifted = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            np.asarray(anchor_fine_indices, dtype=np.int64),
            np.asarray(coarse_uv, dtype=np.float64),
            len(fiducial_vertices),
            int(c2f_config.prolongation_jacobi_iters),
        )
    except FlattenCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"Coarse-to-fine decimation fallback to {fallback_method!r}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        uv = _compute_single_scale_fallback_uv(
            patch_vertices,
            faces_i,
            orig_area,
            fallback_method=fallback_method,
            boundary=boundary,
        )
        return uv, False

    uv_lifted = ensure_positive_ccw(uv_lifted, faces_i)
    uv_lifted = scale_to_area(uv_lifted, faces_i, orig_area)
    return uv_lifted, True


def _prepare_fine_run_config(
    config: PyflattenC2FConfig,
    *,
    used_coarse: bool,
) -> PyflattenC2FConfig:
    """Resolve the fine-level optimization config after initialization.

    When coarse-to-fine initialization fell back to single-scale initialization
    and no enabled fine phase reaches ``_MIN_GLOBAL_UNFOLD_SMOOTHING`` (256),
    replaces the shortened C2F fine phases with ``_default_phases()`` so global
    unfolding still succeeds while preserving any disabled phase flags.

    Parameters
    ----------
    config : PyflattenC2FConfig
        User or preset coarse-to-fine backend configuration.
    used_coarse : bool
        Whether coarse-to-fine initialization succeeded (or a warm-start
        ``uv_init`` was supplied).

    Returns
    -------
    run_config : PyflattenC2FConfig
        Shallow copy of ``config`` with fine ``phases`` adjusted if fallback
        global unfolding is required.

    Warns
    -----
    RuntimeWarning
        If ``used_coarse`` is ``False`` and enabled phases have maximum
        smoothing below ``_MIN_GLOBAL_UNFOLD_SMOOTHING``.

    Notes
    -----
    Calls the module-global ``_default_phases()`` directly so unit tests
    patching ``autoflatten.backend.pyflatten_c2f.solver._default_phases``
    intercept the fallback schedule cleanly.
    """
    run_config = copy.copy(config)
    if used_coarse or not any(phase.enabled for phase in config.phases):
        return run_config

    max_enabled_smoothing = max(
        (
            max(phase.smoothing_schedule)
            for phase in config.phases
            if phase.enabled and phase.smoothing_schedule
        ),
        default=0,
    )
    if max_enabled_smoothing < _MIN_GLOBAL_UNFOLD_SMOOTHING:
        warnings.warn(
            "Coarse-to-fine init fell back to single-scale init; running default "
            "coarse smoothing schedule to guarantee global unfolding.",
            RuntimeWarning,
            stacklevel=3,
        )
        disabled_names = {phase.name for phase in config.phases if not phase.enabled}
        fallback_phases = _default_phases()
        for phase in fallback_phases:
            if phase.name in disabled_names:
                phase.enabled = False
        run_config.phases = fallback_phases

    return run_config


def run_c2f_flattener(
    flattener: SurfaceFlattener,
    config: PyflattenC2FConfig,
    *,
    cache_path: str | None = None,
    snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
    uv_init: np.ndarray | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Run coarse-to-fine initialization followed by fine ``SurfaceFlattener`` polish.

    Computes fine-mesh k-ring geodesic distances, prepares JAX optimization
    state, initializes 2D UV coordinates either from ``uv_init`` or via
    :func:`coarse_to_fine_init`, adjusts the fine phase schedule if single-scale
    fallback occurred, and executes ``flattener.run``.

    Parameters
    ----------
    flattener : SurfaceFlattener
        Prepared surface flattener instance with loaded mesh vertices and
        faces.
    config : PyflattenC2FConfig
        Coarse-to-fine backend configuration.
    cache_path : str or None, default=None
        Optional ``.npz`` cache path for loading or saving fine k-ring geodesic
        distances.
    snapshot_callback : callable or None, default=None
        Optional callback invoked with ``(uv, metadata)`` snapshots during fine
        optimization.
    uv_init : ndarray of shape (V, 2) or None, default=None
        Optional warm-start UV coordinates; when provided, skips
        :func:`coarse_to_fine_init` and keeps ``used_coarse=True``.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate checked before and during
        coarse and fine optimization.

    Returns
    -------
    uv : ndarray of shape (V, 2) of float64
        Final flattened 2D UV coordinates returned by ``flattener.run``.

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel`` triggers cancellation during coarse or fine
        optimization.
    ValueError
        If fallback initialization receives an unknown ``init_method`` or the
        patch lacks a single disk boundary loop.
    RuntimeError
        Propagated from ``SurfaceFlattener.run`` if optimization fails.

    Warns
    -----
    UserWarning
        If ``config.init_method == "freesurfer"``, which is ignored by
        ``pyflatten_c2f`` in favor of coarse-to-fine initialization with
        ``"tutte"`` fallback.
    RuntimeWarning
        If coarse-to-fine initialization falls back to single-scale
        initialization or restores the default fine smoothing schedule.

    Notes
    -----
    When ``uv_init`` is ``None``, records timing and outcome metadata on
    ``flattener._last_coarse_init_time_s`` and
    ``flattener._last_coarse_init_used`` before running fine-scale polish.
    """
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
        fallback_method = (
            config.init_method if config.init_method in ("tutte", "lscm") else "tutte"
        )
        ref_vertices = (
            flattener.fiducial_vertices
            if flattener.fiducial_vertices is not None
            else flattener.vertices
        )
        t0_c2f = time.perf_counter()
        uv_start, used_coarse = coarse_to_fine_init(
            fiducial_vertices=ref_vertices,
            patch_vertices=flattener.vertices,
            faces=np.asarray(flattener.faces),
            orig_area=flattener.orig_area,
            c2f_config=config.coarse,
            boundary=flattener._boundary_loop,
            fallback_method=fallback_method,
            verbose=config.verbose,
            should_cancel=should_cancel,
        )
        flattener._last_coarse_init_time_s = time.perf_counter() - t0_c2f
        flattener._last_coarse_init_used = used_coarse

    flattener.config = _prepare_fine_run_config(config, used_coarse=used_coarse)
    return flattener.run(
        snapshot_callback=snapshot_callback,
        uv_init=uv_start,
        should_cancel=should_cancel,
    )
