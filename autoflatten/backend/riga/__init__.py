"""RIGA backend (Rapid Injective Geodesic-ARAP flattening).

Provides :class:`RigaBackend`, wrapping the JAX-free multiscale second-order
Geodesic-ARAP CPU solver (:class:`RigaFlattener`) under the unified
:class:`~autoflatten.backend.base.FlattenBackend` interface.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ...mesh import count_flipped_triangles_np
from ..base import FlattenBackend, MeshFlattenResult
from .config import RigaConfig
from .solver import RigaCancelledError, RigaFlattener, warmup_riga_numba


def _check_riga_available() -> bool:
    """Check if RIGA dependencies (including libigl>=2.6.0 API) are available.

    Verifies that ``numpy``, ``scipy``, ``igl``, and ``numba`` can be imported
    and that ``igl.min_quad_with_fixed_data`` (introduced in ``libigl>=2.6.0``)
    is present.

    Returns
    -------
    bool
        ``True`` if all required dependencies and APIs are available,
        ``False`` otherwise.
    """
    logger = logging.getLogger(__name__)
    missing = []
    for module in ("numpy", "scipy", "igl", "numba"):
        try:
            __import__(module)
        except ImportError as exc:
            missing.append(f"{module}: {exc}")
    if missing:
        logger.debug("RIGA dependencies unavailable: %s", "; ".join(missing))
        return False
    import igl

    if not hasattr(igl, "min_quad_with_fixed_data"):
        logger.debug(
            "RIGA requires libigl>=2.6.0 (missing igl.min_quad_with_fixed_data)."
        )
        return False
    return True


def _vertex_distortion_from_kring(
    uv: np.ndarray,
    last_kring: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Compute per-vertex mean % geodesic distance distortion from RIGA k-ring edges.

    Averages the relative percentage edge-length error
    ``100 * |dist_2d - target_dist| / target_dist`` over all incident k-ring
    edges whose target 3D geodesic length exceeds ``1e-6``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Flattened 2D vertex coordinates.
    last_kring : tuple of (ndarray, ndarray, ndarray) or None
        Undirected k-ring edge tuple ``(edge_src, edge_dst, target_dist)``
        where ``edge_src`` and ``edge_dst`` are ``(E,)`` integer vertex index
        arrays and ``target_dist`` is an ``(E,)`` float64 array of target 3D
        geodesic distances.

    Returns
    -------
    ndarray of shape (V,)
        Per-vertex mean absolute percentage geodesic distance distortion.
        Vertices with no valid incident edges receive ``0.0``.
    """
    n_vertices = len(uv)
    if n_vertices == 0 or last_kring is None:
        return np.zeros(n_vertices, dtype=np.float64)

    edge_src, edge_dst, target_dist = last_kring
    valid_mask = target_dist > 1e-6
    if not np.any(valid_mask):
        return np.zeros(n_vertices, dtype=np.float64)

    src_valid = edge_src[valid_mask]
    dst_valid = edge_dst[valid_mask]
    target_valid = target_dist[valid_mask]

    dist_2d = np.hypot(
        uv[dst_valid, 0] - uv[src_valid, 0],
        uv[dst_valid, 1] - uv[src_valid, 1],
    )
    rel_pct_error = 100.0 * np.abs(dist_2d - target_valid) / target_valid
    vertex_error_sum = np.bincount(
        src_valid, weights=rel_pct_error, minlength=n_vertices
    ) + np.bincount(dst_valid, weights=rel_pct_error, minlength=n_vertices)
    vertex_degree = np.bincount(src_valid, minlength=n_vertices) + np.bincount(
        dst_valid, minlength=n_vertices
    )
    return np.where(
        vertex_degree > 0, vertex_error_sum / np.maximum(vertex_degree, 1), 0.0
    )


class RigaBackend(FlattenBackend):
    """RIGA backend for rapid injective cortical surface flattening.

    Exposes the multiscale second-order Geodesic-ARAP CPU solver
    (:class:`RigaFlattener`) under the unified
    :class:`~autoflatten.backend.base.FlattenBackend` contract, supporting both
    file-to-file flattening (:meth:`flatten`) and in-memory flattening
    (:meth:`flatten_mesh`).

    Attributes
    ----------
    name : str
        Canonical backend registry key (``"riga"``).
    label : str
        Human-readable display name (``"RIGA (Multiscale Geodesic-ARAP)"``).
    badge_tone : str
        Report/UI badge color token (``"emerald"``).
    config_class : type of RigaConfig
        Typed configuration class (:class:`RigaConfig`).
    supports_in_memory : bool
        Indicates support for :meth:`flatten_mesh` (``True``).
    default_snapshot_every : int
        Default snapshot capture stride in iterations (``1``).
    """

    name = "riga"
    label = "RIGA (Multiscale Geodesic-ARAP)"
    badge_tone = "emerald"
    config_class = RigaConfig
    supports_in_memory = True
    default_snapshot_every = 1

    def is_available(self) -> bool:
        """Check whether RIGA runtime dependencies are available.

        Returns
        -------
        bool
            ``True`` if ``numpy``, ``scipy``, ``libigl >= 2.6.0``, and
            ``numba`` are available; ``False`` otherwise.
        """
        return _check_riga_available()

    def get_install_instructions(self) -> str:
        """Return instructions for installing RIGA dependencies.

        Returns
        -------
        str
            Human-readable installation guidance message.
        """
        return (
            "RIGA backend requires numpy, scipy, libigl>=2.6.0, and numba.\n"
            "Install with: pip install autoflatten"
        )

    def warmup(self) -> None:
        """Pre-compile cached Numba kernels ahead of interactive solving.

        Executes :func:`warmup_riga_numba` on a tiny synthetic disk mesh so
        subsequent interactive solves avoid JIT compilation overhead.
        """
        warmup_riga_numba()

    def interactive_config(
        self, *, n_vertices: int = 16000, warm_start: bool = False
    ) -> RigaConfig:
        """Return a tuned interactive RIGA configuration for the active mesh size.

        Parameters
        ----------
        n_vertices : int, default=16000
            Number of vertices in the active surface patch.
        warm_start : bool, default=False
            Whether the solve will start from an existing 2D embedding.

        Returns
        -------
        RigaConfig
            Configuration tuned for low-latency interactive/GUI flattening.
        """
        return RigaConfig.interactive(n_vertices=n_vertices, warm_start=warm_start)

    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: RigaConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Run file-based RIGA flattening and return solver metrics and mesh metadata.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer 3D patch file (``.patch.3d``).
        surface_path : str
            Path to the base FreeSurfer surface file (e.g., ``lh.fiducial``).
        output_path : str
            Output path for the flattened patch (``.flat.patch.3d``).
        config : RigaConfig
            Resolved RIGA configuration instance.
        subject : str or None, default=None
            Optional FreeSurfer subject identifier (unused by RIGA solver,
            accepted for base backend interface compatibility).
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` optimization
            snapshots.
        snapshot_min_interval_s : float, default=0.0
            Minimum interval in seconds between intermediate snapshot emissions.
        should_cancel : callable or None, default=None
            Optional cancellation predicate polled during optimization; returning
            ``True`` raises :class:`RigaCancelledError`.

        Returns
        -------
        dict of str to Any
            Mapping with ``"solver_metrics"`` (distortion, initial flip count,
            optimal scale, and Stage 3 step statistics) and ``"snapshot_mesh"``
            (3D coordinates, patch faces, and original vertex indices).
        """
        if config.verbose:
            print(
                f"  Parameters: coarse_faces={config.coarse_target_faces}, "
                f"fine_k_ring={config.fine_k_ring}, "
                f"stage3_iters={config.stage3_iters}"
            )

        flattener = RigaFlattener(config)
        flattener.load_data(patch_path, surface_path)

        uv = flattener.run(
            snapshot_callback=snapshot_callback,
            should_cancel=should_cancel,
            snapshot_min_interval_s=snapshot_min_interval_s,
        )
        flattener.save_result(uv, output_path)

        verts_3d = (
            flattener.fiducial_vertices
            if flattener.fiducial_vertices is not None
            else flattener.vertices
        )
        s3_stats = flattener.last_stage3_stats
        return {
            "solver_metrics": {
                "solver_distance_error": flattener.last_mean_pct_error,
                "log_distance_error": flattener.last_mean_pct_error,
                "flipped_init": flattener.last_flipped_init,
                "distance_optimal_scale": flattener.last_optimal_scale,
                "stage3_stalled": flattener.last_stage3_stalled,
                "stage3_step_sum": s3_stats.get("step_sum"),
                "stage3_median_step": s3_stats.get("median_step"),
                "stage3_flip_capped_iters": s3_stats.get("flip_capped_iters"),
                "stage3_local_smoothed_iters": s3_stats.get("local_smoothed_iters"),
            },
            "snapshot_mesh": (
                verts_3d,
                flattener.faces,
                flattener.orig_indices,
            ),
        }

    def flatten_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        config: RigaConfig | str | dict[str, Any] | None = None,
        *,
        preset: str = "default",
        overrides: dict[str, Any] | list[str] | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        ref_vertices: np.ndarray | None = None,
        uv_init: np.ndarray | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> MeshFlattenResult:
        """Flatten an in-memory disk-topology triangle mesh with RIGA.

        Parameters
        ----------
        vertices : ndarray of shape (V, 3)
            3D vertex coordinates (typically fiducial vertices) used for
            intrinsic edge lengths and rest frames.
        faces : ndarray of shape (F, 3)
            Zero-indexed triangle connectivity array with disk topology.
        config : RigaConfig, str, dict, or None, default=None
            Optional config instance, JSON file path, or dictionary of field
            overrides.
        preset : str, default="default"
            Named preset (``"default"``, ``"fast"``, or ``"interactive"``)
            used when ``config`` is not a :class:`RigaConfig` instance.
        overrides : dict or list of str, optional
            Extra overrides as a dictionary or ``KEY=VALUE`` strings.
        n_jobs : int or None, default=None
            Optional CPU thread count override (``-1`` uses all CPUs).
        verbose : bool or None, default=None
            Optional verbosity override.
        ref_vertices : ndarray of shape (V, 3) or None, default=None
            Optional reference 3D coordinates (e.g., inflated surface) used for
            FreeSurfer orientation alignment when ``align_orientation=True``.
        uv_init : ndarray of shape (V, 2) or None, default=None
            Optional warm-start 2D coordinates. If flip-free (or locally
            untangleable within displacement limits), skips Stages 1 and 2.
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` optimization
            snapshots.
        snapshot_min_interval_s : float, default=0.0
            Minimum interval in seconds between intermediate snapshot emissions.
        should_cancel : callable or None, default=None
            Optional cancellation predicate polled during optimization; returning
            ``True`` raises :class:`RigaCancelledError`.

        Returns
        -------
        MeshFlattenResult
            Result object containing flattened ``uv`` coordinates of shape
            ``(V, 2)``, flip count, mean percentage geodesic distance error,
            per-vertex distortion array, elapsed runtime, and warm-start flag.
        """
        cfg = self.build_config(
            config,
            preset=preset,
            overrides=overrides,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        self.validate_environment()
        t0 = time.perf_counter()

        flattener = RigaFlattener(cfg)
        flattener.load_arrays(vertices, faces, ref_vertices=ref_vertices)
        uv = flattener.run(
            snapshot_callback=snapshot_callback,
            uv_init=uv_init,
            should_cancel=should_cancel,
            snapshot_min_interval_s=snapshot_min_interval_s,
        )
        elapsed = time.perf_counter() - t0
        n_flipped = count_flipped_triangles_np(uv, np.asarray(faces))
        v_dist = _vertex_distortion_from_kring(uv, flattener.last_kring)

        return MeshFlattenResult(
            uv=uv,
            backend=self.name,
            elapsed_seconds=elapsed,
            n_flipped=int(n_flipped),
            mean_pct_error=float(flattener.last_mean_pct_error),
            vertex_distortion_pct=v_dist,
            used_warm_start=bool(flattener.used_warm_start),
        )


__all__ = [
    "RigaBackend",
    "RigaCancelledError",
    "RigaConfig",
    "RigaFlattener",
    "warmup_riga_numba",
]
