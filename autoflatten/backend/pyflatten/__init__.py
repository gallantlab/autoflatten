"""PyFlatten backend (single-scale JAX-accelerated cortical surface flattening).

Exposes :class:`PyflattenBackend` and the typed :class:`PyflattenConfig`
hierarchy without importing JAX or solver submodules at import time. Heavy
JAX-dependent symbols listed in ``_LAZY_EXPORTS`` are resolved on demand via
:func:`__getattr__`.
"""

from __future__ import annotations

import importlib
import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ...mesh import count_flipped_triangles_np
from .._threading import configure_threading
from ..base import FlattenBackend, MeshFlattenResult, _throttle_snapshot_callback
from .config import (
    ConvergenceConfig,
    DistanceOptimalScaleConfig,
    FinalNegativeAreaRemovalConfig,
    KRingConfig,
    LineSearchConfig,
    NegativeAreaRemovalConfig,
    PhaseConfig,
    PyflattenConfig,
    SpringSmoothingConfig,
    _default_phases,
    get_kring_cache_filename,
)

_get_kring_cache_filename = get_kring_cache_filename

_REQUIRED_MODULES: tuple[str, ...] = ("jax", "igl", "numba")


def _check_pyflatten_available() -> bool:
    """Check whether PyFlatten runtime dependencies can be imported.

    Attempts to import ``jax``, ``igl``, and ``numba``, logging any missing
    dependencies at debug level instead of raising at backend discovery time.

    Returns
    -------
    bool
        ``True`` if ``jax``, ``igl``, and ``numba`` are all importable, and
        ``False`` otherwise.

    Notes
    -----
    Called lazily by :meth:`PyflattenBackend.is_available` and shared by the
    coarse-to-fine backend so package import remains JAX-free until backend
    availability is explicitly probed.
    """
    logger = logging.getLogger(__name__)
    missing = []
    for module in _REQUIRED_MODULES:
        try:
            __import__(module)
        except ImportError as exc:
            missing.append(f"{module}: {exc}")
    if missing:
        logger.debug("PyFlatten dependencies unavailable: %s", "; ".join(missing))
        return False
    return True


class PyflattenBackend(FlattenBackend):
    """Single-scale JAX-accelerated FreeSurfer-style flattening backend.

    Implements the :class:`~autoflatten.backend.base.FlattenBackend` contract
    using :class:`PyflattenConfig` and lazily importing ``SurfaceFlattener``
    from ``.solver`` only when flattening actually executes.

    Attributes
    ----------
    name : str
        Canonical backend identifier (``"pyflatten"``).
    label : str
        Human-readable display name (``"PyFlatten (JAX)"``).
    badge_tone : str
        UI badge color token (``"indigo"``).
    config_class : type of PyflattenConfig
        Typed configuration dataclass associated with this backend.
    supports_in_memory : bool
        Indicates that :meth:`flatten_mesh` is implemented (``True``).
    uses_jax : bool
        Indicates that :func:`configure_threading` must configure XLA flags
        before solver import (``True``).
    default_snapshot_every : int
        Default iteration stride for optimization snapshot capture (``10``).
    """

    name = "pyflatten"
    label = "PyFlatten (JAX)"
    badge_tone = "indigo"
    config_class = PyflattenConfig
    supports_in_memory = True
    uses_jax = True
    default_snapshot_every = 10

    def is_available(self) -> bool:
        """Check whether JAX, libigl, and numba dependencies are available.

        Returns
        -------
        bool
            ``True`` when all required runtime dependencies can be imported.
        """
        return _check_pyflatten_available()

    def get_install_instructions(self) -> str:
        """Return pip installation instructions for PyFlatten dependencies.

        Returns
        -------
        str
            Human-readable guidance for installing CPU or CUDA dependencies.
        """
        return (
            "PyFlatten backend requires JAX, libigl, and numba.\n"
            "Install with: pip install autoflatten\n"
            "For GPU acceleration: pip install autoflatten[cuda]"
        )

    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: PyflattenConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Flatten a FreeSurfer patch file and return solver diagnostics.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer ``.patch.3d`` surface patch file.
        surface_path : str
            Path to the matching FreeSurfer base surface (for example
            ``lh.fiducial``) used for 3D geodesic target distances.
        output_path : str
            Destination path where the flattened ``.flat.patch.3d`` file is
            written.
        config : PyflattenConfig
            Resolved configuration controlling k-ring distances, initial
            projection, phase schedules, and post-processing.
        subject : str or None, default=None
            Optional FreeSurfer subject identifier passed by
            :meth:`FlattenBackend.flatten` (unused by this solver).
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` snapshots during
            optimization.
        snapshot_min_interval_s : float, default=0.0
            Minimum interval in seconds between intermediate snapshot callback
            invocations.
        should_cancel : callable or None, default=None
            Optional zero-argument predicate polled between phases; returning
            ``True`` raises :class:`~autoflatten.backend.base.FlattenCancelledError`.

        Returns
        -------
        dict of {str: Any}
            Dictionary containing ``"solver_metrics"`` (distance error,
            initial flipped count, and optimal scale) and ``"snapshot_mesh"``
            (``(vertices, faces, orig_indices)`` tuple for snapshot saving).
        """
        from .solver import SurfaceFlattener

        if config.verbose:
            print(
                f"  K-ring: {config.kring.k_ring}, "
                f"neighbors/ring: {config.kring.n_neighbors_per_ring}"
            )
            print(f"  Init method: {config.init_method}")
            print(
                f"  Metric weighting: boundary_degree_balance="
                f"{config.boundary_degree_balance}, "
                f"length_power={config.metric_length_power}, "
                f"stretch_stiffening={config.stretch_stiffening}"
            )

        flattener = SurfaceFlattener(config)
        flattener.load_data(patch_path, surface_path)

        cache_path = None
        if config.cache_distances:
            cache_path = _get_kring_cache_filename(output_path, config.kring)

        flattener.compute_kring_distances(
            cache_path=cache_path, tqdm_position=config.tqdm_position
        )
        flattener.prepare_optimization()

        uv = flattener.run(
            snapshot_callback=_throttle_snapshot_callback(
                snapshot_callback, snapshot_min_interval_s
            ),
            should_cancel=should_cancel,
        )
        flattener.save_result(uv, output_path)

        return {
            "solver_metrics": {
                "solver_distance_error": flattener.last_distance_error,
                "log_distance_error": flattener.last_distance_error,
                "flipped_init": flattener.last_flipped_init,
                "distance_optimal_scale": flattener.last_optimal_scale,
            },
            "snapshot_mesh": (
                flattener.vertices,
                flattener.faces,
                flattener.orig_indices,
            ),
        }

    def flatten_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        config: PyflattenConfig | str | dict[str, Any] | None = None,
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
        """Flatten an in-memory disk-topology triangle mesh.

        Parameters
        ----------
        vertices : ndarray of shape (n_vertices, 3)
            3D vertex coordinates used to compute target geodesic distances.
        faces : ndarray of shape (n_faces, 3)
            Triangle vertex index array defining a single-boundary disk mesh.
        config : PyflattenConfig, str, dict, or None, default=None
            Optional typed configuration, path to a JSON file, or mapping of
            configuration overrides.
        preset : str, default="default"
            Named preset from :meth:`PyflattenConfig.available_presets` when
            ``config`` is not already a :class:`PyflattenConfig` instance.
        overrides : dict or list of str, optional
            Additional field overrides (including dotted paths or
            ``KEY=VALUE`` strings) applied after resolving ``preset`` and
            ``config``.
        n_jobs : int or None, default=None
            Optional CPU thread count override (``-1`` uses all CPUs).
        verbose : bool or None, default=None
            Optional verbosity override.
        ref_vertices : ndarray of shape (n_vertices, 3) or None, default=None
            Optional reference 3D coordinates used for initial projection and
            orientation alignment when distinct from ``vertices``.
        uv_init : ndarray of shape (n_vertices, 2) or None, default=None
            Optional warm-start 2D coordinates bypassing
            :meth:`SurfaceFlattener.initial_projection`.
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` snapshots during
            optimization.
        snapshot_min_interval_s : float, default=0.0
            Minimum interval in seconds between intermediate snapshot callback
            invocations.
        should_cancel : callable or None, default=None
            Optional cancellation predicate checked between optimization phases.

        Returns
        -------
        MeshFlattenResult
            Flattened 2D coordinates, timing, flipped-triangle count, mean
            percentage distance error, per-vertex distortion array, and warm-start
            flag.
        """
        cfg = self.build_config(
            config,
            preset=preset,
            overrides=overrides,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        configure_threading(cfg.n_jobs, configure_xla=self.uses_jax)
        from .solver import SurfaceFlattener

        t0 = time.perf_counter()

        flattener = SurfaceFlattener(cfg)
        flattener.load_arrays(vertices, faces, ref_vertices=ref_vertices)
        flattener.compute_kring_distances(tqdm_position=cfg.tqdm_position)
        flattener.prepare_optimization()

        uv = flattener.run(
            snapshot_callback=_throttle_snapshot_callback(
                snapshot_callback, snapshot_min_interval_s
            ),
            uv_init=uv_init,
            should_cancel=should_cancel,
        )
        elapsed = time.perf_counter() - t0
        n_flipped = count_flipped_triangles_np(uv, np.asarray(faces))
        v_dist = flattener.compute_vertex_distortion_pct(uv)
        mean_err = float(flattener.last_distance_error or 0.0)

        return MeshFlattenResult(
            uv=uv,
            backend=self.name,
            elapsed_seconds=elapsed,
            n_flipped=int(n_flipped),
            mean_pct_error=mean_err,
            vertex_distortion_pct=v_dist,
            used_warm_start=uv_init is not None,
        )


_LAZY_EXPORTS = {
    "SurfaceFlattener": ".solver",
    "align_to_freesurfer_orientation": ".solver",
    "count_flipped_triangles": ".solver",
    "compute_2d_areas": ".energy",
    "compute_3d_surface_area": ".energy",
    "compute_area_energy_fs_v6": ".energy",
    "compute_metric_energy": ".energy",
    "compute_spring_displacement": ".energy",
    "compute_undirected_metric_energy": ".energy",
    "get_vertices_with_negative_area": ".energy",
    "prepare_compact_smoothing_data": ".energy",
    "prepare_smoothing_data": ".energy",
    "prepare_undirected_metric_edges": ".energy",
    "smooth_gradient": ".energy",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve and cache JAX-dependent solver and energy exports.

    Parameters
    ----------
    name : str
        Attribute name requested from ``autoflatten.backend.pyflatten``.

    Returns
    -------
    Any
        Resolved object from ``.solver`` or ``.energy``, cached into module
        globals for subsequent lookups.

    Raises
    ------
    AttributeError
        If ``name`` is not listed in ``_LAZY_EXPORTS``.

    Notes
    -----
    Defers importing ``.solver`` and ``.energy`` (and thus ``jax``) until an
    exported JAX symbol is actually accessed.
    """
    submod_name = _LAZY_EXPORTS.get(name)
    if submod_name is not None:
        mod = importlib.import_module(submod_name, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ConvergenceConfig",
    "DistanceOptimalScaleConfig",
    "FinalNegativeAreaRemovalConfig",
    "KRingConfig",
    "LineSearchConfig",
    "NegativeAreaRemovalConfig",
    "PhaseConfig",
    "PyflattenBackend",
    "PyflattenConfig",
    "SpringSmoothingConfig",
    "SurfaceFlattener",
    "_default_phases",
    "get_kring_cache_filename",
]
