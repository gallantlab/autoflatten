"""PyFlatten backend (single-scale JAX-accelerated flattening)."""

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


def _check_pyflatten_available() -> bool:
    """Check if PyFlatten dependencies are available."""
    logger = logging.getLogger(__name__)
    missing = []
    for module in ("jax", "igl", "numba"):
        try:
            __import__(module)
        except ImportError as exc:
            missing.append(f"{module}: {exc}")
    if missing:
        logger.debug("PyFlatten dependencies unavailable: %s", "; ".join(missing))
        return False
    return True


class PyflattenBackend(FlattenBackend):
    """Single-scale JAX-accelerated FreeSurfer-style flattening backend."""

    name = "pyflatten"
    label = "PyFlatten (JAX)"
    badge_tone = "indigo"
    config_class = PyflattenConfig
    supports_in_memory = True
    uses_jax = True
    default_snapshot_every = 10

    def is_available(self) -> bool:
        return _check_pyflatten_available()

    def get_install_instructions(self) -> str:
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
        from .solver import SurfaceFlattener

        cfg = self.build_config(
            config,
            preset=preset,
            overrides=overrides,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        configure_threading(cfg.n_jobs, configure_xla=self.uses_jax)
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
