"""PyFlatten coarse-to-fine multigrid JAX backend."""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ...mesh import count_flipped_triangles_np
from .._threading import configure_threading
from ..base import FlattenBackend, MeshFlattenResult, _throttle_snapshot_callback
from ..pyflatten import _check_pyflatten_available
from ..pyflatten.config import get_kring_cache_filename
from .config import CoarseToFineConfig, PyflattenC2FConfig


class PyflattenC2FBackend(FlattenBackend):
    """Coarse-to-fine multigrid JAX-accelerated flattening backend."""

    name = "pyflatten_c2f"
    label = "PyFlatten Coarse-to-Fine (JAX)"
    badge_tone = "violet"
    config_class = PyflattenC2FConfig
    supports_in_memory = True
    uses_jax = True
    default_snapshot_every = 10

    def is_available(self) -> bool:
        return _check_pyflatten_available()

    def get_install_instructions(self) -> str:
        return (
            "PyFlatten Coarse-to-Fine backend requires JAX, libigl, and numba.\n"
            "Install with: pip install autoflatten\n"
            "For GPU acceleration: pip install autoflatten[cuda]"
        )

    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: PyflattenC2FConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        from ..pyflatten.solver import SurfaceFlattener
        from .solver import run_c2f_flattener

        if config.verbose:
            print(
                f"  K-ring: {config.kring.k_ring}, "
                f"neighbors/ring: {config.kring.n_neighbors_per_ring}"
            )
            print(
                f"  Coarse target faces: {config.coarse.target_faces}, "
                f"coarse_k_ring: {config.coarse.coarse_k_ring}"
            )

        flattener = SurfaceFlattener(config)
        flattener.load_data(patch_path, surface_path)

        cache_path = None
        if config.cache_distances:
            cache_path = get_kring_cache_filename(output_path, config.kring)

        uv = run_c2f_flattener(
            flattener,
            config,
            cache_path=cache_path,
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
        config: PyflattenC2FConfig | str | dict[str, Any] | None = None,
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
        from ..pyflatten.solver import SurfaceFlattener
        from .solver import run_c2f_flattener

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
        uv = run_c2f_flattener(
            flattener,
            cfg,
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


def __getattr__(name: str) -> Any:
    if name in (
        "coarse_to_fine_init",
        "prolongate_intrinsic_numba",
        "run_c2f_flattener",
    ):
        mod = importlib.import_module(".solver", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CoarseToFineConfig",
    "PyflattenC2FBackend",
    "PyflattenC2FConfig",
    "coarse_to_fine_init",
    "prolongate_intrinsic_numba",
    "run_c2f_flattener",
]
