"""RIGA backend (Rapid Injective Geodesic-ARAP flattening)."""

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
    """Check if RIGA dependencies (including libigl>=2.6.0 API) are available."""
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
    """Compute per-vertex mean % geodesic distance distortion from RIGA k-ring edges."""
    n_v = len(uv)
    if n_v == 0 or last_kring is None:
        return np.zeros(n_v, dtype=np.float64)
    eu_s, ev_s, ed_s = last_kring
    valid_e = ed_s > 1e-6
    if not np.any(valid_e):
        return np.zeros(n_v, dtype=np.float64)
    d2d = np.hypot(
        uv[ev_s[valid_e], 0] - uv[eu_s[valid_e], 0],
        uv[ev_s[valid_e], 1] - uv[eu_s[valid_e], 1],
    )
    rel_e = 100.0 * np.abs(d2d - ed_s[valid_e]) / ed_s[valid_e]
    v_sum = np.bincount(eu_s[valid_e], weights=rel_e, minlength=n_v) + np.bincount(
        ev_s[valid_e], weights=rel_e, minlength=n_v
    )
    v_cnt = np.bincount(eu_s[valid_e], minlength=n_v) + np.bincount(
        ev_s[valid_e], minlength=n_v
    )
    return np.where(v_cnt > 0, v_sum / np.maximum(v_cnt, 1), 0.0)


class RigaBackend(FlattenBackend):
    """RIGA backend for rapid injective cortical surface flattening."""

    name = "riga"
    label = "RIGA (Multiscale Geodesic-ARAP)"
    badge_tone = "emerald"
    config_class = RigaConfig
    supports_in_memory = True
    default_snapshot_every = 1

    def is_available(self) -> bool:
        return _check_riga_available()

    def get_install_instructions(self) -> str:
        return (
            "RIGA backend requires numpy, scipy, libigl>=2.6.0, and numba.\n"
            "Install with: pip install autoflatten"
        )

    def warmup(self) -> None:
        warmup_riga_numba()

    def interactive_config(
        self, *, n_vertices: int = 16000, warm_start: bool = False
    ) -> RigaConfig:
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
