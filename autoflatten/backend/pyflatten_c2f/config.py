"""Configuration for the PyFlatten coarse-to-fine multigrid backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..pyflatten.config import (
    DistanceOptimalScaleConfig,
    FinalNegativeAreaRemovalConfig,
    KRingConfig,
    LineSearchConfig,
    PhaseConfig,
    PyflattenConfig,
)


@dataclass
class CoarseToFineConfig:
    """Coarse-to-fine multigrid initialization parameters."""

    target_faces: int = 16000
    coarse_k_ring: int = 3
    coarse_n_neighbors_per_ring: Optional[int] = 6
    coarse_n_coarse_steps: int = 7
    coarse_max_smooth: int = 64
    coarse_iters_per_level: int = 25
    prolongation_jacobi_iters: int = 30


def _default_c2f_phases() -> list[PhaseConfig]:
    return [
        PhaseConfig(
            name="epoch_2",
            l_nlarea=1.0,
            l_dist=1.0,
            smoothing_schedule=[32, 8],
            iters_per_level=15,
        ),
        PhaseConfig(
            name="epoch_3",
            l_nlarea=0.1,
            l_dist=1.0,
            smoothing_schedule=[16, 4, 1, 0],
            iters_per_level=30,
        ),
    ]


def _default_c2f_final_nar() -> FinalNegativeAreaRemovalConfig:
    return FinalNegativeAreaRemovalConfig(
        enabled=True,
        base_averages=16,
        l_dist_ratios=[1e-5, 1e-3, 1e-2, 1e-1],
        iters_per_level=20,
        min_area_pct=0.0,
    )


@dataclass
class PyflattenC2FConfig(PyflattenConfig):
    """Typed configuration for the PyFlatten coarse-to-fine JAX backend."""

    coarse: CoarseToFineConfig = field(default_factory=CoarseToFineConfig)
    final_negative_area_removal: FinalNegativeAreaRemovalConfig = field(
        default_factory=_default_c2f_final_nar
    )
    phases: list[PhaseConfig] = field(default_factory=_default_c2f_phases)

    @classmethod
    def _presets(cls):
        return {
            "default": cls,
            "fast": lambda: cls(
                kring=KRingConfig(k_ring=7, n_neighbors_per_ring=6),
                line_search=LineSearchConfig(n_coarse_steps=7),
                final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                    enabled=True,
                    base_averages=16,
                    l_dist_ratios=[1e-5, 1e-3, 1e-2, 1e-1],
                    iters_per_level=15,
                    min_area_pct=0.0,
                ),
                distance_optimal_scale=DistanceOptimalScaleConfig(
                    enabled=True,
                    n_sources=80,
                    seed=0,
                ),
                phases=[
                    PhaseConfig(
                        name="epoch_3",
                        l_nlarea=0.1,
                        l_dist=1.0,
                        smoothing_schedule=[16, 4, 1, 0],
                        iters_per_level=20,
                    )
                ],
            ),
            "interactive": lambda: cls(
                coarse=CoarseToFineConfig(
                    target_faces=4000,
                    coarse_k_ring=3,
                    coarse_n_neighbors_per_ring=6,
                    coarse_n_coarse_steps=7,
                    coarse_max_smooth=32,
                    coarse_iters_per_level=15,
                    prolongation_jacobi_iters=20,
                ),
                kring=KRingConfig(k_ring=4, n_neighbors_per_ring=6),
                line_search=LineSearchConfig(n_coarse_steps=7),
                final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                    enabled=True,
                    base_averages=8,
                    l_dist_ratios=[1e-3, 1e-2, 1e-1],
                    iters_per_level=12,
                    min_area_pct=0.0,
                ),
                distance_optimal_scale=DistanceOptimalScaleConfig(
                    enabled=True,
                    n_sources=60,
                    seed=0,
                ),
                phases=[
                    PhaseConfig(
                        name="epoch_3",
                        l_nlarea=0.1,
                        l_dist=1.0,
                        smoothing_schedule=[8, 2, 0],
                        iters_per_level=12,
                    )
                ],
                align_orientation=False,
                verbose=False,
            ),
        }
