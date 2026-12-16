"""Configuration dataclasses for the PyFlatten backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..base import BackendConfig


@dataclass
class KRingConfig:
    """K-ring distance computation parameters."""

    k_ring: int = 7
    n_neighbors_per_ring: Optional[int] = 12


@dataclass
class ConvergenceConfig:
    """FreeSurfer-style convergence parameters."""

    base_tol: float = 0.2
    max_small: int = 50000
    total_small: int = 15000


@dataclass
class LineSearchConfig:
    """Vectorized line search parameters."""

    n_coarse_steps: int = 15
    max_mm: float = 1000.0
    min_mm: float = 0.001


@dataclass
class PhaseConfig:
    """Configuration for a single optimization phase."""

    name: str
    l_nlarea: float = 1.0
    l_dist: float = 1.0
    smoothing_schedule: list[int] = field(
        default_factory=lambda: [1024, 256, 64, 16, 4, 1, 0]
    )
    iters_per_level: int = 40
    base_tol: Optional[float] = None
    enabled: bool = True


@dataclass
class NegativeAreaRemovalConfig:
    """Configuration for the initial negative area removal phase."""

    base_averages: int = 1024
    min_area_pct: float = 0.5
    l_nlarea: float = 1.0
    l_dist_ratios: list[float] = field(
        default_factory=lambda: [1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
    )
    iters_per_level: int = 30
    base_tol: float = 0.5
    enabled: bool = False
    scale_area: bool = False


@dataclass
class SpringSmoothingConfig:
    """Configuration for final spring smoothing phase."""

    n_iterations: int = 5
    dt: float = 0.5
    max_step_mm: float = 1.0
    enabled: bool = True


@dataclass
class FinalNegativeAreaRemovalConfig:
    """Configuration for the final negative area removal step."""

    enabled: bool = True
    base_averages: int = 32
    l_nlarea: float = 1.0
    l_dist_ratios: list[float] = field(
        default_factory=lambda: [1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
    )
    base_tol: float = 0.01
    iters_per_level: int = 30
    min_area_pct: Optional[float] = None


@dataclass
class DistanceOptimalScaleConfig:
    """Configuration for the post-optimization distance-optimal output scale."""

    enabled: bool = True
    n_sources: int = 200
    seed: int = 0


def _default_phases() -> list[PhaseConfig]:
    """Return default optimization phases matching FreeSurfer's 3 epochs."""
    return [
        PhaseConfig(
            name="epoch_1",
            l_nlarea=1.0,
            l_dist=0.1,
            smoothing_schedule=[1024, 256, 64, 16, 4, 1, 0],
            iters_per_level=40,
        ),
        PhaseConfig(
            name="epoch_2",
            l_nlarea=1.0,
            l_dist=1.0,
            smoothing_schedule=[1024, 256, 64, 16, 4, 1, 0],
            iters_per_level=40,
        ),
        PhaseConfig(
            name="epoch_3",
            l_nlarea=0.1,
            l_dist=1.0,
            smoothing_schedule=[1024, 256, 64, 16, 4, 1, 0],
            iters_per_level=40,
        ),
    ]


@dataclass
class PyflattenConfig(BackendConfig):
    """Typed configuration for the single-scale PyFlatten JAX backend."""

    kring: KRingConfig = field(default_factory=KRingConfig)
    convergence: ConvergenceConfig = field(default_factory=ConvergenceConfig)
    line_search: LineSearchConfig = field(default_factory=LineSearchConfig)
    negative_area_removal: NegativeAreaRemovalConfig = field(
        default_factory=NegativeAreaRemovalConfig
    )
    final_negative_area_removal: FinalNegativeAreaRemovalConfig = field(
        default_factory=FinalNegativeAreaRemovalConfig
    )
    spring_smoothing: SpringSmoothingConfig = field(
        default_factory=SpringSmoothingConfig
    )
    distance_optimal_scale: DistanceOptimalScaleConfig = field(
        default_factory=DistanceOptimalScaleConfig
    )
    phases: list[PhaseConfig] = field(default_factory=_default_phases)
    print_every: int = 100
    strict_topology: bool = True
    initial_scale: float = 3.0
    align_orientation: bool = True
    init_method: str = "tutte"
    boundary_degree_balance: bool = True
    metric_length_power: float = 0.0
    stretch_stiffening: float = 4.0
    cache_distances: bool = False
    tqdm_position: int = 0

    @classmethod
    def _presets(cls):
        return {
            "default": cls,
            "fast": lambda: cls(
                kring=KRingConfig(k_ring=7, n_neighbors_per_ring=6),
                line_search=LineSearchConfig(n_coarse_steps=7),
            ),
            "legacy_freesurfer": lambda: cls(
                init_method="freesurfer",
                negative_area_removal=NegativeAreaRemovalConfig(enabled=True),
            ),
            "interactive": lambda: cls(
                kring=KRingConfig(k_ring=3, n_neighbors_per_ring=6),
                line_search=LineSearchConfig(n_coarse_steps=7),
                phases=[
                    PhaseConfig(
                        name="epoch_1",
                        l_nlarea=1.0,
                        l_dist=0.1,
                        smoothing_schedule=[64, 16, 4, 1, 0],
                        iters_per_level=20,
                    ),
                    PhaseConfig(
                        name="epoch_2",
                        l_nlarea=1.0,
                        l_dist=1.0,
                        smoothing_schedule=[64, 16, 4, 1, 0],
                        iters_per_level=20,
                    ),
                    PhaseConfig(
                        name="epoch_3",
                        l_nlarea=0.1,
                        l_dist=1.0,
                        smoothing_schedule=[64, 16, 4, 1, 0],
                        iters_per_level=25,
                    ),
                ],
                final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                    enabled=True,
                    base_averages=8,
                    l_dist_ratios=[1e-3, 1e-2, 1e-1],
                    iters_per_level=15,
                ),
                distance_optimal_scale=DistanceOptimalScaleConfig(
                    enabled=True,
                    n_sources=60,
                    seed=0,
                ),
                align_orientation=False,
                verbose=False,
            ),
        }


def get_kring_cache_filename(output_path: str, kring_config: KRingConfig) -> str:
    """Generate k-ring cache filename with parameters encoded."""
    if kring_config.n_neighbors_per_ring is None:
        suffix = f"kring_k{kring_config.k_ring}_nall.npz"
    else:
        suffix = (
            f"kring_k{kring_config.k_ring}_n{kring_config.n_neighbors_per_ring}.npz"
        )
    return f"{output_path}.{suffix}"
