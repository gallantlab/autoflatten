"""Configuration for the RIGA (Rapid Injective Geodesic-ARAP) backend."""

from __future__ import annotations

from dataclasses import dataclass

from ..base import BackendConfig


@dataclass
class RigaConfig(BackendConfig):
    """Typed configuration for the RIGA (Rapid Injective Geodesic-ARAP) flattener."""

    coarse_target_faces: int = 6500
    coarse_k_ring: int = 7
    coarse_graph_distance_correction: float = 1.05
    graph_distance_correction: float = 1.078
    tutte_min_cot_weight: float = 0.05
    coarse_smacof_iters: int = 130
    coarse_arap_weight: float = 0.14
    coarse_polish_iters: int = 45
    coarse_polish_ring_weight: float = 14.0
    coarse_polish_stiff_beta: float = 2.0
    coarse_polish_arap_weight: float = 0.10
    coarse_polish_area_weight: float = 0.30
    coarse_polish_symdir_weight: float = 0.05
    prolong_tether_weight: float = 10.0
    prolong_arap_iters: int = 3
    fine_k_ring: int = 5
    stage3_ring_weight: float = 15.0
    stage3_stiff_beta: float = 2.5
    stage3_arap_weight: float = 0.08
    stage3_area_weight: float = 0.22
    stage3_symdir_weight: float = 0.04
    stage3_iters: int = 30
    anderson_memory: int = 8
    lbfgs_memory: int = 8
    untangle_max_passes: int = 6
    untangle_min_det_margin: float = 0.03
    stage3_local_step_smoothing: bool = True
    smacof_tol: float = 1e-6
    lbfgs_gtol: float = 1e-6
    lbfgs_ftol: float = 1e-7
    record_history: bool = False
    strict_topology: bool = True
    align_orientation: bool = True
    distance_optimal_scale: bool = True

    def validate(self) -> None:
        """Validate RIGA hyperparameters."""
        if int(self.coarse_k_ring) < 1:
            raise ValueError(f"coarse_k_ring must be >= 1, got {self.coarse_k_ring!r}.")
        if int(self.fine_k_ring) < 1:
            raise ValueError(f"fine_k_ring must be >= 1, got {self.fine_k_ring!r}.")
        if int(self.lbfgs_memory) < 0:
            raise ValueError(f"lbfgs_memory must be >= 0, got {self.lbfgs_memory!r}.")
        if float(self.untangle_min_det_margin) < 0.0:
            raise ValueError(
                f"untangle_min_det_margin must be >= 0.0, got {self.untangle_min_det_margin!r}."
            )

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def _presets(cls):
        return {
            "default": cls,
            "fast": lambda: cls(
                coarse_target_faces=4500,
                coarse_k_ring=6,
                coarse_smacof_iters=85,
                coarse_polish_iters=25,
                fine_k_ring=4,
                stage3_iters=18,
            ),
            "interactive": lambda: cls(
                coarse_target_faces=3000,
                coarse_k_ring=5,
                coarse_smacof_iters=60,
                coarse_polish_iters=18,
                prolong_arap_iters=2,
                fine_k_ring=3,
                stage3_iters=15,
                smacof_tol=1e-4,
                lbfgs_gtol=1e-5,
                lbfgs_ftol=1e-5,
                align_orientation=False,
                distance_optimal_scale=True,
                verbose=False,
            ),
        }

    @classmethod
    def interactive(
        cls, *, n_vertices: int = 16000, warm_start: bool = False
    ) -> "RigaConfig":
        """Return a tuned interactive RIGA config for the active mesh size."""
        is_hi = n_vertices >= 12000
        return cls(
            coarse_target_faces=3500 if is_hi else 3000,
            coarse_k_ring=5,
            coarse_smacof_iters=65 if is_hi else 60,
            coarse_polish_iters=20 if is_hi else 18,
            prolong_arap_iters=2,
            fine_k_ring=3,
            stage3_iters=(22 if warm_start else 18)
            if is_hi
            else (20 if warm_start else 15),
            smacof_tol=1e-4,
            lbfgs_gtol=1e-5,
            lbfgs_ftol=1e-5,
            align_orientation=False,
            distance_optimal_scale=True,
            verbose=False,
        )
