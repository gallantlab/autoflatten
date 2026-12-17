"""Configuration for the RIGA (Rapid Injective Geodesic-ARAP) backend."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..base import BackendConfig

__all__ = ["RigaConfig"]


@dataclass
class RigaConfig(BackendConfig):
    """Typed configuration for the RIGA (Rapid Injective Geodesic-ARAP) flattener.

    Configures all stages of the multiscale second-order Geodesic-ARAP CPU
    solver: coarse scaffold decimation and exact fine-mesh geodesic extraction,
    Stage 1a Anderson-accelerated SMACOF + ARAP, Stage 1b guarded coarse
    equiareal Sobolev L-BFGS, Stage 2 harmonic prolongation and Garanzha
    untangling, Stage 3 untethered fine Sobolev L-BFGS polish, and
    post-processing alignment and scaling.

    Parameters
    ----------
    coarse_target_faces : int, default=6500
        Target triangle count for quadric decimation of the coarse scaffold.
        Patches with ``n_faces <= int(1.5 * coarse_target_faces)`` bypass
        decimation and run the direct single-resolution path.
    coarse_k_ring : int, default=7
        Topological k-ring hop radius on the coarse scaffold used to select
        pairs for exact fine-mesh geodesic evaluation in Stage 1a and Stage 1b.
        Must be ``>= 1``.
    coarse_graph_distance_correction : float, default=1.05
        Divisor applied to coarse mesh-graph shortest paths to approximate
        geodesic radii when setting the exact fine-mesh Dijkstra cutoff and
        fallback distances.
    graph_distance_correction : float, default=1.078
        Empirical divisor applied to fine mesh-graph Dijkstra distances to
        compensate for piecewise edge-path overestimation relative to true
        surface geodesics.
    tutte_min_cot_weight : float, default=0.05
        Lower clamp applied to off-diagonal cotangent weights when assembling
        positive-definite Laplacians for Tutte initialization, harmonic
        prolongation, and Sobolev preconditioning.
    coarse_smacof_iters : int, default=130
        Maximum Anderson-accelerated SMACOF + ARAP iterations in Stage 1a
        (capped at 80 on the direct fine-mesh path).
    coarse_arap_weight : float, default=0.14
        Coupling weight on the area-weighted ARAP regularization term during
        Stage 1a SMACOF optimization (and direct-path Stage 1).
    anderson_memory : int, default=8
        History window size for Anderson acceleration of the SMACOF fixed-point
        loop (internally clamped to at least 2).
    coarse_polish_iters : int, default=45
        Maximum Sobolev-preconditioned L-BFGS iterations in Stage 1b guarded
        coarse equiareal refinement.
    coarse_polish_ring_weight : float, default=14.0
        Multiplier applied to the degree-balanced coarse k-ring geodesic
        spring weights during Stage 1b.
    coarse_polish_stiff_beta : float, default=2.0
        Quartic stretch-stiffening coefficient penalizing over-stretched
        k-ring edges (``d_2d > d_target``) during Stage 1b.
    coarse_polish_arap_weight : float, default=0.10
        Weight on the per-triangle ARAP energy term during Stage 1b.
    coarse_polish_area_weight : float, default=0.30
        Weight on the equiareal logarithmic area term ``0.5 * (log det J)^2``
        during Stage 1b.
    coarse_polish_symdir_weight : float, default=0.05
        Weight on the Symmetric Dirichlet isometric barrier term during
        Stage 1b.
    prolong_tether_weight : float, default=10.0
        Soft anchor tether stiffness (scaled by vertex Voronoi area relative to
        total surface area) penalizing drift from prolonged coarse coordinates
        during Stage 2 local ARAP relaxation.
    prolong_arap_iters : int, default=3
        Number of tethered local-global ARAP iterations applied after harmonic
        prolongation in Stage 2 to relax anchor tent-pole artifacts.
    untangle_max_passes : int, default=6
        Maximum expanding-ring Garanzha subpatch untangling passes in Stage 2
        (and direct-mesh untangling) to eliminate flipped or degenerate faces.
    untangle_min_det_margin : float, default=0.03
        Minimum normalized Jacobian determinant ``A_2D / A_3D`` threshold
        targeted by post-untangle sliver lifting to prevent flip-capping
        deadzones in Stage 3. Must be ``>= 0.0``.
    fine_k_ring : int, default=5
        Topological k-ring hop radius on the fine mesh used to construct
        geodesic distance springs in Stage 3 (and direct Stage 1). Must be
        ``>= 1``.
    stage3_ring_weight : float, default=15.0
        Overall multiplier on degree-balanced fine k-ring geodesic spring
        weights during Stage 3.
    stage3_stiff_beta : float, default=2.5
        Quartic stretch-stiffening coefficient penalizing over-stretched fine
        k-ring edges (``d_2d > d_target``) during Stage 3.
    stage3_arap_weight : float, default=0.08
        Weight on the per-triangle ARAP energy term during Stage 3.
    stage3_area_weight : float, default=0.22
        Weight on the equiareal logarithmic area term ``0.5 * (log det J)^2``
        during Stage 3.
    stage3_symdir_weight : float, default=0.04
        Weight on the Symmetric Dirichlet isometric barrier term during Stage 3.
    stage3_iters : int, default=30
        Maximum flip-free Sobolev-preconditioned L-BFGS iterations in Stage 3.
    lbfgs_memory : int, default=8
        Number of L-BFGS curvature pairs retained in Stage 3 (Stage 1b uses
        ``max(lbfgs_memory, 10)``). Setting ``0`` uses pure
        Sobolev-preconditioned steepest descent. Must be ``>= 0``.
    stage3_local_step_smoothing : bool, default=True
        Whether to enable translation-invariant local Jacobi velocity smoothing
        around flip-limiting sliver triangles when the Stage 3 flip-free step
        bound becomes restrictive.
    smacof_tol : float, default=1e-6
        Early-stopping tolerance on relative energy decrease and
        area-normalized RMS step size for the SMACOF loop (two consecutive
        iterations below threshold trigger exit; ``0`` disables early stopping).
    lbfgs_gtol : float, default=1e-6
        Stopping tolerance on the area-normalized RMS gradient norm for
        Sobolev-preconditioned L-BFGS in Stages 1b and 3.
    lbfgs_ftol : float, default=1e-7
        Stopping tolerance on relative energy decrease (requiring two consecutive
        steps with ``alpha >= 0.5``) for Sobolev-preconditioned L-BFGS in
        Stages 1b and 3.
    record_history : bool, default=False
        Whether to record per-iteration diagnostics in
        ``RigaFlattener.history``.
    strict_topology : bool, default=True
        Whether to raise :class:`~autoflatten.mesh.TopologyError` when the
        input patch does not satisfy disk topology (Euler characteristic 1 and
        a single boundary loop). When ``False``, emits a warning instead.
    align_orientation : bool, default=True
        Whether to apply proper ``SO(2)`` rotation (preserving counter-clockwise
        orientation) to match the FreeSurfer projection plane.
    distance_optimal_scale : bool, default=True
        Whether to apply a uniform global scale factor minimizing fine k-ring
        geodesic distance error after optimization.
    n_jobs : int, default=-1
        Number of CPU threads for Numba parallel execution (``-1`` uses all
        available CPUs; inherited from
        :class:`~autoflatten.backend.base.BackendConfig`).
    verbose : bool, default=True
        Whether to print stage progress and summary diagnostics (inherited from
        :class:`~autoflatten.backend.base.BackendConfig`).
    overwrite : bool, default=True
        Whether to overwrite an existing flat patch file (inherited from
        :class:`~autoflatten.backend.base.BackendConfig`).
    save_metrics : bool, default=True
        Whether to compute and write ``.metrics.tsv`` and ``.metrics.json``
        sidecars (inherited from
        :class:`~autoflatten.backend.base.BackendConfig`).
    snapshot_path : str or None, default=None
        Optional ``.npz`` path to record intermediate optimization snapshots
        (inherited from :class:`~autoflatten.backend.base.BackendConfig`).
    snapshot_every : int or None, default=None
        Snapshot capture stride in iterations; ``None`` uses the backend
        default (inherited from :class:`~autoflatten.backend.base.BackendConfig`).

    Notes
    -----
    Named presets supported via :meth:`from_preset`:

    - ``"default"``: Full-accuracy preset for full-hemisphere cortical
      flatmaps (``coarse_target_faces=6500``, ``coarse_k_ring=7``,
      ``coarse_smacof_iters=130``, ``coarse_polish_iters=45``,
      ``fine_k_ring=5``, ``stage3_iters=30``).
    - ``"fast"``: Faster batch preset with a smaller scaffold and fewer
      iterations (``coarse_target_faces=4500``, ``coarse_k_ring=6``,
      ``coarse_smacof_iters=85``, ``coarse_polish_iters=25``,
      ``fine_k_ring=4``, ``stage3_iters=18``) while preserving full tolerances
      and orientation alignment.
    - ``"interactive"``: Low-latency preset for interactive GUI editing
      (``coarse_target_faces=3000``, ``coarse_k_ring=5``,
      ``coarse_smacof_iters=60``, ``coarse_polish_iters=18``,
      ``prolong_arap_iters=2``, ``fine_k_ring=3``, ``stage3_iters=15``,
      relaxed tolerances ``smacof_tol=1e-4``, ``lbfgs_gtol=1e-5``,
      ``lbfgs_ftol=1e-5``, ``align_orientation=False``, ``verbose=False``).
      Use :meth:`interactive` to also adapt to active mesh size and
      warm-start mode.
    """

    # --- Coarse scaffold decimation & geodesic graph ---
    coarse_target_faces: int = 6500
    coarse_k_ring: int = 7
    coarse_graph_distance_correction: float = 1.05
    graph_distance_correction: float = 1.078
    tutte_min_cot_weight: float = 0.05

    # --- Stage 1a: Coarse exact-geodesic SMACOF + ARAP ---
    coarse_smacof_iters: int = 130
    coarse_arap_weight: float = 0.14
    anderson_memory: int = 8

    # --- Stage 1b: Guarded coarse equiareal Sobolev polish ---
    coarse_polish_iters: int = 45
    coarse_polish_ring_weight: float = 14.0
    coarse_polish_stiff_beta: float = 2.0
    coarse_polish_arap_weight: float = 0.10
    coarse_polish_area_weight: float = 0.30
    coarse_polish_symdir_weight: float = 0.05

    # --- Stage 2: Harmonic prolongation & Garanzha untangling ---
    prolong_tether_weight: float = 10.0
    prolong_arap_iters: int = 3
    untangle_max_passes: int = 6
    untangle_min_det_margin: float = 0.03

    # --- Stage 3: Fine multi-hop & equiareal Sobolev polish ---
    fine_k_ring: int = 5
    stage3_ring_weight: float = 15.0
    stage3_stiff_beta: float = 2.5
    stage3_arap_weight: float = 0.08
    stage3_area_weight: float = 0.22
    stage3_symdir_weight: float = 0.04
    stage3_iters: int = 30
    lbfgs_memory: int = 8
    stage3_local_step_smoothing: bool = True

    # --- Convergence tolerances, diagnostics & post-processing ---
    smacof_tol: float = 1e-6
    lbfgs_gtol: float = 1e-6
    lbfgs_ftol: float = 1e-7
    record_history: bool = False
    strict_topology: bool = True
    align_orientation: bool = True
    distance_optimal_scale: bool = True

    def validate(self) -> None:
        """Validate RIGA hyperparameters against domain constraints.

        Raises
        ------
        ValueError
            If ``coarse_k_ring < 1``, ``fine_k_ring < 1``,
            ``lbfgs_memory < 0``, or ``untangle_min_det_margin < 0.0``.
        """
        if int(self.coarse_k_ring) < 1:
            raise ValueError(f"coarse_k_ring must be >= 1, got {self.coarse_k_ring!r}.")
        if int(self.fine_k_ring) < 1:
            raise ValueError(f"fine_k_ring must be >= 1, got {self.fine_k_ring!r}.")
        if int(self.lbfgs_memory) < 0:
            raise ValueError(f"lbfgs_memory must be >= 0, got {self.lbfgs_memory!r}.")
        if float(self.untangle_min_det_margin) < 0.0:
            raise ValueError(
                "untangle_min_det_margin must be >= 0.0, "
                f"got {self.untangle_min_det_margin!r}."
            )

    def __post_init__(self) -> None:
        """Validate hyperparameters upon dataclass initialization."""
        self.validate()

    @classmethod
    def _presets(cls) -> dict[str, Callable[[], RigaConfig]]:
        """Return mapping of preset names to zero-argument config factories."""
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
    ) -> RigaConfig:
        """Return a tuned interactive RIGA configuration for the active mesh size.

        Scales the coarse scaffold budget and iteration counts for meshes with
        at least ``12000`` vertices, and increases ``stage3_iters`` when
        warm-starting so refinement uses the budget saved by skipping Stages 1
        and 2.

        Parameters
        ----------
        n_vertices : int, default=16000
            Number of vertices in the active surface patch.
        warm_start : bool, default=False
            Whether the solve will start from an existing 2D embedding rather
            than running a cold Tutte + SMACOF initialization.

        Returns
        -------
        RigaConfig
            Interactive configuration tuned for low-latency GUI updates.
        """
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
