"""Configuration dataclasses for surface flattening.

This module defines the configuration structures for the pyflatten algorithm.
"""

from dataclasses import dataclass, field
from typing import Optional
import json


@dataclass
class KRingConfig:
    """K-ring distance computation parameters.

    Attributes
    ----------
    k_ring : int
        Number of neighborhood rings (1 through k-hop neighbors).
    n_neighbors_per_ring : int or None
        Number of angular samples per ring.
        Use None to include all neighbors (no angular sampling).
    """

    k_ring: int = 7
    n_neighbors_per_ring: Optional[int] = 12


@dataclass
class ConvergenceConfig:
    """FreeSurfer-style convergence parameters.

    Based on FreeSurfer v6.0.0 mrisurf.c:117-118.

    Attributes
    ----------
    base_tol : float
        Base convergence tolerance (scaled by sqrt((n_avg+1)/1024)).
    max_small : int
        Max consecutive small steps before stopping at a level.
    total_small : int
        Max total small steps across all iterations.
    """

    base_tol: float = 0.2
    max_small: int = 50000
    total_small: int = 15000


@dataclass
class LineSearchConfig:
    """Vectorized line search parameters.

    Attributes
    ----------
    n_coarse_steps : int
        Number of log-spaced step sizes to evaluate.
    max_mm : float
        Maximum displacement in coordinate units.
    min_mm : float
        Minimum displacement in coordinate units.
    """

    n_coarse_steps: int = 15
    max_mm: float = 1000.0
    min_mm: float = 0.001


@dataclass
class PhaseConfig:
    """Configuration for a single optimization phase.

    Uses FreeSurfer-style direct energy weights (l_nlarea, l_dist) instead
    of a ratio. Reference: mrisurf.c mrisIntegrationEpoch().

    Attributes
    ----------
    name : str
        Human-readable phase name.
    l_nlarea : float
        Weight for nonlinear area energy (prevents flipped triangles).
    l_dist : float
        Weight for distance energy (preserves geodesic distances).
    smoothing_schedule : list of int
        List of gradient averaging counts.
    iters_per_level : int
        Maximum iterations per smoothing level.
    base_tol : float or None
        Override base tolerance for this phase (None = use global).
    enabled : bool
        Whether to run this phase.
    """

    name: str
    l_nlarea: float = 1.0
    l_dist: float = 1.0
    smoothing_schedule: list[int] = field(
        default_factory=lambda: [1024, 256, 64, 16, 4, 1, 0]
    )
    iters_per_level: int = 40  # FreeSurfer default (was 200)
    base_tol: Optional[float] = None
    enabled: bool = True


@dataclass
class NegativeAreaRemovalConfig:
    """Configuration for the negative area removal phase.

    Uses FreeSurfer-style fixed l_nlarea=1.0 with varying l_dist ratios.
    Reference: mrisurf.c:8338-8506 (mrisRemoveNegativeArea)

    FreeSurfer always runs through the ENTIRE l_dist_ratios schedule exactly once.
    The early stopping code in FreeSurfer is disabled (#if 0), so all ratio
    passes execute regardless of the current negative area percentage.

    Attributes
    ----------
    base_averages : int
        Starting smoothing level.
    min_area_pct : float
        Target percentage of flipped triangles. Only checked BEFORE starting
        NAR (to skip entirely if already below threshold). Once started,
        all ratio passes run to completion.
    l_nlarea : float
        Fixed nonlinear area weight.
    l_dist_ratios : list of float
        Sequence of distance weights to iterate through.
        FreeSurfer uses [1e-6, 1e-5, 1e-3, 1e-2, 1e-1].
        ALL ratios are always used (no truncation).
    iters_per_level : int
        Maximum iterations per smoothing level.
    base_tol : float
        Convergence tolerance for this phase.
    enabled : bool
        Whether to run negative area removal. Default False: the default flip-free
        (Tutte) init already starts with zero flipped triangles, so this initial NAR
        phase is moot. Set True only when using ``init_method="freesurfer"``, whose
        normal-axis projection does produce flipped triangles.
    scale_area : bool
        Whether to apply area-preserving scaling at each iteration.
        This maintains the original 3D surface area during optimization.
        FreeSurfer has this step commented out, so it's disabled by default.
    """

    base_averages: int = 1024  # FreeSurfer default
    min_area_pct: float = 0.5  # Only checked before starting, not during
    l_nlarea: float = 1.0  # Fixed area weight
    # All ratios are used in order (FreeSurfer runs all 5, no truncation)
    l_dist_ratios: list[float] = field(
        default_factory=lambda: [1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
    )
    iters_per_level: int = 30  # FreeSurfer default
    base_tol: float = 0.5
    enabled: bool = False
    scale_area: bool = False


@dataclass
class SpringSmoothingConfig:
    """Configuration for final spring smoothing phase.

    FreeSurfer-style Laplacian smoothing that regularizes triangle shapes,
    producing visually smoother flatmaps at the cost of slightly higher
    distance error.

    Reference: FreeSurfer mrisurf.c:7904-7928

    Attributes
    ----------
    n_iterations : int
        Number of smoothing iterations.
    dt : float
        Step size (l_spring coefficient).
    max_step_mm : float
        Maximum step size per vertex (FreeSurfer's MAX_MOMENTUM_MM).
    enabled : bool
        Whether to run final spring smoothing.
    """

    n_iterations: int = 5
    dt: float = 0.5
    max_step_mm: float = 1.0
    enabled: bool = True


@dataclass
class FinalNegativeAreaRemovalConfig:
    """Configuration for the final negative area removal step.

    This runs after the main optimization epochs with tighter tolerance
    and capped averaging to clean up any remaining flipped triangles.

    Reference: mrisurf.c:7886-7901

    Like the initial NAR, this runs through the full l_dist_ratios schedule.

    Attributes
    ----------
    enabled : bool
        Whether to run final negative area removal.
    base_averages : int
        Starting smoothing level (capped at 32 in FreeSurfer).
    l_nlarea : float
        Fixed nonlinear area weight.
    l_dist_ratios : list of float
        Sequence of distance weights to iterate through.
        Same as initial NAR: [1e-6, 1e-5, 1e-3, 1e-2, 1e-1].
    base_tol : float
        Convergence tolerance (tighter than initial NAR).
    iters_per_level : int
        Maximum iterations per smoothing level.
    min_area_pct : float or None
        Target negative area threshold below which final NAR is skipped. When None
        (default), inherits ``config.negative_area_removal.min_area_pct``.
    """

    enabled: bool = True
    base_averages: int = 32  # Capped at 32 in FreeSurfer
    l_nlarea: float = 1.0
    # Same ratio schedule as initial NAR
    l_dist_ratios: list[float] = field(
        default_factory=lambda: [1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
    )
    base_tol: float = 0.01  # Tighter than initial 0.5
    iters_per_level: int = 30
    min_area_pct: Optional[float] = None


@dataclass
class DistanceOptimalScaleConfig:
    """Configuration for the distance-optimal output scale.

    The flattening's area-matching final scale (``s = sqrt(orig_area/total_area)``) is a
    display convention, not part of the objective; it leaves the map ~6% too small versus
    true geodesic distances. When enabled (default), after optimization the output is
    rescaled by the single global scale that minimizes true-geodesic distance distortion,
    computed from a heat-method geodesic sample on the patch, so the saved flatmap is
    metrically faithful (surface and flat map are directly comparable). The optimum is tight
    across subjects (~1.06, std ~0.008) and reduces global distance distortion on every
    benchmark hemisphere.

    Attributes
    ----------
    enabled : bool
        Whether to apply the distance-optimal rescale (default: True).
    n_sources : int
        Number of heat-geodesic source vertices sampled (deterministic).
    seed : int
        RNG seed for source sampling (keeps the result deterministic).
    """

    enabled: bool = True
    n_sources: int = 200
    seed: int = 0


@dataclass
class CoarseToFineConfig:
    """Configuration for coarse-to-fine multigrid initialization.

    Decimates the cut patch mesh, runs a fast coarse-scale optimization, and
    intrinsically prolongs the converged layout onto the full-resolution
    patch before fine local refinement.

    Attributes
    ----------
    enabled : bool
        Whether to initialize via coarse-to-fine multigrid flattening.
    target_faces : int
        Target face count for the coarse proxy mesh.
    coarse_k_ring : int
        K-ring neighborhood size on the coarse proxy mesh.
    coarse_n_neighbors_per_ring : int or None
        Angular samples per ring on the coarse proxy mesh.
    coarse_n_coarse_steps : int
        Line-search step count on the coarse proxy mesh.
    coarse_max_smooth : int
        Maximum gradient averaging count on the coarse proxy mesh.
    coarse_iters_per_level : int
        Iterations per smoothing level for epoch_3 on the coarse proxy mesh.
    prolongation_jacobi_iters : int
        Number of intrinsic fine-graph Jacobi harmonic smoothing steps.
    """

    enabled: bool = False
    target_faces: int = 16000
    coarse_k_ring: int = 3
    coarse_n_neighbors_per_ring: Optional[int] = 6
    coarse_n_coarse_steps: int = 7
    coarse_max_smooth: int = 64
    coarse_iters_per_level: int = 25
    prolongation_jacobi_iters: int = 30


def _default_phases() -> list[PhaseConfig]:
    """Return default optimization phases matching FreeSurfer's 3 epochs.

    FreeSurfer uses three mrisIntegrationEpoch calls with:
    - Epoch 1: l_nlarea=1.0, l_dist=0.1 (area dominant)
    - Epoch 2: l_nlarea=1.0, l_dist=1.0 (balanced)
    - Epoch 3: l_nlarea=0.1, l_dist=1.0 (distance dominant)

    Reference: mrisurf.c:7805-7839, area_coefs=[1.0, 1.0, 0.1], dist_coefs=[0.1, 1.0, 1.0]
    """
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
class FlattenConfig:
    """Complete configuration for surface flattening.

    Attributes
    ----------
    kring : KRingConfig
        K-ring distance computation parameters.
    convergence : ConvergenceConfig
        Convergence parameters.
    line_search : LineSearchConfig
        Line search parameters.
    negative_area_removal : NegativeAreaRemovalConfig
        Negative area removal phase config.
    final_negative_area_removal : FinalNegativeAreaRemovalConfig
        Final negative area removal config (runs after main epochs).
    spring_smoothing : SpringSmoothingConfig
        Final spring smoothing phase config.
    distance_optimal_scale : DistanceOptimalScaleConfig
        Post-optimization distance-optimal global rescaling config.
    coarse_to_fine : CoarseToFineConfig
        Coarse-to-fine multigrid initialization config.
    phases : list of PhaseConfig
        List of optimization phase configurations.
    print_every : int
        Print progress every N iterations.
    verbose : bool
        Whether to print progress messages.
    strict_topology : bool
        If True, raise error for non-disk topology (chi != 1).
        If False, warn but continue (flattening will likely fail).
    initial_scale : float
        Scale factor applied after ``init_method="freesurfer"``.
    align_orientation : bool
        Whether to align final 2D map chirality/rotation to FreeSurfer projection.
    init_method : {"tutte", "lscm", "freesurfer"}
        Initial 2D projection used by ``SurfaceFlattener.initial_projection``.
        ``"tutte"`` (default) — harmonic map with the boundary pinned to a circle,
        guaranteed injective (flip-free) for disk topology.
        ``"lscm"`` — least-squares conformal map; lower angle distortion but not
        guaranteed flip-free.
        ``"freesurfer"`` — the legacy normal-axis projection. ``initial_scale``
        applies only to this method.
    boundary_degree_balance : bool
        Whether to boost under-constrained boundary/corner vertices' incident
        metric weight toward the interior median topological degree before
        optimization (default: True). Compensates for missing exterior angular
        sectors along patch borders under global ``1 / avg_neighbors`` scaling.
    metric_length_power : float
        Exponent ``p`` in static spring-length weighting ``L_e^{-p}`` (default:
        0.0, keeping ``L^0`` 7-ring fold averaging for a smooth, stripe-free
        interior; ``1.5``–``2.0`` switches to relative-strain weighting).
    stretch_stiffening : float
        One-sided quartic over-stretch stiffening coefficient ``b >= 0`` in
        ``w_e (d_e - L_e)^2 [1 + b * max(0, (d_e - L_e) / L_e)^2]`` (default:
        4.0; ``0.0`` disables stiffening). Suppresses extreme positive stretching
        at concave boundary hinges and the insula without penalizing interior
        compression.
    """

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
    coarse_to_fine: CoarseToFineConfig = field(default_factory=CoarseToFineConfig)
    phases: list[PhaseConfig] = field(default_factory=_default_phases)
    print_every: int = 100
    verbose: bool = True
    strict_topology: bool = True
    # Scale factor after initial 2D projection; applies only to init_method="freesurfer".
    initial_scale: float = 3.0
    # Align the final map to FreeSurfer's normal-projection orientation. Matters when a
    # flip-free init (Tutte/LSCM) is used, which otherwise leaves orientation arbitrary.
    align_orientation: bool = True
    # Initial 2D projection method; see the class docstring for the three choices.
    init_method: str = "tutte"
    # Hotspot suppression defaults (smooth interior L^0 + TopDeg + b=4.0).
    boundary_degree_balance: bool = True
    metric_length_power: float = 0.0
    stretch_stiffening: float = 4.0

    def to_dict(self) -> dict:
        """Convert config to dictionary for serialization."""
        return {
            "kring": {
                "k_ring": self.kring.k_ring,
                "n_neighbors_per_ring": self.kring.n_neighbors_per_ring,
            },
            "convergence": {
                "base_tol": self.convergence.base_tol,
                "max_small": self.convergence.max_small,
                "total_small": self.convergence.total_small,
            },
            "line_search": {
                "n_coarse_steps": self.line_search.n_coarse_steps,
                "max_mm": self.line_search.max_mm,
                "min_mm": self.line_search.min_mm,
            },
            "negative_area_removal": {
                "base_averages": self.negative_area_removal.base_averages,
                "min_area_pct": self.negative_area_removal.min_area_pct,
                "l_nlarea": self.negative_area_removal.l_nlarea,
                "l_dist_ratios": self.negative_area_removal.l_dist_ratios,
                "iters_per_level": self.negative_area_removal.iters_per_level,
                "base_tol": self.negative_area_removal.base_tol,
                "enabled": self.negative_area_removal.enabled,
                "scale_area": self.negative_area_removal.scale_area,
            },
            "final_negative_area_removal": {
                "enabled": self.final_negative_area_removal.enabled,
                "base_averages": self.final_negative_area_removal.base_averages,
                "l_nlarea": self.final_negative_area_removal.l_nlarea,
                "l_dist_ratios": self.final_negative_area_removal.l_dist_ratios,
                "base_tol": self.final_negative_area_removal.base_tol,
                "iters_per_level": self.final_negative_area_removal.iters_per_level,
                "min_area_pct": self.final_negative_area_removal.min_area_pct,
            },
            "spring_smoothing": {
                "n_iterations": self.spring_smoothing.n_iterations,
                "dt": self.spring_smoothing.dt,
                "max_step_mm": self.spring_smoothing.max_step_mm,
                "enabled": self.spring_smoothing.enabled,
            },
            "distance_optimal_scale": {
                "enabled": self.distance_optimal_scale.enabled,
                "n_sources": self.distance_optimal_scale.n_sources,
                "seed": self.distance_optimal_scale.seed,
            },
            "coarse_to_fine": {
                "enabled": self.coarse_to_fine.enabled,
                "target_faces": self.coarse_to_fine.target_faces,
                "coarse_k_ring": self.coarse_to_fine.coarse_k_ring,
                "coarse_n_neighbors_per_ring": (
                    self.coarse_to_fine.coarse_n_neighbors_per_ring
                ),
                "coarse_n_coarse_steps": self.coarse_to_fine.coarse_n_coarse_steps,
                "coarse_max_smooth": self.coarse_to_fine.coarse_max_smooth,
                "coarse_iters_per_level": self.coarse_to_fine.coarse_iters_per_level,
                "prolongation_jacobi_iters": (
                    self.coarse_to_fine.prolongation_jacobi_iters
                ),
            },
            "phases": [
                {
                    "name": p.name,
                    "l_nlarea": p.l_nlarea,
                    "l_dist": p.l_dist,
                    "smoothing_schedule": p.smoothing_schedule,
                    "iters_per_level": p.iters_per_level,
                    "base_tol": p.base_tol,
                    "enabled": p.enabled,
                }
                for p in self.phases
            ],
            "print_every": self.print_every,
            "verbose": self.verbose,
            "strict_topology": self.strict_topology,
            "initial_scale": self.initial_scale,
            "align_orientation": self.align_orientation,
            "init_method": self.init_method,
            "boundary_degree_balance": self.boundary_degree_balance,
            "metric_length_power": self.metric_length_power,
            "stretch_stiffening": self.stretch_stiffening,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize config to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_dict(cls, data: dict) -> "FlattenConfig":
        """Create config from dictionary."""
        kring = KRingConfig(**(data.get("kring") or {}))
        convergence = ConvergenceConfig(**(data.get("convergence") or {}))
        line_search = LineSearchConfig(**(data.get("line_search") or {}))
        negative_area_removal = NegativeAreaRemovalConfig(
            **(data.get("negative_area_removal") or {})
        )
        final_negative_area_removal = FinalNegativeAreaRemovalConfig(
            **(data.get("final_negative_area_removal") or {})
        )
        spring_smoothing = SpringSmoothingConfig(**(data.get("spring_smoothing") or {}))
        distance_optimal_scale = DistanceOptimalScaleConfig(
            **(data.get("distance_optimal_scale") or {})
        )
        coarse_to_fine = CoarseToFineConfig(**(data.get("coarse_to_fine") or {}))
        phases_data = data.get("phases")
        if phases_data is None:
            phases_data = _default_phases()
        phases = [
            p if isinstance(p, PhaseConfig) else PhaseConfig(**p) for p in phases_data
        ]
        print_every = data.get("print_every")
        return cls(
            kring=kring,
            convergence=convergence,
            line_search=line_search,
            negative_area_removal=negative_area_removal,
            final_negative_area_removal=final_negative_area_removal,
            spring_smoothing=spring_smoothing,
            distance_optimal_scale=distance_optimal_scale,
            coarse_to_fine=coarse_to_fine,
            phases=phases,
            print_every=100 if print_every is None else print_every,
            verbose=data.get("verbose", True),
            strict_topology=data.get("strict_topology", True),
            initial_scale=data.get("initial_scale", 3.0),
            align_orientation=data.get("align_orientation", True),
            init_method=data.get("init_method", "tutte"),
            boundary_degree_balance=data.get("boundary_degree_balance", True),
            metric_length_power=data.get("metric_length_power", 0.0),
            stretch_stiffening=data.get("stretch_stiffening", 4.0),
        )

    @classmethod
    def coarse_to_fine_default(cls, **kwargs) -> "FlattenConfig":
        """Quality-first coarse-to-fine preset preserving default 7-ring fidelity."""
        defaults = {
            "kring": KRingConfig(k_ring=7, n_neighbors_per_ring=12),
            "line_search": LineSearchConfig(n_coarse_steps=15),
            "final_negative_area_removal": FinalNegativeAreaRemovalConfig(
                enabled=True,
                base_averages=16,
                l_dist_ratios=[1e-5, 1e-3, 1e-2, 1e-1],
                iters_per_level=20,
                min_area_pct=0.0,
            ),
            "distance_optimal_scale": DistanceOptimalScaleConfig(
                enabled=True,
                n_sources=200,
                seed=0,
            ),
            "coarse_to_fine": CoarseToFineConfig(enabled=True),
            "phases": [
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
            ],
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def coarse_to_fine_fast(cls, **kwargs) -> "FlattenConfig":
        """Speed-first coarse-to-fine preset with 6 neighbors/ring and 7 line-search."""
        defaults = {
            "kring": KRingConfig(k_ring=7, n_neighbors_per_ring=6),
            "line_search": LineSearchConfig(n_coarse_steps=7),
            "final_negative_area_removal": FinalNegativeAreaRemovalConfig(
                enabled=True,
                base_averages=16,
                l_dist_ratios=[1e-5, 1e-3, 1e-2, 1e-1],
                iters_per_level=15,
                min_area_pct=0.0,
            ),
            "distance_optimal_scale": DistanceOptimalScaleConfig(
                enabled=True,
                n_sources=80,
                seed=0,
            ),
            "coarse_to_fine": CoarseToFineConfig(enabled=True),
            "phases": [
                PhaseConfig(
                    name="epoch_3",
                    l_nlarea=0.1,
                    l_dist=1.0,
                    smoothing_schedule=[16, 4, 1, 0],
                    iters_per_level=20,
                ),
            ],
        }
        defaults.update(kwargs)
        return cls(**defaults)

    @classmethod
    def from_json(cls, json_str: str) -> "FlattenConfig":
        """Create config from JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_json_file(cls, path: str) -> "FlattenConfig":
        """Load config from JSON file."""
        with open(path, "r") as f:
            return cls.from_json(f.read())


def get_kring_cache_filename(output_path: str, kring_config: KRingConfig) -> str:
    """Generate k-ring cache filename with parameters encoded.

    Parameters
    ----------
    output_path : str
        Path to output file (e.g., "output.patch.3d")
    kring_config : KRingConfig
        K-ring configuration

    Returns
    -------
    str
        Cache filename (e.g., "output.patch.3d.kring_k20_n20.npz")
    """
    if kring_config.n_neighbors_per_ring is None:
        suffix = f"kring_k{kring_config.k_ring}_nall.npz"
    else:
        suffix = (
            f"kring_k{kring_config.k_ring}_n{kring_config.n_neighbors_per_ring}.npz"
        )
    return f"{output_path}.{suffix}"
