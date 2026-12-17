"""Configuration dataclasses and presets for the PyFlatten backend.

Provides JAX-free typed configuration containers, FreeSurfer-matched default
schedules, parameter presets, and cache filename helpers for the single-scale
PyFlatten optimizer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..base import BackendConfig

_DEFAULT_SMOOTHING_SCHEDULE: tuple[int, ...] = (1024, 256, 64, 16, 4, 1, 0)
_DEFAULT_NAR_LDIST_RATIOS: tuple[float, ...] = (1e-6, 1e-5, 1e-3, 1e-2, 1e-1)
_INTERACTIVE_SMOOTHING_SCHEDULE: tuple[int, ...] = (64, 16, 4, 1, 0)
_INTERACTIVE_NAR_LDIST_RATIOS: tuple[float, ...] = (1e-3, 1e-2, 1e-1)


def _default_smoothing_schedule() -> list[int]:
    """Return a fresh copy of the default gradient-smoothing schedule.

    Returns
    -------
    list of int
        Jacobi smoothing iteration counts ``[1024, 256, 64, 16, 4, 1, 0]``.
    """
    return list(_DEFAULT_SMOOTHING_SCHEDULE)


def _default_nar_ldist_ratios() -> list[float]:
    """Return a fresh copy of the default NAR distance-weight schedule.

    Returns
    -------
    list of float
        Continuation weights ``[1e-6, 1e-5, 1e-3, 1e-2, 1e-1]`` for ``l_dist``.
    """
    return list(_DEFAULT_NAR_LDIST_RATIOS)


@dataclass
class KRingConfig:
    """Configuration for k-ring geodesic neighborhood distance constraints.

    Attributes
    ----------
    k_ring : int, default=7
        Topological edge-hop depth around each vertex used to collect target
        geodesic distance constraints (unit: mesh edge hops). FreeSurfer
        counterpart: neighborhood size in ``mris_flatten -distances`` /
        ``MRISsampleDistances`` (PyFlatten replaces random far sampling with
        dense local k-ring neighborhoods).
    n_neighbors_per_ring : int or None, default=12
        Maximum number of angularly sampled neighbors retained at each ring
        level after tangent-plane projection (unit: vertices per ring). If
        ``None``, every neighbor within ``k_ring`` hops is kept. FreeSurfer
        counterpart: angular sample count per ring in ``MRISsampleDistances``
        (FreeSurfer defaults to 8 samples per ring).

    Notes
    -----
    Reducing ``k_ring`` or ``n_neighbors_per_ring`` lowers memory usage and
    speeds up both k-ring distance computation and each JAX gradient step.
    """

    k_ring: int = 7
    n_neighbors_per_ring: int | None = 12


@dataclass
class ConvergenceConfig:
    """FreeSurfer-style relative-energy convergence criteria.

    Attributes
    ----------
    base_tol : float, default=0.2
        Base relative energy-change threshold before per-level smoothing
        scaling ``scaled_tol = base_tol * sqrt((n_avg + 1) / 1024)`` (unit:
        percent). Level optimization terminates when
        ``100 * (old_sse - energy) / energy < scaled_tol``. FreeSurfer
        counterpart: ``parms->tol`` in ``mris_flatten`` / ``mrisurf.c``.
    max_small : int, default=50000
        Maximum consecutive small-improvement iterations
        (``rel_change < scaled_tol / 100``) permitted within a smoothing level
        before stopping (unit: iterations). FreeSurfer counterpart:
        ``MAX_SMALL`` in ``mrisurf.c``.
    total_small : int, default=15000
        Cumulative small-step budget across smoothing levels within a phase;
        increments by ``1.0`` on small steps and decays by ``0.25`` (clamped at
        ``0.0``) on larger improvements (unit: weighted step count). FreeSurfer
        counterpart: ``TOTAL_SMALL`` / ``parms->total_small`` in ``mrisurf.c``.

    Notes
    -----
    These criteria mirror the termination logic in FreeSurfer's
    ``MRISintegrate`` / ``mrisIntegrateEpoch`` loop.
    """

    base_tol: float = 0.2
    max_small: int = 50000
    total_small: int = 15000


@dataclass
class LineSearchConfig:
    """Parameters for vectorized ray line search with quadratic refinement.

    Attributes
    ----------
    n_coarse_steps : int, default=15
        Number of log-spaced candidate step sizes evaluated along the
        normalized smoothed gradient direction before 3-point quadratic
        interpolation (unit: ray evaluation points). FreeSurfer counterpart:
        coarse bracketing evaluations in ``mrisLineMinimize`` (``mrisurf.c``).
    max_mm : float, default=1000.0
        Maximum single-coordinate vertex displacement allowed in one line-search
        step, setting ``max_dt = max_mm / max(|d|)`` (unit: millimeters in
        2D flatmap coordinates). FreeSurfer counterpart: ``MAX_MM`` in
        ``mrisLineMinimize`` (``mrisurf.c``).
    min_mm : float, default=0.001
        Minimum mean-coordinate displacement defining the lower end of the
        log-spaced step bracket via
        ``min_dt = min(min_mm / mean(|d|), max_dt / 1000)`` (unit: millimeters
        in 2D flatmap coordinates). FreeSurfer counterpart: ``MIN_MM`` in
        ``mrisLineMinimize`` (``mrisurf.c``).

    Notes
    -----
    The vectorized ray search evaluates all ``n_coarse_steps`` candidates in
    a single XLA pass and refines around the best coarse step with an exact
    3-point quadratic minimum fit.
    """

    n_coarse_steps: int = 15
    max_mm: float = 1000.0
    min_mm: float = 0.001


@dataclass
class PhaseConfig:
    """Configuration for a single multi-scale gradient-smoothing phase.

    Attributes
    ----------
    name : str
        Identifier for the optimization phase (for example ``"epoch_1"``),
        used in console logs, snapshot metadata, and dotted overrides (unit:
        string identifier, required). FreeSurfer counterpart: optimization epoch
        name in ``mris_flatten``.
    l_nlarea : float, default=1.0
        Weight applied to the FreeSurfer v6.0.0 log-softplus nonlinear area
        energy term ``J_a`` that penalizes flipped triangles (unit:
        dimensionless weight). FreeSurfer counterpart: ``parms->l_nlarea`` in
        ``mris_flatten`` / ``mrisurf.c``.
    l_dist : float, default=1.0
        Weight applied to the k-ring geodesic distance energy term ``J_d``
        after dividing its gradient by the average neighbor count (unit:
        dimensionless weight). FreeSurfer counterpart: ``parms->l_dist`` in
        ``mris_flatten`` / ``mrisurf.c``.
    smoothing_schedule : list of int, default=[1024, 256, 64, 16, 4, 1, 0]
        Ordered sequence of Jacobi gradient-smoothing iteration counts
        ``n_avg`` traversed from coarsest to finest; ``0`` applies the raw
        unsmoothed gradient (unit: smoothing iterations per step). FreeSurfer
        counterpart: ``parms->n_averages`` divide-by-4 schedule in
        ``MRISaverageGradients`` (``mrisurf.c``).
    iters_per_level : int, default=40
        Maximum number of line-search iterations executed at each smoothing
        level in ``smoothing_schedule`` (unit: iterations per level).
        FreeSurfer counterpart: ``parms->niterations`` in ``mris_flatten``.
    base_tol : float or None, default=None
        Optional phase-specific relative-energy tolerance overriding
        :attr:`ConvergenceConfig.base_tol` when provided (unit: percent).
        FreeSurfer counterpart: per-epoch ``parms->tol`` in ``mrisurf.c``.
    enabled : bool, default=True
        Whether this phase executes during optimization (unit: boolean flag).
        FreeSurfer counterpart: conditional epoch execution in ``mris_flatten``.

    Notes
    -----
    Default phases anneal from area-dominated unfolding (``l_dist=0.1``,
    ``l_nlarea=1.0``) to balanced refinement and finally distance-dominated
    metric polishing (``l_nlarea=0.1``, ``l_dist=1.0``).
    """

    name: str
    l_nlarea: float = 1.0
    l_dist: float = 1.0
    smoothing_schedule: list[int] = field(default_factory=_default_smoothing_schedule)
    iters_per_level: int = 40
    base_tol: float | None = None
    enabled: bool = True


@dataclass
class NegativeAreaRemovalConfig:
    """Configuration for the initial negative area removal (NAR) phase.

    Attributes
    ----------
    base_averages : int, default=1024
        Initial Jacobi gradient-smoothing count, expanded internally into a
        divide-by-4 schedule down to ``0`` (unit: smoothing iterations).
        FreeSurfer counterpart: ``parms->base_averages`` in
        ``mrisRemoveNegativeArea`` (``mrisurf.c``).
    min_area_pct : float, default=0.5
        Minimum percentage of flipped (negative-area) triangles required to
        execute NAR; if the initial flipped percentage is ``<= min_area_pct``,
        NAR is skipped (unit: percent of faces). FreeSurfer counterpart:
        ``min_area_pct`` threshold in ``mrisRemoveNegativeArea``
        (``mrisurf.c``).
    l_nlarea : float, default=1.0
        Fixed nonlinear area-energy weight held constant across all NAR passes
        (unit: dimensionless weight). FreeSurfer counterpart:
        ``parms->l_nlarea`` in ``mrisRemoveNegativeArea``.
    l_dist_ratios : list of float, default=[1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
        Sequence of metric-distance weights ``l_dist`` swept across NAR passes;
        matching FreeSurfer, every ratio in the list runs without early exit
        (unit: dimensionless weights). FreeSurfer counterpart: ``l_dist``
        continuation schedule in ``mrisRemoveNegativeArea`` (``mrisurf.c``).
    iters_per_level : int, default=30
        Maximum iterations executed per smoothing level in each ``l_dist`` pass
        (unit: iterations per level). FreeSurfer counterpart:
        ``parms->niterations`` in ``mrisRemoveNegativeArea``.
    base_tol : float, default=0.5
        Base relative-energy convergence tolerance scaled at each smoothing
        level (unit: percent). FreeSurfer counterpart: ``parms->tol`` in
        ``mrisRemoveNegativeArea``.
    enabled : bool, default=False
        Whether to run initial NAR before the main optimization phases (unit:
        boolean flag). Disabled by default because the default ``"tutte"``
        initialization starts with zero flipped triangles; enabled in the
        ``"legacy_freesurfer"`` preset. FreeSurfer counterpart: initial
        ``mrisRemoveNegativeArea`` call in ``mris_flatten``.
    scale_area : bool, default=False
        If ``True``, rescale UV coordinates after each single-step NAR
        iteration by ``sqrt(orig_area / (total_area + neg_area))`` to maintain
        the 3D patch area (unit: boolean flag). FreeSurfer counterpart:
        commented-out area-preserving rescaling in ``mrisurf.c:6260-6264``.

    Notes
    -----
    Initial NAR is intended for projections that start with large folded
    regions (such as FreeSurfer's normal-axis projection).
    """

    base_averages: int = 1024
    min_area_pct: float = 0.5
    l_nlarea: float = 1.0
    l_dist_ratios: list[float] = field(default_factory=_default_nar_ldist_ratios)
    iters_per_level: int = 30
    base_tol: float = 0.5
    enabled: bool = False
    scale_area: bool = False


@dataclass
class SpringSmoothingConfig:
    """Configuration for final Laplacian spring-smoothing regularization.

    Attributes
    ----------
    n_iterations : int, default=5
        Number of explicit centroid-pull smoothing iterations applied after
        final NAR to regularize triangle shapes (unit: iterations). FreeSurfer
        counterpart: ``niterations`` in FreeSurfer's final spring-smoothing pass
        (``mrisurf.c:7904-7928``, ``22059``).
    dt : float, default=0.5
        Step multiplier applied to the displacement vector toward each
        vertex's 1-ring centroid, with implicit ``l_spring = 1.0`` (unit:
        dimensionless step size). FreeSurfer counterpart: ``parms->dt`` in
        ``mrisComputeSpringTerm`` (``mrisurf.c``).
    max_step_mm : float, default=1.0
        Maximum Euclidean per-vertex displacement permitted in a single
        spring-smoothing iteration (unit: millimeters in 2D flatmap
        coordinates). FreeSurfer counterpart: ``MAX_MOMENTUM_MM`` in
        ``mrisurf.c``.
    enabled : bool, default=True
        Whether to run final spring smoothing (unit: boolean flag). FreeSurfer
        counterpart: final spring smoothing pass in ``mris_flatten``.

    Notes
    -----
    Following FreeSurfer's ``if (v->border && !v->neg) continue;`` rule, healthy
    boundary vertices are kept fixed while boundary vertices adjacent to
    flipped triangles remain free to unfold.
    """

    n_iterations: int = 5
    dt: float = 0.5
    max_step_mm: float = 1.0
    enabled: bool = True


@dataclass
class FinalNegativeAreaRemovalConfig:
    """Configuration for the post-epoch final negative area removal step.

    Attributes
    ----------
    enabled : bool, default=True
        Whether to execute the final NAR cleanup pass after the main phases
        (unit: boolean flag). FreeSurfer counterpart: step 3
        ``mrisRemoveNegativeArea`` pass in ``mris_flatten``.
    base_averages : int, default=32
        Starting Jacobi smoothing iterations expanded via divide-by-4 down to
        ``0``; capped lower than initial NAR to preserve the converged global
        layout (unit: smoothing iterations). FreeSurfer counterpart: capped
        ``base_averages`` in final ``mrisRemoveNegativeArea``.
    l_nlarea : float, default=1.0
        Weight on the nonlinear area energy ``J_a`` across final NAR passes
        (unit: dimensionless weight). FreeSurfer counterpart:
        ``parms->l_nlarea`` in final ``mrisRemoveNegativeArea``.
    l_dist_ratios : list of float, default=[1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
        Sequence of metric-distance weights ``l_dist`` swept across final NAR
        passes (unit: dimensionless weights). FreeSurfer counterpart:
        ``l_dist`` schedule in final ``mrisRemoveNegativeArea``.
    base_tol : float, default=0.01
        Tighter relative-energy convergence tolerance for fine final unfolding
        (unit: percent). FreeSurfer counterpart: ``parms->tol`` in final
        ``mrisRemoveNegativeArea``.
    iters_per_level : int, default=30
        Maximum iterations per smoothing level within each final NAR pass
        (unit: iterations per level). FreeSurfer counterpart:
        ``parms->niterations`` in final ``mrisRemoveNegativeArea``.
    min_area_pct : float or None, default=None
        Optional flipped-triangle skip threshold; when ``None``, falls back to
        :attr:`NegativeAreaRemovalConfig.min_area_pct` (unit: percent of
        faces). FreeSurfer counterpart: ``min_area_pct`` in final
        ``mrisRemoveNegativeArea``.

    Notes
    -----
    When ``stretch_stiffening > 0`` and ``l_dist_ratios[-1] >= 0.05`` leave
    more than 5 flipped triangles, the solver runs an extra short unflip polish
    pass with ``l_dist_ratios=[1e-5, 1e-3, 1e-2]``.
    """

    enabled: bool = True
    base_averages: int = 32
    l_nlarea: float = 1.0
    l_dist_ratios: list[float] = field(default_factory=_default_nar_ldist_ratios)
    base_tol: float = 0.01
    iters_per_level: int = 30
    min_area_pct: float | None = None


@dataclass
class DistanceOptimalScaleConfig:
    """Configuration for post-optimization heat-geodesic global rescaling.

    Attributes
    ----------
    enabled : bool, default=True
        Whether to rescale the final flatmap around its centroid by the single
        global scale factor ``s*`` minimizing ``mean(|s * d_2d - d_geo| /
        d_geo)`` over true 3D heat-geodesic distances (unit: boolean flag).
        FreeSurfer counterpart: none (PyFlatten extension; area-matched maps
        typically underestimate geodesic distances by ~6%).
    n_sources : int, default=200
        Number of vertices sampled across the surface for heat-geodesic solves
        (unit: source vertices). FreeSurfer counterpart: none (PyFlatten
        extension).
    seed : int, default=0
        Random seed used by ``numpy.random.default_rng`` for deterministic
        source-vertex selection (unit: integer seed). FreeSurfer counterpart:
        none (PyFlatten extension).

    Notes
    -----
    If the heat-geodesic scale solve fails or returns a non-positive/non-finite
    scale, the solver falls back to leaving the coordinates unscaled.
    """

    enabled: bool = True
    n_sources: int = 200
    seed: int = 0


def _default_phases() -> list[PhaseConfig]:
    """Return the default three-epoch optimization phase schedule.

    Returns
    -------
    list of PhaseConfig
        Fresh copies of ``epoch_1`` (``l_nlarea=1.0, l_dist=0.1``),
        ``epoch_2`` (``l_nlarea=1.0, l_dist=1.0``), and ``epoch_3``
        (``l_nlarea=0.1, l_dist=1.0``), each using a fresh copy of
        ``_DEFAULT_SMOOTHING_SCHEDULE`` and ``iters_per_level=40``.

    Notes
    -----
    Matches FreeSurfer's three-epoch ``mris_flatten`` schedule transitioning
    from area-dominated unfolding to metric distance refinement.
    """
    return [
        PhaseConfig(
            name="epoch_1",
            l_nlarea=1.0,
            l_dist=0.1,
            smoothing_schedule=_default_smoothing_schedule(),
            iters_per_level=40,
        ),
        PhaseConfig(
            name="epoch_2",
            l_nlarea=1.0,
            l_dist=1.0,
            smoothing_schedule=_default_smoothing_schedule(),
            iters_per_level=40,
        ),
        PhaseConfig(
            name="epoch_3",
            l_nlarea=0.1,
            l_dist=1.0,
            smoothing_schedule=_default_smoothing_schedule(),
            iters_per_level=40,
        ),
    ]


def _interactive_phases() -> list[PhaseConfig]:
    """Return reduced optimization phases for the ``"interactive"`` preset.

    Returns
    -------
    list of PhaseConfig
        Three epochs using ``_INTERACTIVE_SMOOTHING_SCHEDULE`` and shorter
        per-level iteration budgets (20, 20, and 25 iterations).
    """
    return [
        PhaseConfig(
            name="epoch_1",
            l_nlarea=1.0,
            l_dist=0.1,
            smoothing_schedule=list(_INTERACTIVE_SMOOTHING_SCHEDULE),
            iters_per_level=20,
        ),
        PhaseConfig(
            name="epoch_2",
            l_nlarea=1.0,
            l_dist=1.0,
            smoothing_schedule=list(_INTERACTIVE_SMOOTHING_SCHEDULE),
            iters_per_level=20,
        ),
        PhaseConfig(
            name="epoch_3",
            l_nlarea=0.1,
            l_dist=1.0,
            smoothing_schedule=list(_INTERACTIVE_SMOOTHING_SCHEDULE),
            iters_per_level=25,
        ),
    ]


@dataclass
class PyflattenConfig(BackendConfig):
    """Typed configuration for the single-scale PyFlatten JAX backend.

    Attributes
    ----------
    kring : KRingConfig, default=KRingConfig()
        K-ring geodesic neighborhood depth and angular sampling configuration.
        FreeSurfer counterpart: ``-distances`` neighborhood settings.
    convergence : ConvergenceConfig, default=ConvergenceConfig()
        FreeSurfer-style relative-energy convergence criteria shared across
        phases. FreeSurfer counterpart: ``parms->tol``, ``MAX_SMALL``, and
        ``TOTAL_SMALL``.
    line_search : LineSearchConfig, default=LineSearchConfig()
        Vectorized ray search and step-bound settings. FreeSurfer counterpart:
        ``mrisLineMinimize`` parameters.
    negative_area_removal : NegativeAreaRemovalConfig
        Initial negative area removal settings (disabled by default for
        flip-free ``"tutte"`` initialization). Default is
        ``NegativeAreaRemovalConfig()``. FreeSurfer counterpart: initial
        ``mrisRemoveNegativeArea`` pass.
    final_negative_area_removal : FinalNegativeAreaRemovalConfig
        Post-epoch final negative area removal settings. Default is
        ``FinalNegativeAreaRemovalConfig()``. FreeSurfer counterpart: step 3
        ``mrisRemoveNegativeArea`` pass.
    spring_smoothing : SpringSmoothingConfig, default=SpringSmoothingConfig()
        Final explicit Laplacian spring-smoothing settings. FreeSurfer
        counterpart: final ``mrisComputeSpringTerm`` pass.
    distance_optimal_scale : DistanceOptimalScaleConfig
        Post-optimization heat-geodesic global rescaling settings. Default is
        ``DistanceOptimalScaleConfig()``. FreeSurfer counterpart: none
        (PyFlatten extension).
    phases : list of PhaseConfig, default=_default_phases()
        Ordered main optimization phases (defaults to FreeSurfer's 3 epochs).
        FreeSurfer counterpart: main ``mris_flatten`` integration epochs.
    print_every : int, default=100
        Iteration stride for printing progress table rows when ``verbose=True``;
        ``0`` prints only the first step per level, and ``1`` forces single-step
        execution (unit: iterations). FreeSurfer counterpart: console logging
        interval in ``mrisurf.c``.
    strict_topology : bool, default=True
        If ``True``, raise ``TopologyError`` when Euler characteristic != 1 or
        boundary loop count != 1; if ``False``, print a warning and continue
        (unit: boolean flag). FreeSurfer counterpart: disk-topology check.
    initial_scale : float, default=3.0
        Uniform expansion factor applied around the 2D centroid after
        ``freesurfer_projection`` when ``init_method="freesurfer"``; ignored by
        ``"tutte"`` and ``"lscm"``, which match the 3D patch area directly
        (unit: dimensionless scale factor). FreeSurfer counterpart: initial
        normal-projection scale factor in ``mris_flatten``.
    align_orientation : bool, default=True
        If ``True``, orthogonally align the final flatmap via Procrustes SVD to
        match FreeSurfer's average-normal projection orientation (unit: boolean
        flag). FreeSurfer counterpart: orientation inherited from normal-axis
        projection.
    init_method : str, default="tutte"
        Initial 2D parameterization method before optimization: ``"tutte"``
        (flip-free circle-boundary harmonic embedding), ``"lscm"`` (Least
        Squares Conformal Maps), or ``"freesurfer"`` (legacy normal-axis
        projection scaled by ``initial_scale``) (unit: method identifier).
        FreeSurfer counterpart: ``"freesurfer"`` reproduces ``mris_flatten``;
        ``"tutte"`` and ``"lscm"`` are PyFlatten extensions.
    boundary_degree_balance : bool, default=True
        If ``True``, boost undirected metric edge weights for under-constrained
        vertices whose incident edge multiplicity falls below the mesh median
        by up to ``2.0x`` while preserving mean weight (unit: boolean flag).
        FreeSurfer counterpart: none (PyFlatten hotspot-suppression extension).
    metric_length_power : float, default=0.0
        Exponent ``p`` for static spring length weighting
        ``max(L_e, 0.25) ** (-p)`` with mean-weight normalization; ``0.0``
        disables length weighting (unit: dimensionless exponent). FreeSurfer
        counterpart: none (PyFlatten extension).
    stretch_stiffening : float, default=4.0
        One-sided quartic stretch-stiffening coefficient ``b >= 0`` multiplying
        ``(max(0, d_e - L_e) / max(L_e, 1e-3)) ** 2`` in ``J_d`` to suppress
        boundary stretch hotspots; ``0.0`` yields purely quadratic springs
        (unit: dimensionless factor). FreeSurfer counterpart: none (PyFlatten
        extension).
    cache_distances : bool, default=False
        If ``True``, cache computed k-ring geodesic distances in an ``.npz``
        file named by :func:`get_kring_cache_filename` next to ``output_path``
        (unit: boolean flag). FreeSurfer counterpart: none (PyFlatten
        extension).
    tqdm_position : int, default=0
        Vertical progress-bar line index passed to ``tqdm`` during non-Numba
        k-ring distance computation (unit: terminal row index). FreeSurfer
        counterpart: none.

    Notes
    -----
    Also inherits ``n_jobs``, ``verbose``, ``overwrite``, ``save_metrics``,
    ``snapshot_path``, and ``snapshot_every`` from
    :class:`~autoflatten.backend.base.BackendConfig`. Named presets available via
    :meth:`from_preset` are ``"default"``, ``"fast"``, ``"legacy_freesurfer"``,
    and ``"interactive"``.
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
    def _presets(cls) -> dict[str, Callable[[], PyflattenConfig]]:
        """Return mapping of preset name to zero-argument config factory.

        Returns
        -------
        dict of {str: callable}
            Factories for ``"default"``, ``"fast"``, ``"legacy_freesurfer"``,
            and ``"interactive"`` presets.
        """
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
                phases=_interactive_phases(),
                final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                    enabled=True,
                    base_averages=8,
                    l_dist_ratios=list(_INTERACTIVE_NAR_LDIST_RATIOS),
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
    """Generate the k-ring distance cache filename with parameters encoded.

    Parameters
    ----------
    output_path : str
        Base output flat-patch path used as the filename prefix.
    kring_config : KRingConfig
        K-ring configuration whose ``k_ring`` and ``n_neighbors_per_ring``
        values are encoded into the cache suffix.

    Returns
    -------
    str
        Cache path ``"{output_path}.kring_k{k}_nall.npz"`` when
        ``n_neighbors_per_ring`` is ``None``, or
        ``"{output_path}.kring_k{k}_n{n}.npz"`` otherwise.

    Notes
    -----
    Encoding the k-ring parameters into the filename prevents stale distance
    caches from being reused across incompatible neighborhood configurations.
    """
    if kring_config.n_neighbors_per_ring is None:
        suffix = f"kring_k{kring_config.k_ring}_nall.npz"
    else:
        suffix = (
            f"kring_k{kring_config.k_ring}_n{kring_config.n_neighbors_per_ring}.npz"
        )
    return f"{output_path}.{suffix}"


__all__ = [
    "ConvergenceConfig",
    "DistanceOptimalScaleConfig",
    "FinalNegativeAreaRemovalConfig",
    "KRingConfig",
    "LineSearchConfig",
    "NegativeAreaRemovalConfig",
    "PhaseConfig",
    "PyflattenConfig",
    "SpringSmoothingConfig",
    "_default_phases",
    "get_kring_cache_filename",
]
