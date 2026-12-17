"""Configuration for the PyFlatten coarse-to-fine multigrid backend.

Defines :class:`CoarseToFineConfig`, :class:`PyflattenC2FConfig`, and default
fine-mesh schedule builders for the coarse-to-fine JAX flattening pipeline.
This module is strictly JAX-free so configuration loading, preset inspection,
and CLI argument resolution never trigger XLA/JAX initialization.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from ..pyflatten.config import (
    DistanceOptimalScaleConfig,
    FinalNegativeAreaRemovalConfig,
    KRingConfig,
    LineSearchConfig,
    PhaseConfig,
    PyflattenConfig,
)

_DEFAULT_C2F_EPOCH2_SCHEDULE: tuple[int, ...] = (32, 8)
_DEFAULT_C2F_EPOCH3_SCHEDULE: tuple[int, ...] = (16, 4, 1, 0)
_DEFAULT_C2F_FINAL_NAR_RATIOS: tuple[float, ...] = (1e-5, 1e-3, 1e-2, 1e-1)
_INTERACTIVE_C2F_EPOCH3_SCHEDULE: tuple[int, ...] = (8, 2, 0)
_INTERACTIVE_C2F_FINAL_NAR_RATIOS: tuple[float, ...] = (1e-3, 1e-2, 1e-1)


@dataclass
class CoarseToFineConfig:
    """Coarse-to-fine multigrid initialization parameters.

    Controls libigl quadric decimation of the fiducial surface patch, k-ring
    optimization on the coarse proxy mesh, and intrinsic graph-Voronoi plus
    Jacobi harmonic prolongation back onto the fine mesh.

    Attributes
    ----------
    target_faces : int, default=16000
        Target triangle count for quadric decimation (``igl.decimate``) of the
        3D fiducial patch (unit: triangles). When ``target_faces <= 0`` or the
        input mesh has at most ``1.5 * target_faces`` faces, coarse decimation is
        skipped in favor of single-scale initialization.
    coarse_k_ring : int, default=3
        Topological k-ring hop radius used to build geodesic distance springs
        on the decimated coarse mesh (unit: hops).
    coarse_n_neighbors_per_ring : int or None, default=6
        Maximum angularly sampled neighbors retained per topological ring on
        the coarse mesh, or ``None`` to keep all k-ring neighbors without angular
        subsampling (unit: neighbors per ring).
    coarse_n_coarse_steps : int, default=7
        Number of trial step sizes evaluated per iteration in the vectorized
        quadratic line search on the coarse mesh (unit: steps).
    coarse_max_smooth : int, default=64
        Initial gradient-smoothing average count on the coarse mesh, divided by
        4 per level down to ``0`` across all three coarse epochs, and used to
        cap ``base_averages`` at ``min(8, coarse_max_smooth)`` for coarse final
        negative-area removal (unit: smoothing iterations).
    coarse_iters_per_level : int, default=25
        Maximum gradient-descent iterations per smoothing level during the
        final coarse optimization epoch (``epoch_3``). Earlier coarse epochs
        (``epoch_1`` and ``epoch_2``) run 20 iterations per level
        (unit: iterations).
    prolongation_jacobi_iters : int, default=30
        Number of unweighted graph-Laplacian Jacobi smoothing iterations run
        after intrinsic graph-Voronoi nearest-anchor seeding when lifting the
        coarse UV layout to the fine mesh. When greater than 4, the final 4
        iterations gently relax anchor vertices (unit: iterations).

    Notes
    -----
    Because the coarse solve already unfolds global sulcal and gyral folds at
    low resolution, fine-mesh optimization skips ``epoch_1`` unless coarse
    decimation falls back to single-scale initialization (e.g., on small or
    non-disk decimated meshes).
    """

    target_faces: int = 16000
    coarse_k_ring: int = 3
    coarse_n_neighbors_per_ring: int | None = 6
    coarse_n_coarse_steps: int = 7
    coarse_max_smooth: int = 64
    coarse_iters_per_level: int = 25
    prolongation_jacobi_iters: int = 30


def _default_c2f_phases() -> list[PhaseConfig]:
    """Build the default fine-mesh polish phases after coarse prolongation.

    Returns
    -------
    phases : list of PhaseConfig
        Two-epoch fine-mesh schedule comprising ``epoch_2`` (equal nonlinear
        area and distance weights ``l_nlarea=1.0, l_dist=1.0``, smoothing
        schedule ``[32, 8]``, ``15`` iterations per level) and ``epoch_3``
        (distance-focused ``l_nlarea=0.1, l_dist=1.0``, smoothing schedule
        ``[16, 4, 1, 0]``, ``30`` iterations per level).

    Notes
    -----
    ``epoch_1`` and high smoothing levels (``1024``, ``256``, ``64``) are
    omitted by default because coarse-to-fine initialization already resolves
    global folding prior to fine-mesh polishing.
    """
    return [
        PhaseConfig(
            name="epoch_2",
            l_nlarea=1.0,
            l_dist=1.0,
            smoothing_schedule=list(_DEFAULT_C2F_EPOCH2_SCHEDULE),
            iters_per_level=15,
        ),
        PhaseConfig(
            name="epoch_3",
            l_nlarea=0.1,
            l_dist=1.0,
            smoothing_schedule=list(_DEFAULT_C2F_EPOCH3_SCHEDULE),
            iters_per_level=30,
        ),
    ]


def _default_c2f_final_nar() -> FinalNegativeAreaRemovalConfig:
    """Build default final negative-area removal settings for C2F fine polish.

    Returns
    -------
    final_nar : FinalNegativeAreaRemovalConfig
        Enabled negative-area removal configuration with ``base_averages=16``,
        distance-weight ratio schedule ``[1e-5, 1e-3, 1e-2, 1e-1]``,
        ``iters_per_level=20``, and ``min_area_pct=0.0``.
    """
    return FinalNegativeAreaRemovalConfig(
        enabled=True,
        base_averages=16,
        l_dist_ratios=list(_DEFAULT_C2F_FINAL_NAR_RATIOS),
        iters_per_level=20,
        min_area_pct=0.0,
    )


@dataclass
class PyflattenC2FConfig(PyflattenConfig):
    """Typed configuration for the PyFlatten coarse-to-fine JAX backend.

    Extends :class:`~autoflatten.backend.pyflatten.config.PyflattenConfig` with
    coarse-to-fine multigrid initialization settings and a streamlined
    fine-mesh polishing schedule.

    Attributes
    ----------
    coarse : CoarseToFineConfig
        Coarse-to-fine decimation, coarse optimization, and intrinsic
        prolongation hyperparameters (default: ``CoarseToFineConfig()``).
    final_negative_area_removal : FinalNegativeAreaRemovalConfig
        Final negative-area removal phase applied on the fine mesh after the
        main optimization epochs (default: ``enabled=True``,
        ``base_averages=16``, ``l_dist_ratios=[1e-5, 1e-3, 1e-2, 1e-1]``,
        ``iters_per_level=20``, ``min_area_pct=0.0``).
    phases : list of PhaseConfig
        Fine-mesh optimization phase schedule run after coarse prolongation
        (default: ``epoch_2`` with ``smoothing_schedule=[32, 8]`` and
        ``epoch_3`` with ``smoothing_schedule=[16, 4, 1, 0]``).

    Notes
    -----
    All remaining fine-mesh optimization, geodesic k-ring, distance scaling,
    and runtime fields (such as ``kring``, ``convergence``, ``line_search``,
    ``negative_area_removal``, ``spring_smoothing``,
    ``distance_optimal_scale``, ``print_every``, ``strict_topology``,
    ``initial_scale``, ``align_orientation``, ``init_method``,
    ``boundary_degree_balance``, ``metric_length_power``,
    ``stretch_stiffening``, ``cache_distances``, ``tqdm_position``, ``n_jobs``,
    ``verbose``, ``overwrite``, ``save_metrics``, ``snapshot_path``, and
    ``snapshot_every``) are inherited from
    :class:`~autoflatten.backend.pyflatten.config.PyflattenConfig` and
    :class:`~autoflatten.backend.base.BackendConfig`.

    Named presets supported via :meth:`from_preset`:

    - ``"default"``: High-accuracy schedule using ``coarse.target_faces=16000``,
      fine ``kring=(k_ring=7, n_neighbors_per_ring=12)``,
      ``line_search.n_coarse_steps=15``, ``distance_optimal_scale.n_sources=200``,
      both ``epoch_2`` and ``epoch_3`` fine phases, and ``base_averages=16``
      final negative-area removal (``iters_per_level=20``).
    - ``"fast"``: Keeps default coarse settings (``target_faces=16000``) while
      reducing fine angular sampling (``kring.n_neighbors_per_ring=6``), line
      search steps (``n_coarse_steps=7``), distance-scale sources
      (``n_sources=80``), fine phases to ``epoch_3`` only
      (``smoothing_schedule=[16, 4, 1, 0]``, ``iters_per_level=20``), and
      final negative-area removal iterations (``iters_per_level=15``).
    - ``"interactive"``: Low-latency preset for GUI/interactive exploration
      using ``coarse.target_faces=4000``, ``coarse_max_smooth=32``,
      ``coarse_iters_per_level=15``, ``prolongation_jacobi_iters=20``,
      ``kring=(k_ring=4, n_neighbors_per_ring=6)``, ``n_coarse_steps=7``,
      ``n_sources=60``, ``epoch_3`` only (``[8, 2, 0]``,
      ``iters_per_level=12``), compact final negative-area removal
      (``base_averages=8``, ``l_dist_ratios=[1e-3, 1e-2, 1e-1]``,
      ``iters_per_level=12``), ``align_orientation=False``, and
      ``verbose=False``.
    """

    coarse: CoarseToFineConfig = field(default_factory=CoarseToFineConfig)
    final_negative_area_removal: FinalNegativeAreaRemovalConfig = field(
        default_factory=_default_c2f_final_nar
    )
    phases: list[PhaseConfig] = field(default_factory=_default_c2f_phases)

    @classmethod
    def _presets(cls) -> dict[str, Callable[[], PyflattenC2FConfig]]:
        """Return named preset factories for ``PyflattenC2FConfig``.

        Returns
        -------
        presets : dict of {str: callable}
            Mapping from normalized preset name (``"default"``, ``"fast"``,
            ``"interactive"``) to zero-argument factory callables returning
            configured :class:`PyflattenC2FConfig` instances.
        """
        return {
            "default": cls,
            "fast": lambda: cls(
                kring=KRingConfig(k_ring=7, n_neighbors_per_ring=6),
                line_search=LineSearchConfig(n_coarse_steps=7),
                final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                    enabled=True,
                    base_averages=16,
                    l_dist_ratios=list(_DEFAULT_C2F_FINAL_NAR_RATIOS),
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
                        smoothing_schedule=list(_DEFAULT_C2F_EPOCH3_SCHEDULE),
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
                    l_dist_ratios=list(_INTERACTIVE_C2F_FINAL_NAR_RATIOS),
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
                        smoothing_schedule=list(_INTERACTIVE_C2F_EPOCH3_SCHEDULE),
                        iters_per_level=12,
                    )
                ],
                align_orientation=False,
                verbose=False,
            ),
        }


__all__ = [
    "CoarseToFineConfig",
    "PyflattenC2FConfig",
    "_default_c2f_final_nar",
    "_default_c2f_phases",
]
