"""Multi-level FreeSurfer smoothing phases and regularization for PyFlatten.

This module implements the outer optimization phase drivers for single-scale
FreeSurfer-style cortical surface flattening:

1. **Schedule and convergence utilities**: Geometric divide-by-4 gradient
   smoothing schedules (:func:`build_geometric_smoothing_schedule`),
   level-dependent tolerance scaling (:func:`compute_scaled_tolerance`), and
   small-step convergence tracking matching the fused XLA ``multi_step`` loop.
2. **Smoothed multi-level optimization** (:func:`run_smoothed_optimization`):
   Sweeps across decreasing Jacobi smoothing counts ``n_avg`` with fixed
   distance and area weights, dispatching either to fused ``lax.while_loop``
   multi-step execution or per-step execution when snapshots or every-step
   logging are active.
3. **Negative area removal** (:func:`remove_negative_area`): Sweeps over
   increasing ``l_dist`` continuation passes with optional FreeSurfer-style
   area-preserving scaling (:func:`_apply_area_preserving_scale`) to unfold
   flipped triangles.
4. **Final spring smoothing** (:func:`final_spring_smoothing`): Applies direct
   Laplacian centroid displacement to regularize triangle shapes while fixing
   healthy boundary vertices.

References
----------
Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
analysis II: Inflation, flattening, and a surface-based coordinate system.
NeuroImage, 9(2), 195-207. FreeSurfer ``mrisurf.c``.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from ...mesh import _emit_snapshot
from ..base import FlattenCancelledError
from ._optimizer import (
    _STOP_CONSECUTIVE_SMALL,
    _STOP_NONE,
    _STOP_REL_CHANGE,
    _STOP_TOTAL_SMALL,
    _STOP_ZERO_STEP,
    _TOTAL_SMALL_DECAY,
    _compute_distance_error_jit,
    _FusedOptimizerBundle,
    _get_optimizer_bundle,
    count_flipped_triangles,
)
from .config import NegativeAreaRemovalConfig, SpringSmoothingConfig
from .energy import (
    compute_2d_areas,
    compute_spring_displacement,
    get_vertices_with_negative_area,
)

__all__ = [
    "_apply_area_preserving_scale",
    "build_geometric_smoothing_schedule",
    "compute_scaled_tolerance",
    "final_spring_smoothing",
    "remove_negative_area",
    "run_smoothed_optimization",
]

_FREESURFER_BASE_AVERAGES_REF = 1024.0
_SCHEDULE_DIVISOR = 4
_TOL_PCT_SCALE = 100.0
_AREA_SCALE_EPS = 1e-8
_SPRING_STEP_NORM_EPS = 1e-12

_PHASE_BANNER_WIDTH = 85
_MAIN_TABLE_RULE_WIDTH = 100
_NAR_TABLE_RULE_WIDTH = 88


# =============================================================================
# Shared schedule, convergence, and logging helpers
# =============================================================================


def build_geometric_smoothing_schedule(
    base_averages: int, divisor: int = _SCHEDULE_DIVISOR
) -> list[int]:
    """Build a geometric divide-by-``divisor`` smoothing schedule ending at 0.

    Parameters
    ----------
    base_averages : int
        Initial number of Jacobi gradient-smoothing iterations at the coarsest
        schedule level (for example ``1024`` or ``32``). Values below ``1``
        produce ``[0]``.
    divisor : int, default=4
        Integer factor by which ``n_avg`` is floor-divided at each subsequent
        level until reaching ``0``. Must be greater than ``1``.

    Returns
    -------
    schedule : list of int
        Descending sequence of smoothing counts terminating with ``0`` (for
        example ``[1024, 256, 64, 16, 4, 1, 0]``).

    Raises
    ------
    ValueError
        If ``divisor <= 1``.

    Notes
    -----
    Mirrors FreeSurfer's geometric ``n_averages /= 4`` continuation schedule in
    ``mrisurf.c`` so coarse global layout settles before fine local metric
    polishing.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    if divisor <= 1:
        raise ValueError(f"divisor must be > 1, got {divisor}")
    schedule: list[int] = []
    n_avg = int(base_averages)
    while n_avg >= 1:
        schedule.append(n_avg)
        n_avg //= divisor
    schedule.append(0)
    return schedule


def compute_scaled_tolerance(base_tol: float, n_avg: int) -> float:
    """Scale FreeSurfer relative-energy convergence tolerance by smoothing level.

    Evaluates ``base_tol * sqrt((n_avg + 1.0) / 1024.0)`` so higher-smoothing
    coarse levels exit sooner while unsmoothed fine levels (``n_avg = 0``)
    converge under a tighter stopping criterion.

    Parameters
    ----------
    base_tol : float
        Nominal percentage convergence tolerance (for example ``0.2`` or
        ``0.5``).
    n_avg : int
        Current number of Jacobi gradient-smoothing iterations.

    Returns
    -------
    float
        Scaled percentage tolerance for the current smoothing level.

    Notes
    -----
    Matches FreeSurfer's ``sqrt((n_averages + 1) / 1024)`` tolerance scaling
    used in ``MRISintegrate`` / ``mrisurf.c``.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    return float(base_tol * np.sqrt((n_avg + 1.0) / _FREESURFER_BASE_AVERAGES_REF))


def _update_small_step_counters(
    old_sse: float | None,
    current_sse: float,
    scaled_tol: float,
    nsmall: int,
    total_small: float,
) -> tuple[float, int, float]:
    """Update consecutive and decayed cumulative small-step counters.

    Parameters
    ----------
    old_sse : float or None
        Objective energy from the previous iteration within the current level,
        or ``None`` on the first iteration.
    current_sse : float
        Objective energy after the current line-search step.
    scaled_tol : float
        Smoothing-level scaled percentage convergence tolerance.
    nsmall : int
        Current count of consecutive small-improvement iterations.
    total_small : float
        Current decayed accumulator of small-improvement iterations across
        levels or passes.

    Returns
    -------
    rel_change : float
        Relative energy reduction ``(old_sse - current_sse) / old_sse``, or
        ``0.0`` if ``old_sse`` is ``None`` or non-positive.
    nsmall : int
        Updated consecutive small-step count (incremented if
        ``rel_change < scaled_tol / 100.0``, reset to ``0`` otherwise).
    total_small : float
        Updated cumulative small-step count (incremented by ``1`` on small
        steps, decayed by ``0.25`` floored at ``0.0`` otherwise).

    Notes
    -----
    Mirrors the Host-side counterpart to ``_compute_convergence_state`` in
    ``_optimizer.py`` and FreeSurfer's small-step tracking in ``mrisurf.c``.
    """
    rel_change = 0.0
    if old_sse is not None and old_sse > 0:
        rel_change = (old_sse - current_sse) / old_sse

        # Divide scaled_tol by 100 to match FreeSurfer's percentage formula
        if rel_change < scaled_tol / _TOL_PCT_SCALE:
            nsmall += 1
            total_small += 1
        else:
            total_small = max(0.0, total_small - _TOTAL_SMALL_DECAY)
            nsmall = 0

    return rel_change, nsmall, total_small


def _check_single_step_convergence(
    old_sse: float | None,
    current_sse: float,
    alpha_val: float,
    scaled_tol: float,
    nsmall: int,
    max_small: int,
    total_small: float,
    total_small_limit: float,
) -> int:
    """Evaluate FreeSurfer stopping criteria for a single optimization step.

    Checks termination conditions in the exact priority order implemented by
    the fused XLA ``multi_step`` loop in :mod:`._optimizer`:

    1. Consecutive small steps exceeding ``max_small``.
    2. Accumulated decayed small steps exceeding ``total_small_limit``.
    3. Relative change ``100 * (old_sse - current_sse) / current_sse < scaled_tol``.
    4. Zero line-search step size (``alpha_val == 0``).

    Parameters
    ----------
    old_sse : float or None
        Objective energy from the previous step, or ``None`` on step 0.
    current_sse : float
        Objective energy after the current step.
    alpha_val : float
        Line-search step size selected on the current step.
    scaled_tol : float
        Smoothing-level scaled percentage tolerance.
    nsmall : int
        Updated count of consecutive small steps.
    max_small : int
        Maximum permitted consecutive small steps before stopping.
    total_small : float
        Updated decayed accumulator of small steps.
    total_small_limit : float
        Maximum permitted cumulative small-step count before stopping.

    Returns
    -------
    int
        Stop-reason code matching ``_STOP_*`` constants from :mod:`._optimizer`
        (``_STOP_NONE = 0`` if optimization should continue).
    """
    if nsmall > max_small:
        return _STOP_CONSECUTIVE_SMALL
    if total_small > total_small_limit:
        return _STOP_TOTAL_SMALL
    if (
        old_sse is not None
        and current_sse > 0
        and _TOL_PCT_SCALE * (old_sse - current_sse) / current_sse < scaled_tol
    ):
        return _STOP_REL_CHANGE
    if alpha_val == 0:
        return _STOP_ZERO_STEP
    return _STOP_NONE


def _print_convergence_reason(
    stop_reason: int,
    n_avg: int,
    nsmall: int,
    max_small: int,
    total_small: float,
    total_small_limit: float,
    scaled_tol: float,
) -> None:
    """Print the human-readable convergence reason for a smoothing level.

    Parameters
    ----------
    stop_reason : int
        Termination code from :data:`_STOP_CONSECUTIVE_SMALL`,
        :data:`_STOP_TOTAL_SMALL`, :data:`_STOP_REL_CHANGE`, or
        :data:`_STOP_ZERO_STEP`.
    n_avg : int
        Active Jacobi smoothing iteration count for the terminating level.
    nsmall : int
        Consecutive small-step count at termination.
    max_small : int
        Configured consecutive small-step limit.
    total_small : float
        Accumulated decayed small-step count at termination.
    total_small_limit : float
        Configured cumulative small-step limit.
    scaled_tol : float
        Smoothing-level scaled percentage tolerance.
    """
    if stop_reason == _STOP_CONSECUTIVE_SMALL:
        print(
            f"  -> Converged at n_avg={n_avg}: {nsmall} consecutive "
            f"small steps (>{max_small})"
        )
    elif stop_reason == _STOP_TOTAL_SMALL:
        print(f"  -> Converged: total_small={total_small:.0f} > {total_small_limit}")
    elif stop_reason == _STOP_REL_CHANGE:
        print(f"  -> Converged at n_avg={n_avg}: relative change < {scaled_tol:.2e}")
    elif stop_reason == _STOP_ZERO_STEP:
        print(f"  -> At minimum (alpha=0) at n_avg={n_avg}")


def _compute_multi_step_chunk(
    remaining: int,
    iteration: int,
    print_every: int,
    *,
    verbose: bool,
    force_single_first: bool = False,
) -> int:
    """Compute the number of iterations to execute in the next ``multi_step`` call.

    Splits ``remaining`` iterations at ``print_every`` logging boundaries when
    ``verbose=True`` so printed table rows match single-step execution, while
    running the full remaining budget in a single XLA ``lax.while_loop`` call
    when logging is disabled.

    Parameters
    ----------
    remaining : int
        Number of iterations left in the current smoothing level.
    iteration : int
        Running iteration count completed so far in the phase/pass.
    print_every : int
        Console print stride in iterations (``0`` disables periodic prints).
    verbose : bool
        Whether console logging is enabled.
    force_single_first : bool, default=False
        If ``True`` and ``verbose=True``, run only ``min(remaining, 1)`` step
        so the first iteration of a smoothing level is logged immediately.

    Returns
    -------
    int
        Iteration chunk size to pass as ``max_steps`` to
        :meth:`_FusedOptimizerBundle.multi_step`.
    """
    if not verbose:
        return remaining
    if force_single_first:
        return min(remaining, 1)
    if print_every > 0:
        until_print = print_every - (iteration % print_every)
        return min(remaining, until_print)
    return remaining


# =============================================================================
# Optimization phases
# =============================================================================


def run_smoothed_optimization(
    uv_init: np.ndarray,
    lambda_d: float,
    lambda_a: float,
    smoothing_schedule: list[int],
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    faces_jax: jnp.ndarray,
    smooth_neighbors_jax: jnp.ndarray,
    smooth_mask_jax: jnp.ndarray,
    smooth_counts_jax: jnp.ndarray,
    avg_nbrs: float,
    iters_per_level: int = 50,
    print_every: int | None = 10,
    verbose: bool = True,
    base_tol: float = 0.2,
    max_small: int = 50000,
    total_small_limit: int = 15000,
    n_coarse_steps: int = 15,
    grad_J_d_fn: Callable | None = None,
    grad_J_a_fn: Callable | None = None,
    snapshot_callback: Callable | None = None,
    _optimizer_bundle: _FusedOptimizerBundle | None = None,
    should_cancel: Callable[[], bool] | None = None,
    max_mm: float = 1000.0,
    min_mm: float = 0.001,
) -> np.ndarray:
    """Run multi-level gradient-smoothed optimization across a smoothing schedule.

    Sweeps through each Jacobi smoothing count ``n_avg`` in
    ``smoothing_schedule`` from coarsest to finest using fixed objective weights
    ``lambda_d`` and ``lambda_a`` and vectorized quadratic ray line search.

    Parameters
    ----------
    uv_init : ndarray of shape (V, 2)
        Initial 2D vertex coordinates.
    lambda_d : float
        Weight applied to the normalized metric distortion energy ``J_d``.
    lambda_a : float
        Weight applied to the FreeSurfer v6.0.0 nonlinear area energy ``J_a``.
    smoothing_schedule : list of int
        Ordered sequence of Jacobi gradient-smoothing iteration counts
        ``n_avg`` to execute per level (for example
        ``[1024, 256, 64, 16, 4, 1, 0]``).
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded k-ring neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target 3D geodesic distances corresponding to ``neighbors_jax``.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for ``neighbors_jax``.
    faces_jax : jax.Array of shape (F, 3)
        Triangle vertex index array.
    smooth_neighbors_jax : jax.Array of shape (V, max_degree)
        1-ring smoothing neighbor indices.
    smooth_mask_jax : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``smooth_neighbors_jax``.
    smooth_counts_jax : jax.Array of shape (V,)
        Vertex 1-ring degrees plus one (Jacobi smoothing denominators).
    avg_nbrs : float
        Average number of k-ring neighbors per vertex used to normalize the
        metric distance gradient ``g_d / avg_nbrs``.
    iters_per_level : int, default=50
        Maximum line-search iterations executed at each smoothing level.
    print_every : int or None, default=10
        Iteration stride for printing progress rows when ``verbose=True``.
        ``None`` or ``0`` prints only the first step and end-of-level summary;
        ``1`` forces single-step execution.
    verbose : bool, default=True
        If ``True``, print iteration progress tables and convergence summaries.
    base_tol : float, default=0.2
        Base percentage relative-energy tolerance scaled per smoothing level
        by :func:`compute_scaled_tolerance`.
    max_small : int, default=50000
        Maximum consecutive small-improvement iterations allowed within a
        smoothing level.
    total_small_limit : int, default=15000
        Maximum cumulative decayed small-step budget across levels in the
        phase.
    n_coarse_steps : int, default=15
        Number of log-spaced candidate step sizes evaluated per line search.
    grad_J_d_fn : callable or None, default=None
        Unused legacy argument kept for backward compatibility (metric
        gradients are computed inside :class:`_FusedOptimizerBundle`).
    grad_J_a_fn : callable or None, default=None
        Unused legacy argument kept for backward compatibility (area gradients
        are computed inside :class:`_FusedOptimizerBundle`).
    snapshot_callback : callable or None, default=None
        Optional callback receiving ``(uv, metadata)`` after every iteration.
        When provided, single-step execution is used so per-step snapshots are
        captured.
    _optimizer_bundle : _FusedOptimizerBundle or None, default=None
        Optional pre-compiled fused optimizer bundle to reuse across phases.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate checked before each
        smoothing level.
    max_mm : float, default=1000.0
        Maximum single-coordinate vertex displacement allowed per step.
    min_mm : float, default=0.001
        Minimum mean vertex displacement defining the lower ray bracket.

    Returns
    -------
    uv : ndarray of shape (V, 2)
        Optimized 2D vertex coordinates (cast from ``float32`` solver state).

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel`` is provided and returns ``True`` before starting
        a smoothing level.

    Notes
    -----
    Uses single-precision ``float32`` JAX coordinates internally for XLA
    throughput parity with :meth:`_FusedOptimizerBundle.multi_step`.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    bundle = _get_optimizer_bundle(
        neighbors_jax,
        targets_jax,
        mask_jax,
        faces_jax,
        smooth_neighbors_jax,
        smooth_mask_jax,
        smooth_counts_jax,
        avg_nbrs,
        optimizer_bundle=_optimizer_bundle,
    )

    uv = jnp.asarray(uv_init, dtype=jnp.float32)
    print_every = 0 if print_every is None else int(print_every)

    iteration = 0
    total_small = 0.0
    start_time = time.time()

    use_single_step = snapshot_callback is not None or (verbose and print_every == 1)

    if verbose:
        print(
            f"\n{'Iter':>5} {'n_avg':>6} {'Energy':>12} {'J_d':>10} {'J_a':>10} "
            f"{'relΔSSE':>10} {'alpha':>10} {'Flipped':>8} {'%err':>7}"
        )
        print("-" * _MAIN_TABLE_RULE_WIDTH)

    for n_avg in smoothing_schedule:
        if should_cancel is not None and should_cancel():
            raise FlattenCancelledError()
        scaled_tol = compute_scaled_tolerance(base_tol, n_avg)

        nsmall = 0
        old_sse: float | None = None

        if use_single_step:
            for i in range(iters_per_level):
                step_res = bundle.step(
                    uv,
                    lambda_d,
                    lambda_a,
                    n_avg,
                    n_coarse_steps,
                    max_mm=max_mm,
                    min_mm=min_mm,
                )
                uv = step_res.uv

                iteration += 1
                current_sse = float(step_res.energy)
                alpha_val = float(step_res.alpha)

                snapshot_callback = _emit_snapshot(
                    snapshot_callback,
                    uv,
                    J_d=float(step_res.j_d),
                    J_a=float(step_res.j_a),
                    iteration=iteration,
                )

                rel_change, nsmall, total_small = _update_small_step_counters(
                    old_sse, current_sse, scaled_tol, nsmall, total_small
                )

                should_print = verbose and (
                    (print_every > 0 and iteration % print_every == 0) or i == 0
                )
                if should_print:
                    print(
                        f"{iteration:5d} {n_avg:6d} {current_sse:12.4f} "
                        f"{float(step_res.j_d):10.4f} {float(step_res.j_a):10.4f} "
                        f"{rel_change:10.2e} {alpha_val:10.2e} "
                        f"{int(step_res.n_flipped):8d} {float(step_res.pct_err):6.1f}%"
                    )

                stop_reason = _check_single_step_convergence(
                    old_sse,
                    current_sse,
                    alpha_val,
                    scaled_tol,
                    nsmall,
                    max_small,
                    total_small,
                    total_small_limit,
                )
                if stop_reason != _STOP_NONE:
                    if verbose:
                        _print_convergence_reason(
                            stop_reason,
                            n_avg,
                            nsmall,
                            max_small,
                            total_small,
                            total_small_limit,
                            scaled_tol,
                        )
                    break

                old_sse = current_sse
        else:
            remaining = iters_per_level
            first_in_level = True
            while remaining > 0:
                chunk = _compute_multi_step_chunk(
                    remaining,
                    iteration,
                    print_every,
                    verbose=verbose,
                    force_single_first=first_in_level,
                )

                state = bundle.multi_step(
                    uv,
                    lambda_d,
                    lambda_a,
                    n_avg,
                    n_coarse_steps,
                    chunk,
                    scaled_tol,
                    max_small,
                    total_small_limit,
                    nsmall,
                    total_small,
                    old_sse,
                    old_sse is not None,
                    max_mm=max_mm,
                    min_mm=min_mm,
                )
                uv = state.uv

                steps_done_i = int(state.steps_done)
                iteration += steps_done_i
                remaining -= steps_done_i
                nsmall = int(state.nsmall)
                total_small = float(state.total_small)
                old_sse = float(state.old_sse) if bool(state.has_old_sse) else None
                stop_reason = int(state.stop_reason)

                if (
                    verbose
                    and steps_done_i > 0
                    and (
                        first_in_level
                        or (print_every > 0 and iteration % print_every == 0)
                    )
                ):
                    n_flipped, pct_err = bundle.stats(uv)
                    print(
                        f"{iteration:5d} {n_avg:6d} {float(state.last_energy):12.4f} "
                        f"{float(state.last_jd):10.4f} {float(state.last_ja):10.4f} "
                        f"{float(state.last_rel_change):10.2e} "
                        f"{float(state.last_alpha):10.2e} "
                        f"{n_flipped:8d} {pct_err:6.1f}%"
                    )

                first_in_level = False

                if stop_reason != _STOP_NONE:
                    if verbose:
                        _print_convergence_reason(
                            stop_reason,
                            n_avg,
                            nsmall,
                            max_small,
                            total_small,
                            total_small_limit,
                            scaled_tol,
                        )
                    break

        if verbose:
            n_flipped, pct_err = bundle.stats(uv)
            print(
                f"  -> Level n_avg={n_avg} done: {n_flipped} flipped, "
                f"{pct_err:.1f}% err, nsmall={nsmall}, total_small={total_small:.0f}"
            )

    elapsed = time.time() - start_time
    if verbose:
        print(f"\nTotal: {iteration} iterations in {elapsed:.1f}s")

    return np.array(uv)


@jax.jit
def _apply_area_preserving_scale(
    uv: jnp.ndarray, faces: jnp.ndarray, orig_area: float
) -> jnp.ndarray:
    """Apply FreeSurfer area-preserving scaling to UV coordinates (JIT-compiled).

    Implements FreeSurfer's scaling formula from ``mrisurf.c:6260-6264``::

        scale = sqrt(orig_area / max(total_area + neg_area, 1e-8))

    maintaining the original surface area around the vertex centroid so
    negative-area removal does not collapse the flatmap.

    Parameters
    ----------
    uv : jax.Array of shape (V, 2)
        Current 2D vertex positions.
    faces : jax.Array of shape (F, 3)
        Triangle face indices.
    orig_area : float
        Original 3D patch surface area to preserve.

    Returns
    -------
    jax.Array of shape (V, 2)
        Centroid-preserving scaled 2D vertex coordinates.

    Notes
    -----
    Because ``total_area = pos_area - neg_area``, the denominator
    ``total_area + neg_area`` equals the sum of positive (non-flipped)
    triangle areas and is clamped below by ``_AREA_SCALE_EPS = 1e-8`` to
    prevent division by zero on degenerate inputs.

    References
    ----------
    FreeSurfer ``mrisurf.c:6260-6264``.
    """
    total_area, neg_area = compute_2d_areas(uv, faces)
    # Protect against division by zero in degenerate cases
    scale = jnp.sqrt(orig_area / jnp.maximum(total_area + neg_area, _AREA_SCALE_EPS))
    centroid = jnp.mean(uv, axis=0)
    return (uv - centroid) * scale + centroid


def remove_negative_area(
    uv_init: np.ndarray,
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    faces_jax: jnp.ndarray,
    smooth_neighbors_jax: jnp.ndarray,
    smooth_mask_jax: jnp.ndarray,
    smooth_counts_jax: jnp.ndarray,
    compute_energies_fn: Callable | None,
    grad_J_d_fn: Callable | None,
    grad_J_a_fn: Callable | None,
    avg_nbrs: float,
    config: NegativeAreaRemovalConfig,
    convergence_max_small: int = 50000,
    convergence_total_small: int = 15000,
    n_coarse_steps: int = 15,
    print_every: int | None = 20,
    verbose: bool = True,
    orig_area: float | None = None,
    snapshot_callback: Callable | None = None,
    _optimizer_bundle: _FusedOptimizerBundle | None = None,
    should_cancel: Callable[[], bool] | None = None,
    max_mm: float = 1000.0,
    min_mm: float = 0.001,
) -> np.ndarray:
    """Run FreeSurfer-style negative area removal across ``l_dist`` passes.

    Iterates through every distance-weight ratio in ``config.l_dist_ratios``
    (matching FreeSurfer's continuation schedule without early pass exit) and
    applies a geometric smoothing schedule from ``config.base_averages`` down
    to ``0`` at each pass.

    Parameters
    ----------
    uv_init : ndarray of shape (V, 2)
        Initial 2D vertex coordinates.
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded k-ring neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target 3D geodesic distances.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for ``neighbors_jax``.
    faces_jax : jax.Array of shape (F, 3)
        Triangle face indices.
    smooth_neighbors_jax : jax.Array of shape (V, max_degree)
        1-ring smoothing neighbor indices.
    smooth_mask_jax : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``smooth_neighbors_jax``.
    smooth_counts_jax : jax.Array of shape (V,)
        Vertex 1-ring degrees plus one (Jacobi smoothing denominators).
    compute_energies_fn : callable
        Function mapping ``uv -> (J_d, J_a)`` used to log pass-initial
        energies when ``verbose=True``.
    grad_J_d_fn : callable
        Unused legacy argument kept for backward compatibility (metric
        gradients are computed inside :class:`_FusedOptimizerBundle`).
    grad_J_a_fn : callable
        Unused legacy argument kept for backward compatibility (area gradients
        are computed inside :class:`_FusedOptimizerBundle`).
    avg_nbrs : float
        Average number of k-ring neighbors per vertex for gradient scaling.
    config : NegativeAreaRemovalConfig
        Negative area removal configuration controlling ``min_area_pct``,
        ``base_averages``, ``l_nlarea``, ``l_dist_ratios``,
        ``iters_per_level``, and ``base_tol``.
    convergence_max_small : int, default=50000
        Maximum consecutive small-improvement iterations allowed per level.
    convergence_total_small : int, default=15000
        Maximum cumulative decayed small-step budget across all passes.
    n_coarse_steps : int, default=15
        Number of log-spaced candidate step sizes per line search.
    print_every : int or None, default=20
        Iteration stride for printing progress rows when ``verbose=True``.
    verbose : bool, default=True
        If ``True``, print NAR banners, per-pass headers, and progress rows.
    orig_area : float or None, default=None
        Original 3D surface area for area-preserving scaling. When provided,
        rescales ``uv`` before every single-step iteration via
        :func:`_apply_area_preserving_scale` and forces single-step mode.
    snapshot_callback : callable or None, default=None
        Optional callback receiving ``(uv, metadata)`` after every iteration.
    _optimizer_bundle : _FusedOptimizerBundle or None, default=None
        Optional pre-compiled fused optimizer bundle to reuse.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate checked before each
        ``l_dist`` pass.
    max_mm : float, default=1000.0
        Maximum single-coordinate vertex displacement allowed per step.
    min_mm : float, default=0.001
        Minimum mean vertex displacement defining the lower ray bracket.

    Returns
    -------
    uv : ndarray of shape (V, 2)
        2D vertex coordinates after negative area removal (returned unchanged
        if ``faces_jax`` is empty or initial flipped percentage is
        ``<= config.min_area_pct``).

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel`` is provided and returns ``True`` before starting
        a pass.

    Notes
    -----
    FreeSurfer checks the ``min_area_pct`` skip threshold only once before the
    first pass, and when entered executes every ``l_dist`` ratio in
    ``config.l_dist_ratios``.

    References
    ----------
    FreeSurfer ``mrisurf.c`` (``mrisRemoveNegativeArea``).
    """
    bundle = _get_optimizer_bundle(
        neighbors_jax,
        targets_jax,
        mask_jax,
        faces_jax,
        smooth_neighbors_jax,
        smooth_mask_jax,
        smooth_counts_jax,
        avg_nbrs,
        optimizer_bundle=_optimizer_bundle,
    )

    uv = jnp.asarray(uv_init, dtype=jnp.float32)
    print_every = 0 if print_every is None else int(print_every)
    total_iterations = 0
    total_small = 0.0
    start_time = time.time()

    if verbose:
        print(f"\n{'=' * _PHASE_BANNER_WIDTH}")
        print(
            "NEGATIVE AREA REMOVAL (Vectorized Quadratic Line Search, "
            "FreeSurfer v6.0.0 convergence)"
        )
        print(f"{'=' * _PHASE_BANNER_WIDTH}")

    # Check if we can skip NAR entirely (FreeSurfer only checks before starting)
    n_flipped = int(count_flipped_triangles(uv, faces_jax))
    total_faces = len(faces_jax)
    if total_faces == 0:
        return np.array(uv)
    pct_neg = _TOL_PCT_SCALE * n_flipped / total_faces
    if pct_neg <= config.min_area_pct:
        if verbose:
            print(f"\nSkipping NAR: {pct_neg:.2f}% <= {config.min_area_pct}% target")
        return np.array(uv)

    use_single_step = (
        orig_area is not None
        or snapshot_callback is not None
        or (verbose and print_every == 1)
    )
    smoothing_schedule = build_geometric_smoothing_schedule(config.base_averages)

    # Run through ALL l_dist_ratios (FreeSurfer always runs all 5, no early stopping)
    n_ratios = len(config.l_dist_ratios)
    for pass_idx in range(n_ratios):
        if should_cancel is not None and should_cancel():
            raise FlattenCancelledError()
        l_dist = config.l_dist_ratios[pass_idx]

        if verbose:
            n_flipped = int(count_flipped_triangles(uv, faces_jax))
            pct_neg = _TOL_PCT_SCALE * n_flipped / total_faces
            print(
                f"\n--- Pass {pass_idx + 1}/{n_ratios}: "
                f"l_nlarea={config.l_nlarea}, l_dist={l_dist:.0e}, "
                f"flipped={n_flipped} ({pct_neg:.2f}%) ---"
            )
            J_d_curr, J_a_curr = compute_energies_fn(uv)
            print(
                f"  J_d={float(J_d_curr):.4f}, J_a={float(J_a_curr):.6f}, "
                f"schedule={smoothing_schedule}"
            )
            print(
                f"  {'Iter':>5} {'n_avg':>6} {'J_d':>10} {'J_a':>10} {'relΔSSE':>10} "
                f"{'alpha':>10} {'Flipped':>8} {'%err':>7}"
            )
            print("  " + "-" * _NAR_TABLE_RULE_WIDTH)

        lambda_d = float(l_dist)
        lambda_a = float(config.l_nlarea)
        iteration = 0

        for n_avg in smoothing_schedule:
            scaled_tol = compute_scaled_tolerance(config.base_tol, n_avg)
            nsmall = 0
            old_sse: float | None = None

            if use_single_step:
                for _ in range(config.iters_per_level):
                    if orig_area is not None:
                        uv = _apply_area_preserving_scale(uv, faces_jax, orig_area)

                    step_res = bundle.step(
                        uv,
                        lambda_d,
                        lambda_a,
                        n_avg,
                        n_coarse_steps,
                        max_mm=max_mm,
                        min_mm=min_mm,
                    )
                    uv = step_res.uv

                    iteration += 1
                    total_iterations += 1
                    current_sse = float(step_res.energy)
                    alpha_val = float(step_res.alpha)

                    snapshot_callback = _emit_snapshot(
                        snapshot_callback,
                        uv,
                        J_d=float(step_res.j_d),
                        J_a=float(step_res.j_a),
                        iteration=iteration,
                    )

                    rel_change, nsmall, total_small = _update_small_step_counters(
                        old_sse, current_sse, scaled_tol, nsmall, total_small
                    )

                    if verbose and print_every > 0 and iteration % print_every == 0:
                        print(
                            f"  {iteration:5d} {n_avg:6d} {float(step_res.j_d):10.4f} "
                            f"{float(step_res.j_a):10.4f} {rel_change:10.2e} "
                            f"{alpha_val:10.2e} {int(step_res.n_flipped):8d} "
                            f"{float(step_res.pct_err):6.1f}%"
                        )

                    stop_reason = _check_single_step_convergence(
                        old_sse,
                        current_sse,
                        alpha_val,
                        scaled_tol,
                        nsmall,
                        convergence_max_small,
                        total_small,
                        convergence_total_small,
                    )
                    if stop_reason != _STOP_NONE:
                        break

                    old_sse = current_sse
            else:
                remaining = config.iters_per_level
                while remaining > 0:
                    chunk = _compute_multi_step_chunk(
                        remaining,
                        iteration,
                        print_every,
                        verbose=verbose,
                        force_single_first=False,
                    )

                    state = bundle.multi_step(
                        uv,
                        lambda_d,
                        lambda_a,
                        n_avg,
                        n_coarse_steps,
                        chunk,
                        scaled_tol,
                        convergence_max_small,
                        convergence_total_small,
                        nsmall,
                        total_small,
                        old_sse,
                        old_sse is not None,
                        max_mm=max_mm,
                        min_mm=min_mm,
                    )
                    uv = state.uv

                    steps_done_i = int(state.steps_done)
                    iteration += steps_done_i
                    total_iterations += steps_done_i
                    remaining -= steps_done_i
                    nsmall = int(state.nsmall)
                    total_small = float(state.total_small)
                    old_sse = float(state.old_sse) if bool(state.has_old_sse) else None
                    stop_reason = int(state.stop_reason)

                    if (
                        verbose
                        and steps_done_i > 0
                        and print_every > 0
                        and iteration % print_every == 0
                    ):
                        n_flipped, pct_err = bundle.stats(uv)
                        print(
                            f"  {iteration:5d} {n_avg:6d} "
                            f"{float(state.last_jd):10.4f} "
                            f"{float(state.last_ja):10.4f} "
                            f"{float(state.last_rel_change):10.2e} "
                            f"{float(state.last_alpha):10.2e} {n_flipped:8d} "
                            f"{pct_err:6.1f}%"
                        )

                    if stop_reason != _STOP_NONE:
                        break

        if verbose:
            n_flipped, pct_err = bundle.stats(uv)
            print(
                f"  Pass {pass_idx + 1} done: {n_flipped} flipped, "
                f"{pct_err:.1f}% err, total_small={total_small:.0f}"
            )

    elapsed = time.time() - start_time
    if verbose:
        n_flipped_final, pct_err_final = bundle.stats(uv)
        print(
            f"\nNegative area removal complete: {total_iterations} iterations "
            f"in {elapsed:.1f}s"
        )
        print(f"Final: {n_flipped_final} flipped, {pct_err_final:.1f}% err")

    return np.array(uv)


# =============================================================================
# Final Spring Smoothing
# =============================================================================


def final_spring_smoothing(
    uv_init: np.ndarray,
    faces_jax: jnp.ndarray,
    smooth_neighbors_jax: jnp.ndarray,
    smooth_mask_jax: jnp.ndarray,
    smooth_counts_jax: jnp.ndarray,
    is_boundary_jax: jnp.ndarray,
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    config: SpringSmoothingConfig,
    verbose: bool = True,
    snapshot_callback: Callable | None = None,
) -> np.ndarray:
    """Apply FreeSurfer-style final explicit Laplacian spring smoothing.

    Uses direct displacement toward 1-ring neighbor centroids (rather than an
    energy gradient) to regularize triangle shapes. Boundary vertices that are
    not adjacent to flipped triangles remain fixed via FreeSurfer's
    ``if (v->border && !v->neg) continue;`` rule, allowing flipped boundary
    triangles to relax while preserving the outer contour.

    Parameters
    ----------
    uv_init : ndarray of shape (V, 2)
        Initial 2D vertex coordinates.
    faces_jax : jax.Array of shape (F, 3)
        Triangle face indices.
    smooth_neighbors_jax : jax.Array of shape (V, max_degree)
        1-ring smoothing neighbor indices.
    smooth_mask_jax : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``smooth_neighbors_jax``.
    smooth_counts_jax : jax.Array of shape (V,)
        Vertex 1-ring degrees plus one (Jacobi smoothing denominators).
    is_boundary_jax : jax.Array of shape (V,)
        Boolean mask identifying patch boundary vertices.
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded k-ring neighbor indices for percentage distance error logging.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target 3D geodesic distances corresponding to ``neighbors_jax``.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for ``neighbors_jax``.
    config : SpringSmoothingConfig
        Spring smoothing configuration specifying ``n_iterations``, ``dt``,
        and ``max_step_mm``.
    verbose : bool, default=True
        If ``True``, print initial, per-iteration, and final flip counts and
        distance error statistics.
    snapshot_callback : callable or None, default=None
        Optional callback receiving ``(uv, metadata)`` after every iteration.

    Returns
    -------
    uv : ndarray of shape (V, 2)
        Spring-smoothed 2D vertex coordinates.

    Notes
    -----
    Per-vertex step magnitudes ``dt * displacement`` are clipped at
    ``config.max_step_mm`` (FreeSurfer's ``MAX_MOMENTUM_MM``) using
    ``_SPRING_STEP_NORM_EPS = 1e-12`` in the normalization denominator.

    References
    ----------
    FreeSurfer ``mrisurf.c:7904-7928``, ``mrisurf.c:22059``, and
    ``mrisurf.c:22094``.
    """
    uv = jnp.asarray(uv_init)

    if verbose:
        print(f"\n{'=' * _PHASE_BANNER_WIDTH}")
        print("FINAL SPRING SMOOTHING (FreeSurfer-style)")
        print(f"{'=' * _PHASE_BANNER_WIDTH}")
        print(
            f"  n_iterations={config.n_iterations}, dt={config.dt}, "
            f"max_step={config.max_step_mm}"
        )

    pct_err_before = float(
        _compute_distance_error_jit(uv, neighbors_jax, targets_jax, mask_jax)
    )
    n_flipped_before = int(count_flipped_triangles(uv, faces_jax))
    if verbose:
        print(
            f"  Before: {n_flipped_before} flipped, "
            f"{pct_err_before:.2f}% distance error"
        )

    for i in range(config.n_iterations):
        # FreeSurfer: skip boundary vertices UNLESS they have negative area
        # Condition: if (v->border && !v->neg) continue;
        has_neg = get_vertices_with_negative_area(uv, faces_jax)
        skip_mask = is_boundary_jax & ~has_neg  # Skip only healthy boundary vertices

        # Compute spring displacement (pulls toward neighbor centroids)
        displacement = compute_spring_displacement(
            uv,
            smooth_neighbors_jax,
            smooth_mask_jax,
            smooth_counts_jax,
            skip_mask=skip_mask,
        )

        # Scale by dt (l_spring = 1.0 is implicit)
        step = config.dt * displacement

        # Clip step magnitude per vertex (FreeSurfer's MAX_MOMENTUM_MM)
        step_mag = jnp.linalg.norm(step, axis=1, keepdims=True)
        step = jnp.where(
            step_mag > config.max_step_mm,
            step * config.max_step_mm / (step_mag + _SPRING_STEP_NORM_EPS),
            step,
        )

        # Apply step (displacement points toward centroid, so we add)
        uv = uv + step

        n_flipped = None
        if snapshot_callback is not None or verbose:
            n_flipped = int(count_flipped_triangles(uv, faces_jax))

        if snapshot_callback is not None and n_flipped is not None:
            snapshot_callback = _emit_snapshot(
                snapshot_callback,
                uv,
                n_flipped=n_flipped,
                iteration=i + 1,
            )

        if verbose:
            pct_err = float(
                _compute_distance_error_jit(uv, neighbors_jax, targets_jax, mask_jax)
            )
            print(f"  Iter {i + 1}: {n_flipped} flipped, {pct_err:.2f}% err")

    pct_err_after = float(
        _compute_distance_error_jit(uv, neighbors_jax, targets_jax, mask_jax)
    )
    n_flipped_after = int(count_flipped_triangles(uv, faces_jax))
    if verbose:
        print(
            f"  After: {n_flipped_after} flipped, {pct_err_after:.2f}% distance error"
        )

    return np.array(uv)
