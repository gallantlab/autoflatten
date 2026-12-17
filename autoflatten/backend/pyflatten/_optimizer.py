"""JAX-accelerated optimization primitives and fused solver for PyFlatten.

This module implements the computational core of the single-scale FreeSurfer-style
surface flattening optimizer:

1. **Diagnostics & energy/gradient builders**:
   `count_flipped_triangles`, `_compute_distance_error_jit`,
   `make_energy_functions`, `make_energy_fn`, and `make_weighted_gradient_fn`.
2. **Vectorized quadratic line search**:
   Log-spaced ray evaluation followed by 3-point constrained parabolic
   refinement (`_fit_quadratic_minimum`, `make_vectorized_line_search`),
   mirroring FreeSurfer's ``mrisLineMinimize``.
3. **Fused single-compile optimizer (`_FusedOptimizerBundle`)**:
   Combines deduplicated undirected metric gradients, FreeSurfer v6.0.0
   log-softplus area gradients, compact Jacobi gradient smoothing, pre-gathered
   ray line search, and FreeSurfer small-step convergence tracking inside a
   single ``jax.lax.while_loop`` keyed solely by ``n_coarse_steps``.

References
----------
Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
analysis II: Inflation, flattening, and a surface-based coordinate system.
NeuroImage, 9(2), 195-207. FreeSurfer ``mrisurf.c``.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._smoothing import smooth_gradient_compact
from .energy import (
    compute_area_energy_fs_v6,
    compute_metric_energy,
    compute_undirected_metric_energy,
    prepare_undirected_metric_edges,
)

__all__ = [
    "_FusedOptimizerBundle",
    "_MultiStepState",
    "_RayStepResult",
    "_SingleStepResult",
    "_compute_distance_error_jit",
    "_fit_quadratic_minimum",
    "_get_optimizer_bundle",
    "count_flipped_triangles",
    "make_energy_fn",
    "make_energy_functions",
    "make_vectorized_line_search",
    "make_weighted_gradient_fn",
]

_LAX_MAP_HAS_BATCH_SIZE = "batch_size" in inspect.signature(jax.lax.map).parameters

# Line-search and numerical stability thresholds
_GRAD_NORM_EPS = 1e-20
_QUADRATIC_DENOM_EPS = 1e-20
_QUADRATIC_CURVATURE_MIN = 1e-12
_MIN_MAX_DT_RATIO = 1000.0
_RAY_BATCH_SIZE = 3
_DIST_EPS_SQ = 1e-12
_MIN_TARGET_DIST_SQ = 1e-6

# Default line-search bounds
_DEFAULT_N_COARSE_STEPS = 15
_DEFAULT_MAX_STEP_MM = 1000.0
_DEFAULT_MIN_STEP_MM = 0.001

# FreeSurfer v6.0.0 log-softplus area energy constants
_FS_NEG_AREA_K = 10.0
_FS_AREA_RATIO_CLIP = 40.0

# Convergence tracking & stop-reason codes for lax.while_loop
_TOL_PCT_SCALE = 100.0
_TOTAL_SMALL_DECAY = 0.25
_STOP_NONE = 0
_STOP_CONSECUTIVE_SMALL = 1
_STOP_TOTAL_SMALL = 2
_STOP_REL_CHANGE = 3
_STOP_ZERO_STEP = 4


class _RayStepResult(NamedTuple):
    """Output of a single fused ray line-search step.

    Attributes
    ----------
    uv : jax.Array of shape (V, 2)
        Updated 2D vertex coordinates.
    energy : jax.Array
        Scalar total weighted energy at ``uv``.
    alpha : jax.Array
        Selected line-search step size (0.0 if start point retained).
    j_d : jax.Array
        Metric distortion energy component ``J_d`` at ``uv``.
    j_a : jax.Array
        Nonlinear area energy component ``J_a`` at ``uv``.
    tri_edge1 : jax.Array of shape (F, 2)
        Updated first triangle edge vectors ``v1 - v0``.
    tri_edge2 : jax.Array of shape (F, 2)
        Updated second triangle edge vectors ``v2 - v0``.
    edge_diff : jax.Array of shape (E, 2)
        Updated undirected edge displacement vectors ``u[ev] - u[eu]``.
    """

    uv: jnp.ndarray
    energy: jnp.ndarray
    alpha: jnp.ndarray
    j_d: jnp.ndarray
    j_a: jnp.ndarray
    tri_edge1: jnp.ndarray
    tri_edge2: jnp.ndarray
    edge_diff: jnp.ndarray


class _SingleStepResult(NamedTuple):
    """Output of ``_FusedOptimizerBundle.step`` including mesh diagnostics.

    Attributes
    ----------
    uv : jax.Array of shape (V, 2)
        Updated 2D vertex coordinates.
    energy : jax.Array
        Scalar total weighted energy at ``uv``.
    alpha : jax.Array
        Selected line-search step size.
    j_d : jax.Array
        Metric distortion energy component ``J_d``.
    j_a : jax.Array
        Nonlinear area energy component ``J_a``.
    n_flipped : jax.Array
        Scalar integer count of triangles with non-positive signed area.
    pct_err : jax.Array
        Scalar percentage distance error across positive-target edges.
    """

    uv: jnp.ndarray
    energy: jnp.ndarray
    alpha: jnp.ndarray
    j_d: jnp.ndarray
    j_a: jnp.ndarray
    n_flipped: jnp.ndarray
    pct_err: jnp.ndarray


class _MultiStepState(NamedTuple):
    """Loop state carried across ``jax.lax.while_loop`` iterations.

    Attributes
    ----------
    uv : jax.Array of shape (V, 2)
        Current 2D vertex coordinates.
    steps_done : jax.Array
        Int32 counter of steps executed in the current ``multi_step`` call.
    nsmall : jax.Array
        Int32 counter of consecutive small relative-energy-change steps.
    total_small : jax.Array
        Float32 decayed accumulator of small steps across the schedule.
    old_sse : jax.Array
        Float32 objective energy from the previous step.
    has_old_sse : jax.Array
        Bool flag indicating whether ``old_sse`` holds a valid prior value.
    stop_reason : jax.Array
        Int32 termination code (0=running, 1=max_small, 2=total_small,
        3=rel_change, 4=zero_step).
    last_energy : jax.Array
        Float32 objective energy from the most recent step.
    last_alpha : jax.Array
        Float32 step size from the most recent step.
    last_jd : jax.Array
        Float32 distance energy ``J_d`` from the most recent step.
    last_ja : jax.Array
        Float32 area energy ``J_a`` from the most recent step.
    last_rel_change : jax.Array
        Float32 relative energy reduction ``(old_sse - energy) / old_sse``.
    """

    uv: jnp.ndarray
    steps_done: jnp.ndarray
    nsmall: jnp.ndarray
    total_small: jnp.ndarray
    old_sse: jnp.ndarray
    has_old_sse: jnp.ndarray
    stop_reason: jnp.ndarray
    last_energy: jnp.ndarray
    last_alpha: jnp.ndarray
    last_jd: jnp.ndarray
    last_ja: jnp.ndarray
    last_rel_change: jnp.ndarray


# =============================================================================
# Diagnostics & legacy energy/gradient builders
# =============================================================================


@jax.jit
def count_flipped_triangles(uv: jnp.ndarray, faces: jnp.ndarray) -> jnp.ndarray:
    """Count triangles with non-positive (flipped or degenerate) 2D area.

    Parameters
    ----------
    uv : jax.Array of shape (V, 2)
        2D vertex coordinates.
    faces : jax.Array of shape (F, 3)
        Triangle vertex indices.

    Returns
    -------
    jax.Array
        Scalar integer count of triangles with signed area ``<= 0``.
    """
    v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    return jnp.sum(areas <= 0)


@jax.jit
def _compute_distance_error_jit(
    uv: jnp.ndarray,
    neighbors: jnp.ndarray,
    targets: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Compute FreeSurfer percentage distance error across padded k-ring pairs.

    Uses FreeSurfer's formula::

        pct = 100 * mean(|dist - odist|) / mean(odist)

    Parameters
    ----------
    uv : jax.Array of shape (V, 2)
        2D vertex coordinates.
    neighbors : jax.Array of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets : jax.Array of shape (V, max_neighbors)
        Target 3D geodesic distances.
    mask : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for neighbor slots.

    Returns
    -------
    jax.Array
        Scalar percentage geodesic distance error.
    """
    uv_neighbors = uv[neighbors]
    uv_diffs = uv_neighbors - uv[:, None, :]
    uv_distances = jnp.sqrt(jnp.sum(uv_diffs**2, axis=-1))

    valid = mask & (targets > 0)

    abs_errors = jnp.where(valid, jnp.abs(uv_distances - targets), 0.0)
    targets_valid = jnp.where(valid, targets, 0.0)
    n_valid = jnp.sum(valid)

    mean_error = jnp.sum(abs_errors) / n_valid
    mean_odist = jnp.sum(targets_valid) / n_valid

    return _TOL_PCT_SCALE * mean_error / mean_odist


def make_energy_functions(
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    faces_jax: jnp.ndarray,
    undirected_edges: tuple | None = None,
    stretch_stiffening: float = 0.0,
) -> tuple[Callable, Callable, Callable]:
    """Create JIT-compiled energy and gradient functions for flattening.

    Parameters
    ----------
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target geodesic distances.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask.
    faces_jax : jax.Array of shape (F, 3)
        Triangle face indices.
    undirected_edges : tuple, optional
        Deduplicated edge tuple ``(edge_u, edge_v, edge_targets, edge_weights,
        err_weights, total_err_target)`` returned by
        :func:`prepare_undirected_metric_edges`. When provided, metric energy
        and gradients operate on undirected edges with optional quartic stretch
        stiffening.
    stretch_stiffening : float, default=0.0
        One-sided quartic stretch stiffening coefficient ``b >= 0``.

    Returns
    -------
    compute_energies : callable
        JIT-compiled ``uv -> (J_d, J_a)``.
    grad_J_d : callable
        JIT-compiled gradient of metric distortion energy ``J_d`` w.r.t. ``uv``.
    grad_J_a : callable
        JIT-compiled gradient of nonlinear area energy ``J_a`` w.r.t. ``uv``.
    """
    if undirected_edges is not None:
        eu_j, ev_j, et_j, ew_j, _, _ = undirected_edges
        b_f32 = float(stretch_stiffening)

        def _metric_fn(u: jnp.ndarray) -> jnp.ndarray:
            return compute_undirected_metric_energy(u, eu_j, ev_j, et_j, ew_j, b_f32)
    else:

        def _metric_fn(u: jnp.ndarray) -> jnp.ndarray:
            return compute_metric_energy(u, neighbors_jax, targets_jax, mask_jax)

    @jax.jit
    def compute_energies(uv: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        """Compute metric distortion and area energy components."""
        J_d = _metric_fn(uv)
        J_a = compute_area_energy_fs_v6(uv, faces_jax)
        return J_d, J_a

    @jax.jit
    def grad_J_d(uv: jnp.ndarray) -> jnp.ndarray:
        """Compute gradient of metric distortion energy."""
        return jax.grad(_metric_fn)(uv)

    @jax.jit
    def grad_J_a(uv: jnp.ndarray) -> jnp.ndarray:
        """Compute gradient of FreeSurfer v6.0.0 area energy."""
        return jax.grad(lambda u: compute_area_energy_fs_v6(u, faces_jax))(uv)

    return compute_energies, grad_J_d, grad_J_a


def make_energy_fn(
    lambda_d: float,
    lambda_a: float,
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    faces_jax: jnp.ndarray,
) -> Callable:
    """Create a JIT-compiled weighted total energy function.

    Parameters
    ----------
    lambda_d : float
        Weight for the metric distortion term ``J_d``.
    lambda_a : float
        Weight for the nonlinear area term ``J_a``.
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target geodesic distances.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask.
    faces_jax : jax.Array of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    energy_fn : callable
        JIT-compiled function mapping ``uv -> (total_energy, (J_d, J_a))``.
    """

    @jax.jit
    def energy_fn(
        uv: jnp.ndarray,
    ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
        """Evaluate weighted objective energy and component tuple."""
        J_d = compute_metric_energy(uv, neighbors_jax, targets_jax, mask_jax)
        J_a = compute_area_energy_fs_v6(uv, faces_jax)
        return lambda_d * J_d + lambda_a * J_a, (J_d, J_a)

    return energy_fn


def make_weighted_gradient_fn(
    grad_J_d_fn: Callable,
    grad_J_a_fn: Callable,
    avg_nbrs: float,
) -> Callable:
    """Create a function to compute FreeSurfer-normalized weighted gradients.

    FreeSurfer normalizes the distance gradient by ``1 / avg_nbrs`` so the
    distance and area gradient magnitudes remain balanced across k-ring sizes.

    Parameters
    ----------
    grad_J_d_fn : callable
        JIT-compiled distance energy gradient function.
    grad_J_a_fn : callable
        JIT-compiled area energy gradient function.
    avg_nbrs : float
        Average number of k-ring neighbors per vertex for gradient scaling.

    Returns
    -------
    compute_weighted_gradient : callable
        Function mapping ``(uv, l_dist, l_nlarea) -> gradient``.
    """

    def compute_weighted_gradient(
        uv: jnp.ndarray, l_dist: float, l_nlarea: float
    ) -> jnp.ndarray:
        """Compute weighted gradient with normalized metric term."""
        g_d = grad_J_d_fn(uv)
        g_a = grad_J_a_fn(uv)
        g_d_normalized = g_d / avg_nbrs
        return l_dist * g_d_normalized + l_nlarea * g_a

    return compute_weighted_gradient


# =============================================================================
# Vectorized quadratic line search
# =============================================================================


def _build_ray_alphas(
    grad: jnp.ndarray,
    max_mm: jnp.ndarray | float,
    min_mm: jnp.ndarray | float,
    n_coarse_steps: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Normalize search direction and construct log-spaced candidate step sizes.

    Parameters
    ----------
    grad : jax.Array of shape (V, 2)
        Search gradient direction.
    max_mm : float or jax.Array
        Maximum per-vertex displacement cap in coordinate units.
    min_mm : float or jax.Array
        Minimum mean per-vertex displacement floor in coordinate units.
    n_coarse_steps : int
        Number of logarithmically spaced candidate step sizes to generate.

    Returns
    -------
    direction : jax.Array of shape (V, 2)
        Unit-norm descent direction.
    alphas : jax.Array of shape (n_coarse_steps,)
        Log-spaced candidate step sizes from ``min_dt`` to ``max_dt``.
    """
    direction = grad / (jnp.linalg.norm(grad) + _GRAD_NORM_EPS)
    abs_dir = jnp.abs(direction)
    max_grad = jnp.max(abs_dir)
    mean_grad = jnp.mean(abs_dir)

    max_dt = max_mm / (max_grad + _GRAD_NORM_EPS)
    min_dt = jnp.minimum(
        min_mm / (mean_grad + _GRAD_NORM_EPS),
        max_dt / _MIN_MAX_DT_RATIO,
    )
    alphas = jnp.logspace(jnp.log10(min_dt), jnp.log10(max_dt), n_coarse_steps)
    return direction, alphas


@jax.jit
def _fit_quadratic_minimum(
    x0: jnp.ndarray,
    x1: jnp.ndarray,
    x2: jnp.ndarray,
    y0: jnp.ndarray,
    y1: jnp.ndarray,
    y2: jnp.ndarray,
) -> jnp.ndarray:
    """Fit a quadratic through three points and return its constrained minimum.

    Parameters
    ----------
    x0, x1, x2 : jax.Array
        Scalar bracket abscissae ordered ``x0 <= x1 <= x2``.
    y0, y1, y2 : jax.Array
        Objective values evaluated at ``x0``, ``x1``, and ``x2``.

    Returns
    -------
    jax.Array
        Interior vertex of the fitted parabola if strictly convex and inside
        ``(x0, x2)``; otherwise ``x1``.
    """
    denom0 = (x0 - x1) * (x0 - x2)
    denom1 = (x1 - x0) * (x1 - x2)
    denom2 = (x2 - x0) * (x2 - x1)

    a = y0 / denom0 + y1 / denom1 + y2 / denom2
    b = -y0 * (x1 + x2) / denom0 - y1 * (x0 + x2) / denom1 - y2 * (x0 + x1) / denom2

    x_min = -b / (2 * a + _QUADRATIC_DENOM_EPS)
    valid = (a > _QUADRATIC_CURVATURE_MIN) & (x_min > x0) & (x_min < x2)

    return jnp.where(valid, x_min, x1)


def make_vectorized_line_search(
    energy_fn: Callable,
    n_coarse_steps: int = _DEFAULT_N_COARSE_STEPS,
) -> Callable:
    """Create a vectorized line-search function with quadratic refinement.

    Implements FreeSurfer's ``mrisLineMinimize`` strategy:

    1. Evaluate energy across log-spaced step sizes in parallel.
    2. Identify the best coarse step and its neighboring bracket.
    3. Fit a 3-point quadratic and evaluate at the parabolic minimum.
    4. Return the best point among start, coarse grid, and quadratic fit.

    Parameters
    ----------
    energy_fn : callable
        Function mapping ``uv -> (energy, aux)``.
    n_coarse_steps : int, default=15
        Number of log-spaced coarse step sizes to evaluate per step.

    Returns
    -------
    vectorized_line_search : callable
        JIT-compiled line-search function with signature
        ``(uv, grad, max_mm=1000.0, min_mm=0.001) -> (uv, energy, alpha, aux)``.
    """

    @jax.jit
    def _eval_energy_at_alpha(
        uv: jnp.ndarray, grad_normalized: jnp.ndarray, alpha: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, tuple]:
        """Evaluate energy at ``uv - alpha * grad_normalized``."""
        uv_new = uv - alpha * grad_normalized
        energy, aux = energy_fn(uv_new)
        return energy, uv_new, aux

    _eval_energies_batch = jax.vmap(
        lambda uv, grad_normalized, alpha: _eval_energy_at_alpha(
            uv, grad_normalized, alpha
        ),
        in_axes=(None, None, 0),
    )

    @jax.jit
    def vectorized_line_search(
        uv: jnp.ndarray,
        grad: jnp.ndarray,
        max_mm: float = _DEFAULT_MAX_STEP_MM,
        min_mm: float = _DEFAULT_MIN_STEP_MM,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, tuple]:
        """Run vectorized log-spaced line search with quadratic refinement.

        Parameters
        ----------
        uv : jax.Array of shape (V, 2)
            Current 2D vertex coordinates.
        grad : jax.Array of shape (V, 2)
            Gradient descent direction.
        max_mm : float, default=1000.0
            Maximum displacement cap in coordinate units.
        min_mm : float, default=0.001
            Minimum mean displacement floor in coordinate units.

        Returns
        -------
        final_uv : jax.Array of shape (V, 2)
            Updated vertex positions.
        final_energy : jax.Array
            Objective energy at ``final_uv``.
        final_alpha : jax.Array
            Chosen step size (0.0 if no improvement over start).
        final_aux : tuple
            Auxiliary tuple returned by ``energy_fn`` at ``final_uv``.
        """
        grad_normalized, alphas = _build_ray_alphas(
            grad, max_mm, min_mm, n_coarse_steps
        )

        energies, uvs, auxs = _eval_energies_batch(uv, grad_normalized, alphas)
        energy_0, aux_0 = energy_fn(uv)

        best_coarse_idx = jnp.argmin(energies)
        best_coarse_energy = energies[best_coarse_idx]
        best_coarse_alpha = alphas[best_coarse_idx]

        idx_left = jnp.maximum(best_coarse_idx - 1, 0)
        idx_right = jnp.minimum(best_coarse_idx + 1, n_coarse_steps - 1)

        x0, x1, x2 = (
            alphas[idx_left],
            alphas[best_coarse_idx],
            alphas[idx_right],
        )
        y0, y1, y2 = (
            energies[idx_left],
            energies[best_coarse_idx],
            energies[idx_right],
        )

        alpha_quad = _fit_quadratic_minimum(x0, x1, x2, y0, y1, y2)
        energy_quad, uv_quad, aux_quad = _eval_energy_at_alpha(
            uv, grad_normalized, alpha_quad
        )

        use_quad = energy_quad < best_coarse_energy
        best_from_search_energy = jnp.where(use_quad, energy_quad, best_coarse_energy)
        best_from_search_alpha = jnp.where(use_quad, alpha_quad, best_coarse_alpha)
        best_from_search_uv = jax.lax.cond(
            use_quad, lambda: uv_quad, lambda: uvs[best_coarse_idx]
        )
        best_from_search_aux = jax.lax.cond(
            use_quad,
            lambda: aux_quad,
            lambda: jax.tree_util.tree_map(lambda leaf: leaf[best_coarse_idx], auxs),
        )

        use_start = energy_0 <= best_from_search_energy
        final_energy = jnp.where(use_start, energy_0, best_from_search_energy)
        final_alpha = jnp.where(use_start, 0.0, best_from_search_alpha)
        final_uv = jax.lax.cond(use_start, lambda: uv, lambda: best_from_search_uv)
        final_aux = jax.lax.cond(use_start, lambda: aux_0, lambda: best_from_search_aux)

        return final_uv, final_energy, final_alpha, final_aux

    return vectorized_line_search


# =============================================================================
# Fused single-compile optimizer bundle
# =============================================================================


def _edge_pct_error(
    edge_diff: jnp.ndarray,
    edge_targets: jnp.ndarray,
    err_weights: jnp.ndarray,
    total_err_target: jnp.ndarray,
) -> jnp.ndarray:
    """Compute percentage geodesic distance error from undirected edge vectors.

    Parameters
    ----------
    edge_diff : jax.Array of shape (E, 2)
        Undirected edge coordinate differences ``u[ev] - u[eu]``.
    edge_targets : jax.Array of shape (E,)
        Target geodesic edge lengths.
    err_weights : jax.Array of shape (E,)
        Multiplicity weights for edges with positive targets.
    total_err_target : jax.Array
        Scalar sum of all valid positive target distances.

    Returns
    -------
    jax.Array
        Scalar percentage distance error across positive-target edges.
    """
    dists = jnp.sqrt(jnp.sum(edge_diff * edge_diff, axis=1))
    abs_err = jnp.sum(err_weights * jnp.abs(dists - edge_targets))
    return jnp.where(
        total_err_target > 0.0,
        _TOL_PCT_SCALE * abs_err / jnp.maximum(total_err_target, _GRAD_NORM_EPS),
        0.0,
    )


def _compute_convergence_state(
    os_cur: jnp.ndarray,
    has_os_cur: jnp.ndarray,
    ns_cur: jnp.ndarray,
    ts_cur: jnp.ndarray,
    energy: jnp.ndarray,
    alpha: jnp.ndarray,
    s_tol: jnp.ndarray,
    m_small: jnp.ndarray,
    t_small_lim: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Update FreeSurfer small-step counters and compute termination code.

    Parameters
    ----------
    os_cur : jax.Array
        Float32 objective energy from the previous iteration.
    has_os_cur : jax.Array
        Bool flag indicating whether ``os_cur`` is valid.
    ns_cur : jax.Array
        Int32 counter of consecutive small steps prior to this step.
    ts_cur : jax.Array
        Float32 decayed small-step counter prior to this step.
    energy : jax.Array
        Float32 objective energy after the current step.
    alpha : jax.Array
        Float32 step size chosen by the current line search.
    s_tol : jax.Array
        Float32 scaled percentage tolerance for the active smoothing level.
    m_small : jax.Array
        Int32 limit on consecutive small steps.
    t_small_lim : jax.Array
        Float32 limit on accumulated small steps.

    Returns
    -------
    ns_next : jax.Array
        Updated int32 consecutive small-step count.
    ts_next : jax.Array
        Updated float32 decayed small-step count.
    stop_reason : jax.Array
        Int32 stop-reason code in ``{0, 1, 2, 3, 4}``.
    rel_change : jax.Array
        Float32 relative reduction ``(os_cur - energy) / os_cur``.
    """
    valid_old = has_os_cur & (os_cur > 0.0)
    rel_change = jnp.where(
        valid_old,
        (os_cur - energy) / jnp.maximum(os_cur, _GRAD_NORM_EPS),
        jnp.float32(0.0),
    )
    is_small = valid_old & (rel_change < (s_tol / _TOL_PCT_SCALE))

    ns_if_valid = jnp.where(is_small, ns_cur + 1, jnp.int32(0))
    ns_next = jnp.where(valid_old, ns_if_valid, ns_cur)

    ts_decayed = jnp.maximum(jnp.float32(0.0), ts_cur - _TOTAL_SMALL_DECAY)
    ts_if_valid = jnp.where(is_small, ts_cur + 1.0, ts_decayed)
    ts_next = jnp.where(valid_old, ts_if_valid, ts_cur)

    stop_consecutive = ns_next > m_small
    stop_total = ts_next > t_small_lim
    stop_rel = (
        has_os_cur
        & (energy > 0.0)
        & (
            (_TOL_PCT_SCALE * (os_cur - energy) / jnp.maximum(energy, _GRAD_NORM_EPS))
            < s_tol
        )
    )
    stop_zero = alpha == 0.0

    stop_reason = jnp.select(
        [stop_consecutive, stop_total, stop_rel, stop_zero],
        [
            jnp.int32(_STOP_CONSECUTIVE_SMALL),
            jnp.int32(_STOP_TOTAL_SMALL),
            jnp.int32(_STOP_REL_CHANGE),
            jnp.int32(_STOP_ZERO_STEP),
        ],
        default=jnp.int32(_STOP_NONE),
    )
    return ns_next, ts_next, stop_reason, rel_change


class _FusedOptimizerBundle:
    """Single-compile fused gradient, smoothing, and pre-gathered ray optimizer.

    Holds static mesh and undirected-edge JAX arrays and lazily compiles either
    ``step`` (single iteration) or ``multi_step`` (``jax.lax.while_loop``
    across multiple iterations) keyed only by ``n_coarse_steps``, so varying
    ``(lambda_d, lambda_a, n_avg)`` across epochs and negative-area-removal
    passes never triggers XLA recompilation.

    Parameters
    ----------
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target geodesic distances.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for neighbor entries.
    faces_jax : jax.Array of shape (F, 3)
        Triangle vertex indices.
    avg_nbrs : float
        Mean number of k-ring neighbors per vertex for gradient scaling.
    undirected_edges : tuple, optional
        Precomputed undirected edge tuple ``(edge_u, edge_v, edge_targets,
        edge_weights, err_weights, total_err_target)``. Computed automatically
        from padded arrays if ``None``.
    compact_smooth : tuple, optional
        Precomputed compact smoothing tuple ``(base_neighbors, base_mask,
        overflow_dst, overflow_nbr, counts)``. If ``None``, constructed from
        ``smooth_neighbors_jax``, ``smooth_mask_jax``, and
        ``smooth_counts_jax``.
    smooth_neighbors_jax : jax.Array of shape (V, max_degree), optional
        1-ring smoothing neighbor indices used when ``compact_smooth`` is None.
    smooth_mask_jax : jax.Array of shape (V, max_degree), optional
        1-ring smoothing mask used when ``compact_smooth`` is None.
    smooth_counts_jax : jax.Array of shape (V,), optional
        1-ring vertex degree plus one used when ``compact_smooth`` is None.
    stretch_stiffening : float, default=0.0
        One-sided quartic stretch stiffening coefficient ``b >= 0``.

    Attributes
    ----------
    neighbors_jax : jax.Array
        Padded k-ring neighbor indices.
    targets_jax : jax.Array
        Padded target geodesic distances.
    mask_jax : jax.Array
        Padded neighbor validity mask.
    faces_jax : jax.Array
        Triangle face index array.
    avg_nbrs : float
        Mean number of neighbors per vertex.
    stretch_stiffening : float
        Quartic stretch stiffening factor.
    edge_u_jax, edge_v_jax : jax.Array
        Canonical undirected edge endpoint index arrays.
    edge_targets_jax, edge_weights_jax : jax.Array
        Undirected edge target lengths and optimization weights.
    err_weights_jax : jax.Array
        Undirected edge multiplicity weights for positive-target error.
    total_err_target : float
        Sum of valid positive target geodesic distances.
    bn_jax, bm_jax : jax.Array
        Dense base neighbor and mask arrays for compact Jacobi smoothing.
    od_jax, on_jax : jax.Array
        Sparse overflow destination and neighbor arrays for high-degree nodes.
    sc_jax : jax.Array
        Float32 smoothing normalization divisor per vertex.
    b_inv_et2_jax : jax.Array or None
        Precomputed ``stretch_stiffening / max(edge_targets^2, 1e-6)`` or None.
    """

    def __init__(
        self,
        neighbors_jax: jnp.ndarray,
        targets_jax: jnp.ndarray,
        mask_jax: jnp.ndarray,
        faces_jax: jnp.ndarray,
        avg_nbrs: float,
        undirected_edges: tuple | None = None,
        compact_smooth: tuple | None = None,
        smooth_neighbors_jax: jnp.ndarray | None = None,
        smooth_mask_jax: jnp.ndarray | None = None,
        smooth_counts_jax: jnp.ndarray | None = None,
        stretch_stiffening: float = 0.0,
    ) -> None:
        self.neighbors_jax = neighbors_jax
        self.targets_jax = targets_jax
        self.mask_jax = mask_jax
        self.faces_jax = faces_jax
        self.avg_nbrs = float(avg_nbrs)
        self.stretch_stiffening = float(stretch_stiffening)

        if undirected_edges is None:
            eu, ev, et, ew, err_w, tot_err = prepare_undirected_metric_edges(
                np.asarray(neighbors_jax),
                np.asarray(targets_jax),
                np.asarray(mask_jax),
            )
            self.edge_u_jax = jnp.asarray(eu)
            self.edge_v_jax = jnp.asarray(ev)
            self.edge_targets_jax = jnp.asarray(et)
            self.edge_weights_jax = jnp.asarray(ew)
            self.err_weights_jax = jnp.asarray(err_w)
            self.total_err_target = float(tot_err)
        else:
            (
                self.edge_u_jax,
                self.edge_v_jax,
                self.edge_targets_jax,
                self.edge_weights_jax,
                self.err_weights_jax,
                self.total_err_target,
            ) = undirected_edges

        if compact_smooth is not None:
            self.bn_jax, self.bm_jax, self.od_jax, self.on_jax, self.sc_jax = (
                compact_smooth
            )
        else:
            if (
                smooth_neighbors_jax is None
                or smooth_mask_jax is None
                or smooth_counts_jax is None
            ):
                raise ValueError(
                    "smooth_neighbors_jax, smooth_mask_jax, and smooth_counts_jax "
                    "must be provided when compact_smooth is None."
                )
            empty_i = jnp.empty(0, dtype=jnp.int32)
            self.bn_jax = smooth_neighbors_jax
            self.bm_jax = smooth_mask_jax
            self.od_jax = empty_i
            self.on_jax = empty_i
            self.sc_jax = jnp.asarray(smooth_counts_jax, dtype=jnp.float32)

        if self.stretch_stiffening > 0.0:
            self.b_inv_et2_jax: jnp.ndarray | None = jnp.float32(
                self.stretch_stiffening
            ) / jnp.maximum(
                self.edge_targets_jax * self.edge_targets_jax,
                _MIN_TARGET_DIST_SQ,
            )
        else:
            self.b_inv_et2_jax = None

        self._step_cache: dict[int, Callable] = {}
        self._multi_step_cache: dict[int, Callable] = {}
        self._stats_fn: Callable | None = None

    def stats(self, uv: jnp.ndarray) -> tuple[int, float]:
        """Return ``(n_flipped, pct_err)`` using deduplicated undirected edges.

        Parameters
        ----------
        uv : jax.Array of shape (V, 2)
            Current 2D vertex coordinates.

        Returns
        -------
        n_flipped : int
            Count of triangles with non-positive signed area.
        pct_err : float
            Percentage geodesic distance error across positive-target edges.
        """
        if self._stats_fn is None:
            faces_j = self.faces_jax
            eu_j = self.edge_u_jax
            ev_j = self.edge_v_jax
            et_j = self.edge_targets_jax
            err_w_j = self.err_weights_jax
            tot_err = jnp.float32(self.total_err_target)

            @jax.jit
            def _stats(u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
                v0, v1, v2 = u[faces_j[:, 0]], u[faces_j[:, 1]], u[faces_j[:, 2]]
                areas = 0.5 * (
                    (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
                    - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
                )
                n_flip = jnp.sum(areas <= 0)
                diff = u[ev_j] - u[eu_j]
                pct = _edge_pct_error(diff, et_j, err_w_j, tot_err)
                return n_flip, pct

            self._stats_fn = _stats

        n_flip, pct = self._stats_fn(uv)
        return int(n_flip), float(pct)

    def _make_eval_one_step(self, n_coarse_steps: int) -> Callable[..., _RayStepResult]:
        """Build un-jitted single-step computation shared by step & multi_step.

        Parameters
        ----------
        n_coarse_steps : int
            Static number of log-spaced ray line-search candidates.

        Returns
        -------
        _eval_one_step : callable
            Traceable JAX function returning a :class:`_RayStepResult`.
        """
        faces_j = self.faces_jax
        eu_j = self.edge_u_jax
        ev_j = self.edge_v_jax
        et_j = self.edge_targets_jax
        ew_j = self.edge_weights_jax
        b_inv_et2_j = self.b_inv_et2_jax
        has_stretch = b_inv_et2_j is not None
        bn_j, bm_j, od_j, on_j, sc_j = (
            self.bn_jax,
            self.bm_jax,
            self.od_jax,
            self.on_jax,
            self.sc_jax,
        )
        avg_nbrs_f32 = jnp.float32(self.avg_nbrs)

        def _edge_jd(dists: jnp.ndarray) -> jnp.ndarray:
            delta = dists - et_j
            err2 = delta * delta
            if not has_stretch:
                return jnp.sum(ew_j * err2)
            pos_delta = jnp.maximum(delta, 0.0)
            return jnp.sum(ew_j * err2 * (1.0 + b_inv_et2_j * (pos_delta * pos_delta)))

        def _val_grad_jd(u: jnp.ndarray) -> jnp.ndarray:
            diff = u[ev_j] - u[eu_j]
            dists = jnp.sqrt(jnp.sum(diff * diff, axis=1) + _DIST_EPS_SQ)
            return _edge_jd(dists)

        def _val_grad_ja(u: jnp.ndarray) -> jnp.ndarray:
            return compute_area_energy_fs_v6(u, faces_j)

        def _eval_one_step(
            uv: jnp.ndarray,
            l_dist: jnp.ndarray,
            l_nlarea: jnp.ndarray,
            n_avg: jnp.ndarray,
            max_mm: jnp.ndarray,
            min_mm: jnp.ndarray,
        ) -> _RayStepResult:
            g_d = jax.grad(_val_grad_jd)(uv)
            g_a = jax.grad(_val_grad_ja)(uv)

            grad = l_dist * (g_d / avg_nbrs_f32) + l_nlarea * g_a
            grad_smooth = jax.lax.cond(
                n_avg > 0,
                lambda g: smooth_gradient_compact(
                    g, bn_j, bm_j, od_j, on_j, sc_j, n_avg
                ),
                lambda g: g,
                grad,
            )

            d, alphas = _build_ray_alphas(grad_smooth, max_mm, min_mm, n_coarse_steps)

            # Gather edge and triangle vectors once per step before ray evaluation
            du = uv[ev_j] - uv[eu_j]
            dd = d[ev_j] - d[eu_j]
            v0, v1, v2 = uv[faces_j[:, 0]], uv[faces_j[:, 1]], uv[faces_j[:, 2]]
            e1 = v1 - v0
            e2 = v2 - v0
            d0, d1, d2 = d[faces_j[:, 0]], d[faces_j[:, 1]], d[faces_j[:, 2]]
            dd1 = d1 - d0
            dd2 = d2 - d0

            def _eval_ray(
                alpha: jnp.ndarray,
            ) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray]]:
                diff = du - alpha * dd
                dists = jnp.sqrt(jnp.sum(diff * diff, axis=1) + _DIST_EPS_SQ)
                jd = _edge_jd(dists)
                a1 = e1 - alpha * dd1
                a2 = e2 - alpha * dd2
                areas = 0.5 * (a1[:, 0] * a2[:, 1] - a2[:, 0] * a1[:, 1])
                ratio = jnp.clip(areas, -_FS_AREA_RATIO_CLIP, _FS_AREA_RATIO_CLIP)
                ja = jnp.sum(
                    jax.nn.softplus(_FS_NEG_AREA_K * ratio) / _FS_NEG_AREA_K - ratio
                )
                return l_dist * jd + l_nlarea * ja, (jd, ja)

            energy_0, (j_d_0, j_a_0) = _eval_ray(jnp.float32(0.0))
            if _LAX_MAP_HAS_BATCH_SIZE:
                energies, (jds, jas) = jax.lax.map(
                    _eval_ray, alphas, batch_size=_RAY_BATCH_SIZE
                )
            else:
                energies, (jds, jas) = jax.vmap(_eval_ray)(alphas)

            best_idx = jnp.argmin(energies)
            best_e = energies[best_idx]
            best_a = alphas[best_idx]
            best_jd = jds[best_idx]
            best_ja = jas[best_idx]

            idx_l = jnp.maximum(best_idx - 1, 0)
            idx_r = jnp.minimum(best_idx + 1, n_coarse_steps - 1)
            a_quad = _fit_quadratic_minimum(
                alphas[idx_l],
                alphas[best_idx],
                alphas[idx_r],
                energies[idx_l],
                energies[best_idx],
                energies[idx_r],
            )
            e_quad, (jd_quad, ja_quad) = _eval_ray(a_quad)

            use_quad = e_quad < best_e
            cand_e = jnp.where(use_quad, e_quad, best_e)
            cand_a = jnp.where(use_quad, a_quad, best_a)
            cand_jd = jnp.where(use_quad, jd_quad, best_jd)
            cand_ja = jnp.where(use_quad, ja_quad, best_ja)

            use_start = energy_0 <= cand_e
            final_e = jnp.where(use_start, energy_0, cand_e)
            final_a = jnp.where(use_start, jnp.float32(0.0), cand_a)
            final_jd = jnp.where(use_start, j_d_0, cand_jd)
            final_ja = jnp.where(use_start, j_a_0, cand_ja)
            final_uv = jnp.where(use_start, uv, uv - final_a * d)

            fa1 = e1 - final_a * dd1
            fa2 = e2 - final_a * dd2
            fdiff = du - final_a * dd
            return _RayStepResult(
                uv=final_uv,
                energy=final_e,
                alpha=final_a,
                j_d=final_jd,
                j_a=final_ja,
                tri_edge1=fa1,
                tri_edge2=fa2,
                edge_diff=fdiff,
            )

        return _eval_one_step

    def step(
        self,
        uv: jnp.ndarray,
        lambda_d: float,
        lambda_a: float,
        n_avg: int,
        n_coarse_steps: int,
        max_mm: float = _DEFAULT_MAX_STEP_MM,
        min_mm: float = _DEFAULT_MIN_STEP_MM,
    ) -> _SingleStepResult:
        """Run one fused step and return stats computed from ray vectors.

        Parameters
        ----------
        uv : jax.Array of shape (V, 2)
            Current 2D vertex coordinates.
        lambda_d : float
            Metric distortion weight.
        lambda_a : float
            Nonlinear area energy weight.
        n_avg : int
            Number of Jacobi gradient-smoothing iterations.
        n_coarse_steps : int
            Number of log-spaced line-search samples (XLA compile key).
        max_mm : float, default=1000.0
            Maximum per-vertex step cap in coordinate units.
        min_mm : float, default=0.001
            Minimum mean per-vertex step floor in coordinate units.

        Returns
        -------
        _SingleStepResult
            7-field named tuple ``(uv, energy, alpha, j_d, j_a, n_flipped,
            pct_err)``.
        """
        if n_coarse_steps not in self._step_cache:
            _eval_one_step = self._make_eval_one_step(n_coarse_steps)
            et_j = self.edge_targets_jax
            err_w_j = self.err_weights_jax
            tot_err = jnp.float32(self.total_err_target)

            @jax.jit
            def _step_jit(
                u: jnp.ndarray,
                ld: jnp.ndarray,
                la: jnp.ndarray,
                na: jnp.ndarray,
                mx: jnp.ndarray,
                mn: jnp.ndarray,
            ) -> _SingleStepResult:
                res = _eval_one_step(u, ld, la, na, mx, mn)
                areas = 0.5 * (
                    res.tri_edge1[:, 0] * res.tri_edge2[:, 1]
                    - res.tri_edge2[:, 0] * res.tri_edge1[:, 1]
                )
                n_flip = jnp.sum(areas <= 0)
                pct = _edge_pct_error(res.edge_diff, et_j, err_w_j, tot_err)
                return _SingleStepResult(
                    uv=res.uv,
                    energy=res.energy,
                    alpha=res.alpha,
                    j_d=res.j_d,
                    j_a=res.j_a,
                    n_flipped=n_flip,
                    pct_err=pct,
                )

            self._step_cache[n_coarse_steps] = _step_jit

        return self._step_cache[n_coarse_steps](
            uv,
            jnp.float32(lambda_d),
            jnp.float32(lambda_a),
            jnp.int32(n_avg),
            jnp.float32(max_mm),
            jnp.float32(min_mm),
        )

    def multi_step(
        self,
        uv: jnp.ndarray,
        lambda_d: float,
        lambda_a: float,
        n_avg: int,
        n_coarse_steps: int,
        max_steps: int,
        scaled_tol: float,
        max_small: int,
        total_small_limit: float,
        nsmall_init: int,
        total_small_init: float,
        old_sse_init: float | None,
        has_old_sse_init: bool,
        max_mm: float = _DEFAULT_MAX_STEP_MM,
        min_mm: float = _DEFAULT_MIN_STEP_MM,
    ) -> _MultiStepState:
        """Run up to ``max_steps`` fused steps inside XLA ``lax.while_loop``.

        Parameters
        ----------
        uv : jax.Array of shape (V, 2)
            Initial 2D vertex coordinates.
        lambda_d : float
            Metric distortion weight.
        lambda_a : float
            Nonlinear area energy weight.
        n_avg : int
            Number of Jacobi gradient-smoothing iterations.
        n_coarse_steps : int
            Number of log-spaced line-search samples (XLA compile key).
        max_steps : int
            Maximum iterations to execute in this ``while_loop`` invocation.
        scaled_tol : float
            Smoothing-level scaled percentage convergence tolerance.
        max_small : int
            Maximum allowed consecutive small steps before stopping.
        total_small_limit : float
            Maximum accumulated decayed small-step count before stopping.
        nsmall_init : int
            Initial consecutive small-step count.
        total_small_init : float
            Initial accumulated decayed small-step count.
        old_sse_init : float or None
            Objective energy from the step immediately preceding this call.
        has_old_sse_init : bool
            Whether ``old_sse_init`` is valid for relative-change checks.
        max_mm : float, default=1000.0
            Maximum per-vertex step cap in coordinate units.
        min_mm : float, default=0.001
            Minimum mean per-vertex step floor in coordinate units.

        Returns
        -------
        _MultiStepState
            12-field named tuple ``(uv, steps_done, nsmall, total_small,
            old_sse, has_old_sse, stop_reason, last_energy, last_alpha,
            last_jd, last_ja, last_rel_change)``.
        """
        if n_coarse_steps not in self._multi_step_cache:
            _eval_one_step = self._make_eval_one_step(n_coarse_steps)

            @jax.jit
            def _multi_step_jit(
                u_init: jnp.ndarray,
                ld: jnp.ndarray,
                la: jnp.ndarray,
                na: jnp.ndarray,
                mx: jnp.ndarray,
                mn: jnp.ndarray,
                m_steps: jnp.ndarray,
                s_tol: jnp.ndarray,
                m_small: jnp.ndarray,
                t_small_lim: jnp.ndarray,
                ns_init: jnp.ndarray,
                ts_init: jnp.ndarray,
                os_init: jnp.ndarray,
                has_os_init: jnp.ndarray,
            ) -> _MultiStepState:
                def cond_fn(state: _MultiStepState) -> jnp.ndarray:
                    return (state.steps_done < m_steps) & (
                        state.stop_reason == _STOP_NONE
                    )

                def body_fn(state: _MultiStepState) -> _MultiStepState:
                    step_res = _eval_one_step(state.uv, ld, la, na, mx, mn)
                    ns_next, ts_next, stop_reason, rel_change = (
                        _compute_convergence_state(
                            state.old_sse,
                            state.has_old_sse,
                            state.nsmall,
                            state.total_small,
                            step_res.energy,
                            step_res.alpha,
                            s_tol,
                            m_small,
                            t_small_lim,
                        )
                    )
                    return _MultiStepState(
                        uv=step_res.uv,
                        steps_done=state.steps_done + 1,
                        nsmall=ns_next,
                        total_small=ts_next,
                        old_sse=step_res.energy,
                        has_old_sse=jnp.bool_(True),
                        stop_reason=stop_reason,
                        last_energy=step_res.energy,
                        last_alpha=step_res.alpha,
                        last_jd=step_res.j_d,
                        last_ja=step_res.j_a,
                        last_rel_change=rel_change,
                    )

                init_state = _MultiStepState(
                    uv=u_init,
                    steps_done=jnp.int32(0),
                    nsmall=ns_init,
                    total_small=ts_init,
                    old_sse=os_init,
                    has_old_sse=has_os_init,
                    stop_reason=jnp.int32(_STOP_NONE),
                    last_energy=jnp.float32(0.0),
                    last_alpha=jnp.float32(0.0),
                    last_jd=jnp.float32(0.0),
                    last_ja=jnp.float32(0.0),
                    last_rel_change=jnp.float32(0.0),
                )
                return jax.lax.while_loop(cond_fn, body_fn, init_state)

            self._multi_step_cache[n_coarse_steps] = _multi_step_jit

        return self._multi_step_cache[n_coarse_steps](
            uv,
            jnp.float32(lambda_d),
            jnp.float32(lambda_a),
            jnp.int32(n_avg),
            jnp.float32(max_mm),
            jnp.float32(min_mm),
            jnp.int32(max_steps),
            jnp.float32(scaled_tol),
            jnp.int32(max_small),
            jnp.float32(total_small_limit),
            jnp.int32(nsmall_init),
            jnp.float32(total_small_init),
            jnp.float32(old_sse_init if old_sse_init is not None else 0.0),
            jnp.bool_(has_old_sse_init),
        )


def _get_optimizer_bundle(
    neighbors_jax: jnp.ndarray,
    targets_jax: jnp.ndarray,
    mask_jax: jnp.ndarray,
    faces_jax: jnp.ndarray,
    smooth_neighbors_jax: jnp.ndarray,
    smooth_mask_jax: jnp.ndarray,
    smooth_counts_jax: jnp.ndarray,
    avg_nbrs: float,
    optimizer_bundle: _FusedOptimizerBundle | None = None,
) -> _FusedOptimizerBundle:
    """Return existing optimizer bundle or construct one from standalone arrays.

    Parameters
    ----------
    neighbors_jax : jax.Array of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets_jax : jax.Array of shape (V, max_neighbors)
        Target geodesic distances.
    mask_jax : jax.Array of shape (V, max_neighbors)
        Boolean validity mask for neighbor entries.
    faces_jax : jax.Array of shape (F, 3)
        Triangle vertex indices.
    smooth_neighbors_jax : jax.Array of shape (V, max_degree)
        1-ring smoothing neighbor indices.
    smooth_mask_jax : jax.Array of shape (V, max_degree)
        1-ring smoothing validity mask.
    smooth_counts_jax : jax.Array of shape (V,)
        Vertex 1-ring degrees plus one.
    avg_nbrs : float
        Average number of k-ring neighbors per vertex.
    optimizer_bundle : _FusedOptimizerBundle, optional
        Pre-built bundle to reuse when available.

    Returns
    -------
    _FusedOptimizerBundle
        Reusable fused optimizer instance.
    """
    if optimizer_bundle is not None:
        return optimizer_bundle
    return _FusedOptimizerBundle(
        neighbors_jax=neighbors_jax,
        targets_jax=targets_jax,
        mask_jax=mask_jax,
        faces_jax=faces_jax,
        avg_nbrs=avg_nbrs,
        smooth_neighbors_jax=smooth_neighbors_jax,
        smooth_mask_jax=smooth_mask_jax,
        smooth_counts_jax=smooth_counts_jax,
    )
