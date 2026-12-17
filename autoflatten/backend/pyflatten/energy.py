"""Energy, area, and spring operators for cortical surface flattening.

Implements the FreeSurfer-style objective components used by PyFlatten:

1. **Metric distortion energy** (``J_d``): Preserves geodesic distances
   across each vertex's k-ring neighborhood, with deduplicated undirected
   edge weighting, optional boundary-degree balancing, length-power scaling,
   and one-sided stretch stiffening.
2. **Nonlinear area energy** (``J_a``): FreeSurfer v6.0.0 log-softplus penalty
   on signed 2D triangle area that smoothly penalizes compressed and inverted
   (flipped) triangles.
3. **Surface geometry and spring utilities**: 2D signed and negative area
   queries, 3D triangle surface area, flipped-triangle vertex detection, and
   1-ring spring displacement toward neighbor centroids.

Backward-compatible re-exports of metric padding and Jacobi gradient
smoothing utilities are included via ``__all__``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ...distance import prepare_metric_data
from ._smoothing import (
    _smooth_gradient_dynamic,
    _unique_directed_edges,
    prepare_compact_smoothing_data,
    prepare_smoothing_data,
    smooth_gradient,
    smooth_gradient_compact,
    smooth_gradient_once,
)

__all__ = [
    "_smooth_gradient_dynamic",
    "_unique_directed_edges",
    "compute_2d_areas",
    "compute_3d_surface_area",
    "compute_3d_surface_area_jax",
    "compute_area_energy_fs_v6",
    "compute_metric_energy",
    "compute_spring_displacement",
    "compute_undirected_metric_energy",
    "get_vertices_with_negative_area",
    "prepare_compact_smoothing_data",
    "prepare_metric_data",
    "prepare_smoothing_data",
    "prepare_undirected_metric_edges",
    "smooth_gradient",
    "smooth_gradient_compact",
    "smooth_gradient_once",
]

_EDGE_KEY_SHIFT_BITS = 32
_MIN_DEGREE_CLAMP = 1.0
_MAX_DEGREE_BOOST = 2.0
_MIN_LENGTH_POWER_TARGET = 0.25

_DIST_EPS_SQ = 1e-12
_MIN_TARGET_DIST_SQ = 1e-6

_FS_NEG_AREA_K = 10.0
_FS_MAX_NEG_RATIO_NUMERATOR = 400.0

_CENTROID_DIVISOR_MIN = 1


def _compute_boundary_degree_boost(
    edge_u: np.ndarray,
    edge_v: np.ndarray,
    weights: np.ndarray,
    n_vertices: int,
) -> np.ndarray:
    """Compute symmetric per-edge boost factors for under-constrained vertices.

    Boosts edges incident to vertices (typically on or near the patch
    boundary) whose weighted topological degree ``D_v`` lies below the mesh
    median.

    Parameters
    ----------
    edge_u : ndarray of shape (E,) of int32
        Canonical first endpoint index for each undirected edge.
    edge_v : ndarray of shape (E,) of int32
        Canonical second endpoint index for each undirected edge.
    weights : ndarray of shape (E,) of float64
        Baseline undirected edge multiplicities before degree balancing.
    n_vertices : int
        Total number of vertices ``V`` in the mesh.

    Returns
    -------
    boost_edges : ndarray of shape (E,) of float64
        Per-edge multiplicative boost ``boost_v[u] * boost_v[v]``, where
        ``boost_v = min(2.0, sqrt(median(D) / max(D_v, 1.0)))`` for vertices
        with ``D_v < median(D)`` and ``1.0`` otherwise.
    """
    if len(edge_u) == 0:
        return np.empty(0, dtype=np.float64)

    n_verts = max(n_vertices, int(max(edge_u.max(), edge_v.max())) + 1)
    incident_degree = np.bincount(
        edge_u, weights=weights, minlength=n_verts
    ) + np.bincount(edge_v, weights=weights, minlength=n_verts)
    positive_degrees = incident_degree[incident_degree > 0]
    if positive_degrees.size == 0:
        return np.ones(len(edge_u), dtype=np.float64)

    median_degree = float(np.median(positive_degrees))
    vertex_boost = np.where(
        incident_degree < median_degree,
        np.sqrt(median_degree / np.maximum(incident_degree, _MIN_DEGREE_CLAMP)),
        1.0,
    )
    vertex_boost = np.minimum(vertex_boost, _MAX_DEGREE_BOOST)
    return vertex_boost[edge_u] * vertex_boost[edge_v]


def prepare_undirected_metric_edges(
    neighbors: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
    boundary_degree_balance: bool = False,
    metric_length_power: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Deduplicate symmetric directed k-ring pairs into weighted undirected edges.

    Because mesh shortest-path distances are symmetric (``d_ij == d_ji``),
    collapsing ``(i, j)`` and ``(j, i)`` into a single canonical edge
    ``(min(i, j), max(i, j))`` with multiplicity weight ``1`` or ``2``
    preserves the exact metric energy ``J_d`` and its gradient while halving
    memory traffic.

    Optionally applies static topological boundary-degree balancing (before
    length scaling so dense sulcal/gyral regions are not downweighted) and
    ``L_e^{-p}`` spring-length scaling while preserving ``mean(edge_weights)``.

    Parameters
    ----------
    neighbors : ndarray of shape (V, max_neighbors)
        Padded neighbor vertex indices.
    targets : ndarray of shape (V, max_neighbors)
        Target geodesic distances corresponding to ``neighbors``.
    mask : ndarray of shape (V, max_neighbors)
        Boolean validity mask (True where neighbor entry is valid).
    boundary_degree_balance : bool, default=False
        If True, boost under-constrained vertices whose topological incident
        multiplicity ``D_v`` is below the mesh median by
        ``min(2.0, sqrt(median(D) / max(D_v, 1)))``.
    metric_length_power : float, default=0.0
        Exponent ``p`` in ``max(L_e, 0.25)^{-p}`` static spring weighting.

    Returns
    -------
    edge_u : ndarray of shape (E,) of int32
        Canonical first vertex index (``edge_u <= edge_v``).
    edge_v : ndarray of shape (E,) of int32
        Canonical second vertex index.
    edge_targets : ndarray of shape (E,) of float32
        Target geodesic distances ``L_e``.
    edge_weights : ndarray of shape (E,) of float32
        Static edge weights for metric energy (raw multiplicity ``1.0`` or
        ``2.0`` when ``boundary_degree_balance=False`` and
        ``metric_length_power=0.0``).
    err_weights : ndarray of shape (E,) of float32
        Raw multiplicity weights counting only entries with ``target > 0``.
    total_err_target : float
        Sum of all valid positive target distances (denominator for ``%err``).

    Notes
    -----
    Undirected pairs are packed into 64-bit integer keys ``(u << 32) | v``,
    which assumes vertex indices fit in unsigned 32-bit integers
    (``< 2**32``).

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    n_verts = len(neighbors)
    src_idx, col_idx = np.nonzero(mask)
    if src_idx.size == 0:
        empty_i = np.empty(0, dtype=np.int32)
        empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f, empty_f, empty_f, 0.0

    dst_idx = neighbors[src_idx, col_idx]
    tgt_vals = targets[src_idx, col_idx]

    u = np.minimum(src_idx, dst_idx).astype(np.int64)
    v = np.maximum(src_idx, dst_idx).astype(np.int64)
    keys = (u << _EDGE_KEY_SHIFT_BITS) | v

    order = np.argsort(keys)
    keys_sorted = keys[order]
    u_sorted = u[order]
    v_sorted = v[order]
    targets_sorted = tgt_vals[order]

    is_new_edge = np.empty(len(keys_sorted), dtype=bool)
    is_new_edge[0] = True
    is_new_edge[1:] = keys_sorted[1:] != keys_sorted[:-1]
    group_starts = np.flatnonzero(is_new_edge)

    edge_u = u_sorted[group_starts].astype(np.int32)
    edge_v = v_sorted[group_starts].astype(np.int32)
    edge_targets = targets_sorted[group_starts].astype(np.float32)
    raw_edge_weights = np.diff(np.append(group_starts, len(keys_sorted))).astype(
        np.float64
    )

    if boundary_degree_balance or metric_length_power != 0.0:
        weights = raw_edge_weights.copy()
        if boundary_degree_balance and n_verts > 0:
            weights *= _compute_boundary_degree_boost(edge_u, edge_v, weights, n_verts)
        if metric_length_power != 0.0:
            weights *= np.maximum(
                edge_targets.astype(np.float64), _MIN_LENGTH_POWER_TARGET
            ) ** (-float(metric_length_power))
        mean_weight = float(np.mean(weights))
        if mean_weight > 0.0:
            weights *= float(np.mean(raw_edge_weights)) / mean_weight
        edge_weights = weights.astype(np.float32)
    else:
        edge_weights = raw_edge_weights.astype(np.float32)

    pos_mask = (targets_sorted > 0).astype(np.float32)
    err_weights = np.add.reduceat(pos_mask, group_starts).astype(np.float32)
    total_err_target = float(targets_sorted[targets_sorted > 0].sum())

    return edge_u, edge_v, edge_targets, edge_weights, err_weights, total_err_target


@jax.jit
def compute_undirected_metric_energy(
    uv: jnp.ndarray,
    edge_u: jnp.ndarray,
    edge_v: jnp.ndarray,
    edge_targets: jnp.ndarray,
    edge_weights: jnp.ndarray,
    stretch_stiffening: float = 0.0,
) -> jnp.ndarray:
    """Compute metric energy on deduplicated undirected edges (JIT-compiled).

    Evaluates the weighted metric distortion energy ``J_d`` with optional
    one-sided stretch stiffening::

        sum_e w_e * (d_e - L_e)^2
            * [1 + b * (max(0, d_e - L_e) / max(L_e, 1e-3))^2]

    where ``d_e = sqrt(||uv[v] - uv[u]||^2 + 1e-12)`` and ``b`` is
    ``stretch_stiffening``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Current 2D vertex positions.
    edge_u : ndarray of shape (E,)
        Canonical first vertex index for each undirected edge.
    edge_v : ndarray of shape (E,)
        Canonical second vertex index for each undirected edge.
    edge_targets : ndarray of shape (E,)
        Target geodesic distances ``L_e``.
    edge_weights : ndarray of shape (E,)
        Static edge weights ``w_e`` returned by
        ``prepare_undirected_metric_edges``.
    stretch_stiffening : float, default=0.0
        One-sided quadratic stiffening coefficient ``b`` applied only to
        stretched edges (``d_e > L_e``).

    Returns
    -------
    energy : ndarray of shape ()
        Scalar metric distortion energy ``J_d`` (unnormalized sum).

    Notes
    -----
    The one-sided stretch multiplier is strictly convex and
    ``C^2``-continuous at ``d_e = L_e``, leaving compressed edges
    (``d_e <= L_e``) unaffected.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    diff = uv[edge_v] - uv[edge_u]
    dists = jnp.sqrt(jnp.sum(diff * diff, axis=1) + _DIST_EPS_SQ)
    delta = dists - edge_targets
    err2 = delta * delta
    pos_delta = jnp.maximum(delta, 0.0)
    inv_et2 = 1.0 / jnp.maximum(edge_targets * edge_targets, _MIN_TARGET_DIST_SQ)
    b = jnp.float32(stretch_stiffening)
    return jnp.sum(edge_weights * err2 * (1.0 + b * (pos_delta * pos_delta) * inv_et2))


@jax.jit
def compute_metric_energy(
    uv: jnp.ndarray,
    neighbors: jnp.ndarray,
    targets: jnp.ndarray,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Compute metric distortion energy ``J_d`` on padded k-rings (JIT-compiled).

    Evaluates ``J_d = sum_i sum_{n in N(i)} (d_in - d_in^0)^2`` using a small
    epsilon inside the square root to preserve finite gradients at zero
    edge length.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Current 2D vertex positions.
    neighbors : ndarray of shape (V, max_neighbors)
        Padded neighbor indices (from ``prepare_metric_data``).
    targets : ndarray of shape (V, max_neighbors)
        Target geodesic distances.
    mask : ndarray of shape (V, max_neighbors)
        Boolean validity mask (True where neighbor entry is valid).

    Returns
    -------
    energy : ndarray of shape ()
        Scalar metric distortion energy summed across all valid neighbor
        pairs without normalization.

    Notes
    -----
    Matches FreeSurfer's unnormalized raw sum convention rather than dividing
    by vertex or neighbor count.

    References
    ----------
    FreeSurfer ``mrisurf.c`` (``mrisComputeDistanceError`` / metric SSE).

    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    neighbor_pos = uv[neighbors]
    vertex_pos = uv[:, None, :]

    diff = neighbor_pos - vertex_pos
    current_dists = jnp.sqrt(jnp.sum(diff**2, axis=2) + _DIST_EPS_SQ)

    errors = jnp.where(mask, (current_dists - targets) ** 2, 0.0)
    return jnp.sum(errors)


@jax.jit
def _signed_triangle_areas_2d(uv: jnp.ndarray, faces: jnp.ndarray) -> jnp.ndarray:
    """Compute signed 2D areas for each mesh triangle (JIT-compiled).

    Positive areas indicate counter-clockwise (CCW) orientation; negative
    areas indicate clockwise (flipped) triangles.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D vertex positions.
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    signed_areas : ndarray of shape (F,)
        Signed 2D area for each triangle.
    """
    tri_verts = uv[faces]
    v0, v1, v2 = tri_verts[:, 0], tri_verts[:, 1], tri_verts[:, 2]
    return 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )


@jax.jit
def compute_area_energy_fs_v6(
    uv: jnp.ndarray,
    faces: jnp.ndarray,
    neg_area_k: float = _FS_NEG_AREA_K,
) -> jnp.ndarray:
    """Compute FreeSurfer v6.0.0 log-softplus area energy (JIT-compiled).

    Evaluates ``sum_t [log(1 + exp(k * A_t)) / k - A_t]`` on raw signed
    triangle areas ``A_t``, approaching zero for positive areas and growing
    linearly for negative (flipped) triangle areas.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Current 2D vertex positions.
    faces : ndarray of shape (F, 3)
        Triangle face indices.
    neg_area_k : float, default=10.0
        Sigmoid steepness parameter (FreeSurfer ``NEG_AREA_K``).

    Returns
    -------
    energy : ndarray of shape ()
        Scalar area energy summed over all triangles without normalization.

    Notes
    -----
    For cortical patches, FreeSurfer sets ``area_scale = 1.0`` and uses raw
    signed triangle area directly as the ratio argument, clipped to
    ``[-400.0 / neg_area_k, 400.0 / neg_area_k]`` (``MAX_NEG_RATIO = 40`` at
    ``k = 10``) to prevent overflow before calling ``jax.nn.softplus``.

    References
    ----------
    FreeSurfer ``mrisurf.c:10213-10273`` (``mrisComputeNonlinearAreaSSE``).

    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    ratio = _signed_triangle_areas_2d(uv, faces)
    max_neg_ratio = _FS_MAX_NEG_RATIO_NUMERATOR / neg_area_k
    ratio = jnp.clip(ratio, -max_neg_ratio, max_neg_ratio)
    error = jax.nn.softplus(neg_area_k * ratio) / neg_area_k - ratio
    return jnp.sum(error)


# =============================================================================
# Surface Area Computation Functions
# =============================================================================


@jax.jit
def compute_3d_surface_area_jax(
    vertices: jnp.ndarray, faces: jnp.ndarray
) -> jnp.ndarray:
    """Compute total surface area of a 3D mesh (JIT-compiled).

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        3D vertex coordinates.
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    area : ndarray of shape ()
        Scalar total 3D surface area summed over all triangles.
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = jnp.cross(v1 - v0, v2 - v0)
    areas = 0.5 * jnp.linalg.norm(cross, axis=1)
    return jnp.sum(areas)


def compute_3d_surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute total surface area of a 3D mesh.

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        3D vertex coordinates.
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    area : float
        Total 3D surface area as a Python float.

    Notes
    -----
    Wrapper around ``compute_3d_surface_area_jax`` that converts NumPy inputs
    via ``jnp.asarray`` and returns a Python ``float``.
    """
    return float(compute_3d_surface_area_jax(jnp.asarray(vertices), jnp.asarray(faces)))


@jax.jit
def compute_2d_areas(
    uv: jnp.ndarray, faces: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute 2D signed total area and negative area magnitude (JIT-compiled).

    Computes the values needed for FreeSurfer's area-preserving scaling
    formula ``scale = sqrt(orig_area / (total_area + neg_area))``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D vertex positions.
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    total_area : ndarray of shape ()
        Sum of signed triangle areas (can be smaller than the sum of positive
        areas when flipped triangles exist).
    neg_area : ndarray of shape ()
        Sum of ``|signed_area|`` over flipped (negative-area) triangles only.

    Notes
    -----
    Because ``total_area = pos_area - neg_area``, the FreeSurfer scaling
    denominator ``total_area + neg_area`` equals ``pos_area``, the sum of
    positive (non-flipped) triangle areas.

    References
    ----------
    FreeSurfer ``mrisurf.c:6260-6264``.
    """
    signed_areas = _signed_triangle_areas_2d(uv, faces)

    total_area = jnp.sum(signed_areas)
    neg_area = jnp.sum(jnp.abs(jnp.minimum(signed_areas, 0.0)))

    return total_area, neg_area


@jax.jit
def get_vertices_with_negative_area(uv: jnp.ndarray, faces: jnp.ndarray) -> jnp.ndarray:
    """Identify vertices involved in flipped (negative-area) triangles (JIT-compiled).

    Supports FreeSurfer's boundary handling rule ``v->border && !v->neg`` so
    spring smoothing skips only boundary vertices that are not incident to
    flipped triangles.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D vertex positions.
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    has_neg_area : ndarray of shape (V,) of bool
        Boolean mask where True indicates that the vertex belongs to at least
        one triangle with strictly negative signed 2D area.

    Notes
    -----
    Accumulates per-face negative-area indicators onto vertices via
    ``float32`` scatter-add before thresholding ``count > 0``.

    References
    ----------
    FreeSurfer ``mrisurf.c:22094``.
    """
    signed_areas = _signed_triangle_areas_2d(uv, faces)
    is_flipped = (signed_areas < 0).astype(jnp.float32)

    n_vertices = uv.shape[0]
    has_neg_count = jnp.zeros(n_vertices, dtype=jnp.float32)

    has_neg_count = has_neg_count.at[faces[:, 0]].add(is_flipped)
    has_neg_count = has_neg_count.at[faces[:, 1]].add(is_flipped)
    has_neg_count = has_neg_count.at[faces[:, 2]].add(is_flipped)

    return has_neg_count > 0


@jax.jit
def compute_spring_displacement(
    uv: jnp.ndarray,
    neighbors: jnp.ndarray,
    mask: jnp.ndarray,
    counts: jnp.ndarray,
    skip_mask: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Compute spring displacement toward 1-ring centroids (JIT-compiled).

    Computes the direct FreeSurfer-style Laplacian spring displacement
    ``centroid - uv`` toward each vertex's 1-ring neighbor centroid rather than
    an energy gradient.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D vertex positions.
    neighbors : ndarray of shape (V, max_degree)
        Padded 1-ring neighbor indices.
    mask : ndarray of shape (V, max_degree)
        Boolean validity mask for ``neighbors``.
    counts : ndarray of shape (V,)
        Self-inclusive neighbor counts (``degree + 1``, matching
        ``prepare_smoothing_data``).
    skip_mask : ndarray of shape (V,), optional
        Boolean mask of vertices to freeze; vertices marked True receive zero
        displacement.

    Returns
    -------
    displacement : ndarray of shape (V, 2)
        Displacement vectors pointing from each vertex toward its 1-ring
        neighbor centroid.

    Notes
    -----
    The neighbor count ``n_neighbors = counts - 1`` is clamped below by
    ``_CENTROID_DIVISOR_MIN`` (1) to prevent division by zero on isolated
    vertices.

    References
    ----------
    FreeSurfer ``mrisurf.c:7904-7928`` (``mrisComputeSpringTerm``),
    ``mrisurf.c:22059``, and ``mrisurf.c:22094``.
    """
    neighbor_pos = uv[neighbors]
    masked_pos = jnp.where(mask[:, :, None], neighbor_pos, 0.0)

    n_neighbors = counts - 1
    centroids = jnp.sum(masked_pos, axis=1) / jnp.maximum(
        n_neighbors[:, None], _CENTROID_DIVISOR_MIN
    )
    displacement = centroids - uv

    if skip_mask is not None:
        displacement = jnp.where(skip_mask[:, None], 0.0, displacement)

    return displacement
