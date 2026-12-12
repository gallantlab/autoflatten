"""Energy functions for surface flattening optimization.

Implements the FreeSurfer energy functional with two components:
1. J_d: Metric distortion energy (preserve distances to neighbors)
2. J_a: Nonlinear area energy using sigmoid weighting (penalize flipped triangles)

The area energy uses FreeSurfer's sigmoid approach where:
- w_i = 1 / (1 + exp(k * ratio_i)) is high for flipped/small triangles
- Energy = sum(w_i * (area_i - original_area_i)^2)
"""

import jax
import jax.numpy as jnp
import numpy as np


def prepare_metric_data(k_rings, target_distances):
    """Prepare padded arrays for vectorized metric energy computation.

    Converts ragged k_rings and target_distances to rectangular arrays
    with masking. Call this once before optimization.

    Parameters
    ----------
    k_rings : list of ndarray
        k_rings[i] contains neighbor indices for vertex i
    target_distances : list of ndarray
        Target distances for each vertex's neighbors

    Returns
    -------
    neighbors_padded : ndarray of shape (V, max_neighbors)
        Int array of neighbor indices
    targets_padded : ndarray of shape (V, max_neighbors)
        Float array of target distances
    mask : ndarray of shape (V, max_neighbors)
        Bool array (True where valid)
    """
    n_vertices = len(k_rings)
    max_neighbors = max(len(kr) for kr in k_rings)

    # Initialize with zeros (index 0 is valid, will be masked)
    neighbors_padded = np.zeros((n_vertices, max_neighbors), dtype=np.int32)
    targets_padded = np.zeros((n_vertices, max_neighbors), dtype=np.float64)
    mask = np.zeros((n_vertices, max_neighbors), dtype=bool)

    for i, (kr, td) in enumerate(zip(k_rings, target_distances)):
        n = len(kr)
        neighbors_padded[i, :n] = kr
        targets_padded[i, :n] = td
        mask[i, :n] = True

    return neighbors_padded, targets_padded, mask


def prepare_undirected_metric_edges(
    neighbors,
    targets,
    mask,
    boundary_degree_balance: bool = False,
    metric_length_power: float = 0.0,
):
    """Deduplicate symmetric directed k-ring pairs into weighted undirected edges.

    Because mesh shortest-path distances are symmetric (``d_ij == d_ji``),
    collapsing ``(i, j)`` and ``(j, i)`` into a single canonical edge
    ``(min(i, j), max(i, j))`` with multiplicity weight ``1`` or ``2`` preserves
    the exact metric energy ``J_d`` and its gradient while cutting memory traffic.

    Optionally applies static topological boundary-degree balancing (before any
    length scaling so dense sulcal/gyral triangles are not downweighted) and
    ``L_e^{-p}`` spring-length scaling while preserving ``mean(edge_weights)``.

    Parameters
    ----------
    neighbors : ndarray of shape (V, max_neighbors)
        Padded neighbor indices.
    targets : ndarray of shape (V, max_neighbors)
        Target geodesic distances.
    mask : ndarray of shape (V, max_neighbors)
        Boolean validity mask.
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
        Target geodesic distances.
    edge_weights : ndarray of shape (E,) of float32
        Static edge weight for metric energy (raw multiplicity 1.0 or 2.0 when
        ``boundary_degree_balance=False`` and ``metric_length_power=0.0``).
    err_weights : ndarray of shape (E,) of float32
        Raw multiplicity weight counting only entries with ``target > 0``.
    total_err_target : float
        Sum of all valid positive target distances (denominator for ``%err``).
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
    keys = (u << 32) | v

    order = np.argsort(keys)
    keys_s = keys[order]
    u_s = u[order]
    v_s = v[order]
    t_s = tgt_vals[order]

    is_new = np.empty(len(keys_s), dtype=bool)
    is_new[0] = True
    is_new[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.flatnonzero(is_new)

    edge_u = u_s[starts].astype(np.int32)
    edge_v = v_s[starts].astype(np.int32)
    edge_targets = t_s[starts].astype(np.float32)
    raw_ew = np.diff(np.append(starts, len(keys_s))).astype(np.float64)

    if boundary_degree_balance or metric_length_power != 0.0:
        w = raw_ew.copy()
        if boundary_degree_balance and n_verts > 0:
            n_v = max(n_verts, int(max(edge_u.max(), edge_v.max())) + 1)
            deg_top = np.bincount(edge_u, weights=w, minlength=n_v) + np.bincount(
                edge_v, weights=w, minlength=n_v
            )
            pos_deg = deg_top[deg_top > 0]
            if pos_deg.size > 0:
                med_deg = float(np.median(pos_deg))
                boost_v = np.where(
                    deg_top < med_deg,
                    np.sqrt(med_deg / np.maximum(deg_top, 1.0)),
                    1.0,
                )
                boost_v = np.minimum(boost_v, 2.0)
                w *= boost_v[edge_u] * boost_v[edge_v]
        if metric_length_power != 0.0:
            w *= np.maximum(edge_targets.astype(np.float64), 0.25) ** (
                -float(metric_length_power)
            )
        mean_w = float(np.mean(w))
        if mean_w > 0.0:
            w *= float(np.mean(raw_ew)) / mean_w
        edge_weights = w.astype(np.float32)
    else:
        edge_weights = raw_ew.astype(np.float32)

    pos_mask = (t_s > 0).astype(np.float32)
    err_weights = np.add.reduceat(pos_mask, starts).astype(np.float32)
    total_err_target = float(t_s[t_s > 0].sum())

    return edge_u, edge_v, edge_targets, edge_weights, err_weights, total_err_target


@jax.jit
def compute_undirected_metric_energy(
    uv,
    edge_u,
    edge_v,
    edge_targets,
    edge_weights,
    stretch_stiffening=0.0,
):
    """Compute metric energy J_d on deduplicated undirected edges with optional stretch stiffening.

    Evaluates::

        sum_e w_e * (d_e - L_e)^2 * [1 + b * (max(0, d_e - L_e) / max(L_e, 1e-3))^2]

    which is strictly convex and C^2-continuous at ``d_e = L_e``.
    """
    diff = uv[edge_v] - uv[edge_u]
    dists = jnp.sqrt(jnp.sum(diff * diff, axis=1) + 1e-12)
    delta = dists - edge_targets
    err2 = delta * delta
    pos_delta = jnp.maximum(delta, 0.0)
    inv_et2 = 1.0 / jnp.maximum(edge_targets * edge_targets, 1e-6)
    b = jnp.float32(stretch_stiffening)
    return jnp.sum(edge_weights * err2 * (1.0 + b * (pos_delta * pos_delta) * inv_et2))


@jax.jit
def compute_metric_energy(uv, neighbors, targets, mask):
    """Compute metric distortion energy J_d (vectorized, JIT-compiled).

    J_d = sum_i sum_{n in N(i)} (d_in^t - d_in^0)^2

    Note: Returns raw sum without normalization (FreeSurfer-style).

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Current 2D vertex positions
    neighbors : ndarray of shape (V, max_neighbors)
        Neighbor indices (from prepare_metric_data)
    targets : ndarray of shape (V, max_neighbors)
        Target distances
    mask : ndarray of shape (V, max_neighbors)
        Bool array (True where valid)

    Returns
    -------
    float
        Scalar energy value
    """
    # Note: n_vertices was previously used for normalization but is no longer
    # needed with FreeSurfer-style raw sum. Line kept for clarity about what
    # changed from the original normalized version.

    # Get neighbor positions: (V, max_neighbors, 2)
    neighbor_pos = uv[neighbors]

    # Current vertex positions expanded: (V, 1, 2)
    vertex_pos = uv[:, None, :]

    # Compute distances: (V, max_neighbors)
    # Use safe norm to avoid NaN gradients when distance is 0
    diff = neighbor_pos - vertex_pos
    current_dists = jnp.sqrt(jnp.sum(diff**2, axis=2) + 1e-12)

    # Squared error with masking
    errors = jnp.where(mask, (current_dists - targets) ** 2, 0.0)

    # Sum without normalization (FreeSurfer-style raw sum)
    return jnp.sum(errors)


@jax.jit
def compute_area_energy_fs_v6(uv, faces, neg_area_k=10.0):
    """FreeSurfer v6.0.0 style log-softplus area energy.

    Uses the exact FreeSurfer formula:
    - Uses raw signed area (not area/orig_area ratio)
    - Log-softplus penalty: log(1 + exp(k*A))/k - A
    - Approaches 0 for positive areas, grows linearly for negative

    Reference: mrisurf.c:10213-10273 (mrisComputeNonlinearAreaSSE)

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Current 2D vertex positions
    faces : ndarray of shape (T, 3)
        Triangle indices
    neg_area_k : float
        Steepness of sigmoid (default 10.0, from FreeSurfer NEG_AREA_K)

    Returns
    -------
    float
        Scalar energy value (sum over all triangles, no normalization)
    """
    # Compute signed areas of triangles in 2D
    tri_verts = uv[faces]  # (T, 3, 2)
    v0, v1, v2 = tri_verts[:, 0], tri_verts[:, 1], tri_verts[:, 2]

    # Signed area = 0.5 * ((v1-v0) x (v2-v0))
    signed_areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )

    # FreeSurfer uses raw signed area as ratio (for patches, area_scale=1.0)
    ratio = signed_areas

    # Clamp to prevent numerical issues (MAX_NEG_RATIO = 400/k = 40 with k=10)
    max_neg_ratio = 400.0 / neg_area_k
    ratio = jnp.clip(ratio, -max_neg_ratio, max_neg_ratio)

    # Log-softplus penalty: log(1 + exp(k*x))/k - x
    # jax.nn.softplus(x) = log(1 + exp(x)) is numerically stable
    error = jax.nn.softplus(neg_area_k * ratio) / neg_area_k - ratio

    # FreeSurfer doesn't normalize by number of triangles
    return jnp.sum(error)


# =============================================================================
# Surface Area Computation Functions
# =============================================================================


@jax.jit
def compute_3d_surface_area_jax(
    vertices: jnp.ndarray, faces: jnp.ndarray
) -> jnp.ndarray:
    """Compute total surface area of 3D mesh (JIT-compiled).

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        3D vertex coordinates
    faces : ndarray of shape (F, 3)
        Triangle face indices

    Returns
    -------
    float
        Total surface area
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = jnp.cross(v1 - v0, v2 - v0)
    areas = 0.5 * jnp.linalg.norm(cross, axis=1)
    return jnp.sum(areas)


def compute_3d_surface_area(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute total surface area of 3D mesh.

    Wrapper that calls JIT-compiled version and returns Python float.

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        3D vertex coordinates
    faces : ndarray of shape (F, 3)
        Triangle face indices

    Returns
    -------
    float
        Total surface area
    """
    return float(compute_3d_surface_area_jax(jnp.asarray(vertices), jnp.asarray(faces)))


@jax.jit
def compute_2d_areas(uv: jnp.ndarray, faces: jnp.ndarray) -> tuple:
    """Compute 2D triangle areas for area-preserving scaling (JIT-compiled).

    This computes the values needed for FreeSurfer's area-preserving scaling
    formula: scale = sqrt(orig_area / (total_area + neg_area))

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D vertex positions
    faces : ndarray of shape (F, 3)
        Triangle face indices

    Returns
    -------
    total_area : float
        Sum of signed areas (can be < sum of |areas| if triangles are flipped)
    neg_area : float
        Sum of |signed_area| for flipped triangles only

    Note
    ----
    FreeSurfer uses total_area + neg_area = sum of |all areas|, which equals
    the sum of positive areas plus the absolute value of negative areas.
    """
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]

    # Signed area: positive = CCW (correct), negative = CW (flipped)
    signed_areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )

    total_area = jnp.sum(signed_areas)  # sum of signed areas
    neg_area = jnp.sum(jnp.abs(jnp.minimum(signed_areas, 0.0)))  # |negative areas|

    return total_area, neg_area


@jax.jit
def get_vertices_with_negative_area(uv, faces):
    """Get mask of vertices involved in flipped (negative area) triangles.

    This is used for FreeSurfer's boundary handling: v->border && !v->neg
    Only skip boundary vertices that are NOT involved in flipped triangles.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Vertex positions
    faces : ndarray of shape (F, 3)
        Face indices

    Returns
    -------
    ndarray of shape (V,)
        Boolean mask where True = vertex is in a flipped triangle
    """
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]

    # Signed area (positive = CCW, negative = flipped)
    signed_areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )

    # Find faces with negative area (as float for scatter_add)
    is_flipped = (signed_areas < 0).astype(jnp.float32)

    # Mark all vertices of flipped faces using scatter_add
    n_vertices = uv.shape[0]
    has_neg_count = jnp.zeros(n_vertices, dtype=jnp.float32)

    # Add flipped flag to each vertex of each face
    has_neg_count = has_neg_count.at[faces[:, 0]].add(is_flipped)
    has_neg_count = has_neg_count.at[faces[:, 1]].add(is_flipped)
    has_neg_count = has_neg_count.at[faces[:, 2]].add(is_flipped)

    # Convert to boolean: any count > 0 means vertex is in a flipped face
    return has_neg_count > 0


@jax.jit
def compute_spring_displacement(uv, neighbors, mask, counts, skip_mask=None):
    """Compute spring displacement toward 1-ring centroid (FreeSurfer-style).

    This computes the direct displacement vector, NOT an energy gradient.
    FreeSurfer's mrisComputeSpringTerm computes:
        displacement = (centroid - vertex) / n_neighbors

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        Vertex positions
    neighbors : ndarray of shape (V, max_degree)
        1-ring neighbor indices
    mask : ndarray of shape (V, max_degree)
        Validity mask
    counts : ndarray of shape (V,)
        Number of neighbors + 1
    skip_mask : ndarray of shape (V,), optional
        Boolean mask for vertices to skip.
        If provided, vertices with True get zero displacement.

    Returns
    -------
    ndarray of shape (V, 2)
        Displacement vectors pointing toward neighbor centroids
    """
    neighbor_pos = uv[neighbors]
    masked_pos = jnp.where(mask[:, :, None], neighbor_pos, 0.0)

    # Centroid of neighbors
    n_neighbors = counts - 1
    centroids = jnp.sum(masked_pos, axis=1) / jnp.maximum(n_neighbors[:, None], 1)

    # Displacement toward centroid (FreeSurfer direction)
    displacement = centroids - uv

    # Zero out skipped vertices
    if skip_mask is not None:
        displacement = jnp.where(skip_mask[:, None], 0.0, displacement)

    return displacement


# =============================================================================
# Gradient Smoothing (FreeSurfer-style)
# =============================================================================


def _unique_directed_edges(faces):
    """Return sorted unique directed 1-ring edges ``(u_src, u_dst)`` as int64 arrays."""
    if len(faces) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    f = np.asarray(faces, dtype=np.int64)
    src = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    dst = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    keys = (src << 32) | dst
    u_keys = np.unique(keys)
    return u_keys >> 32, u_keys & 0xFFFFFFFF


def prepare_smoothing_data(faces, n_vertices):
    """Build padded neighbor arrays for gradient smoothing.

    Constructs 1-ring adjacency from face connectivity and pads to rectangular
    arrays for efficient JAX operations.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle indices
    n_vertices : int
        Number of vertices in the mesh

    Returns
    -------
    neighbors : ndarray of shape (V, max_degree)
        Int array of neighbor indices
    mask : ndarray of shape (V, max_degree)
        Bool mask for valid neighbors
    counts : ndarray of shape (V,)
        Normalization factors (degree + 1 for self)
    """
    u_src, u_dst = _unique_directed_edges(faces)
    if u_src.size == 0 or n_vertices == 0:
        return (
            np.zeros((n_vertices, 0), dtype=np.int32),
            np.zeros((n_vertices, 0), dtype=bool),
            np.ones(n_vertices, dtype=np.int64),
        )

    deg = np.bincount(u_src, minlength=n_vertices)
    max_degree = int(deg.max())
    offsets = np.zeros(n_vertices + 1, dtype=np.int64)
    np.cumsum(deg, out=offsets[1:])
    cols = np.arange(len(u_src), dtype=np.int64) - np.repeat(offsets[:-1], deg)

    neighbors = np.zeros((n_vertices, max_degree), dtype=np.int32)
    mask = np.zeros((n_vertices, max_degree), dtype=bool)
    neighbors[u_src, cols] = u_dst.astype(np.int32)
    mask[u_src, cols] = True
    counts = deg + 1

    return neighbors, mask, counts


def prepare_compact_smoothing_data(faces, n_vertices, cap_degree=8):
    """Build compact (capped-width + sparse overflow) smoothing structures.

    Most cortical vertices have degree <= 7, whereas ``max_degree`` can be 18+.
    Storing up to ``cap_degree`` neighbors densely and placing the rare excess
    edges in a short sparse overflow list avoids ~65% masked gather waste while
    computing the exact same Jacobi average.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle face indices.
    n_vertices : int
        Number of vertices in the mesh.
    cap_degree : int, default=8
        Maximum dense neighbor slots per vertex before using overflow arrays.

    Returns
    -------
    base_neighbors : ndarray of shape (V, width) of int32
    base_mask : ndarray of shape (V, width) of bool
    overflow_dst : ndarray of shape (M,) of int32
    overflow_nbr : ndarray of shape (M,) of int32
    counts : ndarray of shape (V,) of float32
    """
    u_src, u_dst = _unique_directed_edges(faces)
    if u_src.size == 0 or n_vertices == 0:
        return (
            np.zeros((n_vertices, 0), dtype=np.int32),
            np.zeros((n_vertices, 0), dtype=bool),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.ones(n_vertices, dtype=np.float32),
        )

    deg = np.bincount(u_src, minlength=n_vertices)
    counts = (deg + 1).astype(np.float32)
    width = min(cap_degree, int(deg.max()))
    offsets = np.zeros(n_vertices + 1, dtype=np.int64)
    np.cumsum(deg, out=offsets[1:])
    cols = np.arange(len(u_src), dtype=np.int64) - np.repeat(offsets[:-1], deg)

    in_base = cols < width
    base_neighbors = np.zeros((n_vertices, width), dtype=np.int32)
    base_mask = np.zeros((n_vertices, width), dtype=bool)
    base_neighbors[u_src[in_base], cols[in_base]] = u_dst[in_base].astype(np.int32)
    base_mask[u_src[in_base], cols[in_base]] = True

    overflow = ~in_base
    overflow_dst = u_src[overflow].astype(np.int32)
    overflow_nbr = u_dst[overflow].astype(np.int32)

    return base_neighbors, base_mask, overflow_dst, overflow_nbr, counts


@jax.jit
def smooth_gradient_once(grad, neighbors, mask, counts):
    """One iteration of FreeSurfer-style gradient smoothing.

    Implements uniform neighbor averaging (Jacobi iteration):
        new_grad[i] = (grad[i] + sum(grad[neighbors])) / (1 + n_neighbors)

    Parameters
    ----------
    grad : ndarray of shape (V, 2)
        Gradient at each vertex
    neighbors : ndarray of shape (V, max_degree)
        Padded neighbor indices
    mask : ndarray of shape (V, max_degree)
        Validity mask
    counts : ndarray of shape (V,)
        Normalization factors

    Returns
    -------
    ndarray of shape (V, 2)
        Smoothed gradient
    """
    # Gather neighbor gradients: (V, max_degree, 2)
    neighbor_grads = grad[neighbors]

    # Zero out invalid neighbors
    masked_grads = jnp.where(mask[:, :, None], neighbor_grads, 0.0)

    # Sum of neighbor gradients: (V, 2)
    neighbor_sum = jnp.sum(masked_grads, axis=1)

    # Average: (self + neighbors) / (1 + n_neighbors)
    smoothed = (grad + neighbor_sum) / counts[:, None]

    return smoothed


@jax.jit
def _smooth_gradient_dynamic(grad, neighbors, mask, counts, n_iters):
    """Single-compile dynamic-iteration gradient smoothing."""

    def body_fn(_, g):
        return smooth_gradient_once(g, neighbors, mask, counts)

    return jax.lax.fori_loop(0, n_iters, body_fn, grad)


@jax.jit
def smooth_gradient_compact(
    grad, base_neighbors, base_mask, overflow_dst, overflow_nbr, counts, n_iters
):
    """Apply ``n_iters`` of Jacobi gradient smoothing using compact adjacency."""

    def body_fn(_, g):
        nbr_sum = jnp.sum(
            jnp.where(base_mask[:, :, None], g[base_neighbors], 0.0), axis=1
        )
        if overflow_dst.shape[0] > 0:
            nbr_sum = nbr_sum.at[overflow_dst].add(g[overflow_nbr])
        return (g + nbr_sum) / counts[:, None]

    return jax.lax.fori_loop(0, n_iters, body_fn, grad)


def smooth_gradient(grad, neighbors, mask, counts, n_iters):
    """Apply n iterations of gradient smoothing (single-compile dynamic JIT).

    Uses FreeSurfer-style uniform neighbor averaging. The effective smoothing
    radius grows as sqrt(n_iters) in terms of vertex hops.

    Typical FreeSurfer schedule: start with n_iters=1024, divide by 4 as
    optimization progresses (1024 -> 256 -> 64 -> 16 -> 4 -> 1 -> 0).

    Parameters
    ----------
    grad : ndarray of shape (V, 2)
        Gradient at each vertex (JAX array)
    neighbors : ndarray of shape (V, max_degree)
        Padded neighbor indices (JAX array)
    mask : ndarray of shape (V, max_degree)
        Validity mask (JAX array)
    counts : ndarray of shape (V,)
        Normalization factors (JAX array)
    n_iters : int
        Number of smoothing iterations

    Returns
    -------
    ndarray of shape (V, 2)
        Smoothed gradient
    """
    if n_iters <= 0:
        return grad

    return _smooth_gradient_dynamic(
        grad, neighbors, mask, counts, jnp.asarray(n_iters, dtype=jnp.int32)
    )
