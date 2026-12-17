"""FreeSurfer-style 1-ring graph preparation and Jacobi gradient smoothing.

Implements 1-ring adjacency construction (in both dense padded and compact
capped-width plus sparse overflow representations) and iterative uniform
neighbor averaging (Jacobi smoothing) for 2D vertex gradients during
cortical surface flattening.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "prepare_compact_smoothing_data",
    "prepare_smoothing_data",
    "smooth_gradient",
    "smooth_gradient_compact",
    "smooth_gradient_once",
]

_DEFAULT_COMPACT_DEGREE_CAP = 8
_EDGE_KEY_SHIFT_BITS = 32
_EDGE_KEY_LOW_MASK = 0xFFFFFFFF


def _unique_directed_edges(faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract sorted unique directed 1-ring edges from triangle faces.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle vertex index connectivity.

    Returns
    -------
    u_src : ndarray of shape (E_dir,) of int64
        Sorted source vertex indices for each unique directed edge.
    u_dst : ndarray of shape (E_dir,) of int64
        Target vertex indices paired with ``u_src``, ordered ascending per
        source vertex.

    Notes
    -----
    Each triangle ``(v0, v1, v2)`` contributes all six directed half-edges
    ``(v0, v1)``, ``(v1, v2)``, ``(v2, v0)`` and their reversals. Directed
    pairs are packed into 64-bit integer keys ``(src << 32) | dst`` and
    deduplicated with ``np.unique``, which assumes vertex indices fit in
    unsigned 32-bit integers (``< 2**32``).

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    if len(faces) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty
    faces_i64 = np.asarray(faces, dtype=np.int64)
    src = np.concatenate(
        [
            faces_i64[:, 0],
            faces_i64[:, 1],
            faces_i64[:, 2],
            faces_i64[:, 1],
            faces_i64[:, 2],
            faces_i64[:, 0],
        ]
    )
    dst = np.concatenate(
        [
            faces_i64[:, 1],
            faces_i64[:, 2],
            faces_i64[:, 0],
            faces_i64[:, 0],
            faces_i64[:, 1],
            faces_i64[:, 2],
        ]
    )
    keys = (src << _EDGE_KEY_SHIFT_BITS) | dst
    u_keys = np.unique(keys)
    return u_keys >> _EDGE_KEY_SHIFT_BITS, u_keys & _EDGE_KEY_LOW_MASK


def _degree_offsets_and_slots(
    u_src: np.ndarray, n_vertices: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute vertex degrees, CSR-style row offsets, and per-edge slot indices.

    Parameters
    ----------
    u_src : ndarray of shape (E_dir,) of int64
        Sorted source vertex indices of unique directed edges (non-decreasing).
    n_vertices : int
        Total number of vertices ``V`` in the mesh.

    Returns
    -------
    deg : ndarray of shape (V,) of int64
        1-ring neighbor count (vertex degree) for each vertex.
    offsets : ndarray of shape (V + 1,) of int64
        Cumulative edge offsets into ``u_src`` for each vertex row.
    cols : ndarray of shape (E_dir,) of int64
        Zero-based neighbor slot index ``0 .. deg[v] - 1`` within each source
        vertex's 1-ring.

    Notes
    -----
    Assumes ``u_src`` is sorted in non-decreasing order so edges sharing a
    source vertex are contiguous, enabling vectorized slot assignment via
    ``arange(len(u_src)) - repeat(offsets[:-1], deg)``.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    deg = np.bincount(u_src, minlength=n_vertices)
    offsets = np.zeros(n_vertices + 1, dtype=np.int64)
    np.cumsum(deg, out=offsets[1:])
    cols = np.arange(len(u_src), dtype=np.int64) - np.repeat(offsets[:-1], deg)
    return deg, offsets, cols


def prepare_smoothing_data(
    faces: np.ndarray, n_vertices: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build padded 1-ring neighbor arrays for Jacobi gradient smoothing.

    Constructs 1-ring adjacency from triangle connectivity and pads rows to a
    uniform width ``max_degree`` for vectorized JAX gather operations.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle vertex index connectivity.
    n_vertices : int
        Number of vertices ``V`` in the mesh.

    Returns
    -------
    neighbors : ndarray of shape (V, max_degree) of int32
        Padded 1-ring neighbor indices (zero-padded for invalid slots).
    mask : ndarray of shape (V, max_degree) of bool
        Boolean validity mask (``True`` where ``neighbors`` is a valid edge).
    counts : ndarray of shape (V,) of int64
        Jacobi averaging denominators ``degree + 1`` (self plus neighbors).
        Isolated vertices receive ``1`` and an all-``False`` mask row.

    Notes
    -----
    When ``faces`` is empty or ``n_vertices == 0``, zero-width arrays of shape
    ``(n_vertices, 0)`` are returned alongside unit ``counts``.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    u_src, u_dst = _unique_directed_edges(faces)
    if u_src.size == 0 or n_vertices == 0:
        return (
            np.zeros((n_vertices, 0), dtype=np.int32),
            np.zeros((n_vertices, 0), dtype=bool),
            np.ones(n_vertices, dtype=np.int64),
        )

    deg, _, cols = _degree_offsets_and_slots(u_src, n_vertices)
    max_degree = int(deg.max())

    neighbors = np.zeros((n_vertices, max_degree), dtype=np.int32)
    mask = np.zeros((n_vertices, max_degree), dtype=bool)
    neighbors[u_src, cols] = u_dst.astype(np.int32)
    mask[u_src, cols] = True
    counts = deg + 1

    return neighbors, mask, counts


def prepare_compact_smoothing_data(
    faces: np.ndarray,
    n_vertices: int,
    cap_degree: int = _DEFAULT_COMPACT_DEGREE_CAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build compact (capped-width plus sparse overflow) smoothing structures.

    Most cortical mesh vertices have degree <= 7, whereas ``max_degree`` can
    reach 18 or higher at singular vertices. Storing up to ``cap_degree``
    neighbors densely and placing excess edges in a compact sparse overflow
    list avoids masked gather overhead while computing the identical Jacobi
    average.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle vertex index connectivity.
    n_vertices : int
        Number of vertices ``V`` in the mesh.
    cap_degree : int, default=8
        Maximum dense neighbor slots per vertex before spilling excess edges
        into sparse overflow arrays.

    Returns
    -------
    base_neighbors : ndarray of shape (V, width) of int32
        Dense capped 1-ring neighbor indices with
        ``width = min(cap_degree, max_degree)``.
    base_mask : ndarray of shape (V, width) of bool
        Boolean validity mask for ``base_neighbors``.
    overflow_dst : ndarray of shape (M,) of int32
        Destination vertex indices for excess edges beyond ``width`` slots.
    overflow_nbr : ndarray of shape (M,) of int32
        Neighbor vertex indices paired with ``overflow_dst``.
    counts : ndarray of shape (V,) of float32
        Jacobi averaging denominators ``degree + 1`` (self plus neighbors).

    Notes
    -----
    Using dense width ``min(cap_degree, max_degree)`` together with sparse
    scatter-add over ``(overflow_dst, overflow_nbr)`` reproduces the exact
    Jacobi sum of :func:`prepare_smoothing_data` up to floating-point
    addition associativity.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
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

    deg, _, cols = _degree_offsets_and_slots(u_src, n_vertices)
    counts = (deg + 1).astype(np.float32)
    width = min(cap_degree, int(deg.max()))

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
def smooth_gradient_once(
    grad: jnp.ndarray,
    neighbors: jnp.ndarray,
    mask: jnp.ndarray,
    counts: jnp.ndarray,
) -> jnp.ndarray:
    """Apply one Jacobi iteration of FreeSurfer-style gradient smoothing.

    Computes the uniform 1-ring neighbor average::

        new_grad[i] = (grad[i] + sum_{j in N(i)} grad[j]) / (1 + |N(i)|)

    Parameters
    ----------
    grad : jax.Array of shape (V, 2)
        Per-vertex 2D gradient array.
    neighbors : jax.Array of shape (V, max_degree)
        Padded 1-ring neighbor indices.
    mask : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``neighbors``.
    counts : jax.Array of shape (V,)
        Normalization factors ``degree + 1``.

    Returns
    -------
    jax.Array of shape (V, 2)
        Gradient after a single Jacobi smoothing pass.

    Notes
    -----
    Corresponds to a single unweighted gradient averaging step in FreeSurfer's
    multiscale gradient smoothing operator.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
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
def _smooth_gradient_dynamic(
    grad: jnp.ndarray,
    neighbors: jnp.ndarray,
    mask: jnp.ndarray,
    counts: jnp.ndarray,
    n_iters: int | jnp.ndarray,
) -> jnp.ndarray:
    """Run dynamic-iteration Jacobi gradient smoothing via ``lax.fori_loop``.

    Parameters
    ----------
    grad : jax.Array of shape (V, 2)
        Per-vertex 2D gradient array.
    neighbors : jax.Array of shape (V, max_degree)
        Padded 1-ring neighbor indices.
    mask : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``neighbors``.
    counts : jax.Array of shape (V,)
        Normalization factors ``degree + 1``.
    n_iters : int or jax.Array
        Scalar number of smoothing iterations as a traced integer so all
        schedule levels share one XLA compilation.

    Returns
    -------
    jax.Array of shape (V, 2)
        Gradient after ``n_iters`` Jacobi smoothing iterations.

    Notes
    -----
    Compiling over a traced scalar ``n_iters`` avoids separate XLA
    compilations for each smoothing level in ``[1024, 256, 64, 16, 4, 1, 0]``.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """

    def body_fn(_, g):
        return smooth_gradient_once(g, neighbors, mask, counts)

    return jax.lax.fori_loop(0, n_iters, body_fn, grad)


@jax.jit
def smooth_gradient_compact(
    grad: jnp.ndarray,
    base_neighbors: jnp.ndarray,
    base_mask: jnp.ndarray,
    overflow_dst: jnp.ndarray,
    overflow_nbr: jnp.ndarray,
    counts: jnp.ndarray,
    n_iters: int | jnp.ndarray,
) -> jnp.ndarray:
    """Apply ``n_iters`` of Jacobi gradient smoothing using compact adjacency.

    Parameters
    ----------
    grad : jax.Array of shape (V, 2)
        Per-vertex 2D gradient array.
    base_neighbors : jax.Array of shape (V, width)
        Dense capped 1-ring neighbor indices from
        :func:`prepare_compact_smoothing_data`.
    base_mask : jax.Array of shape (V, width)
        Boolean validity mask for ``base_neighbors``.
    overflow_dst : jax.Array of shape (M,)
        Destination vertex indices for edges exceeding ``width`` slots.
    overflow_nbr : jax.Array of shape (M,)
        Neighbor vertex indices paired with ``overflow_dst``.
    counts : jax.Array of shape (V,)
        Normalization factors ``degree + 1``.
    n_iters : int or jax.Array
        Number of Jacobi smoothing iterations.

    Returns
    -------
    jax.Array of shape (V, 2)
        Gradient after ``n_iters`` Jacobi smoothing iterations.

    Notes
    -----
    When ``overflow_dst`` is non-empty, excess neighbor gradients are
    accumulated into ``nbr_sum`` via ``.at[overflow_dst].add(...)`` before
    dividing by ``counts[:, None]``. When ``overflow_dst.shape[0] == 0``, the
    scatter-add branch is statically elided at JIT trace time.

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """

    def body_fn(_, g):
        nbr_sum = jnp.sum(
            jnp.where(base_mask[:, :, None], g[base_neighbors], 0.0), axis=1
        )
        if overflow_dst.shape[0] > 0:
            nbr_sum = nbr_sum.at[overflow_dst].add(g[overflow_nbr])
        return (g + nbr_sum) / counts[:, None]

    return jax.lax.fori_loop(0, n_iters, body_fn, grad)


def smooth_gradient(
    grad: jnp.ndarray,
    neighbors: jnp.ndarray,
    mask: jnp.ndarray,
    counts: jnp.ndarray,
    n_iters: int,
) -> jnp.ndarray:
    """Apply ``n_iters`` of Jacobi gradient smoothing (single-compile dynamic JIT).

    Uses FreeSurfer-style uniform 1-ring neighbor averaging, where the
    effective smoothing radius grows as ``sqrt(n_iters)`` vertex hops.

    Parameters
    ----------
    grad : jax.Array of shape (V, 2)
        Per-vertex 2D gradient array.
    neighbors : jax.Array of shape (V, max_degree)
        Padded 1-ring neighbor indices.
    mask : jax.Array of shape (V, max_degree)
        Boolean validity mask for ``neighbors``.
    counts : jax.Array of shape (V,)
        Normalization factors ``degree + 1``.
    n_iters : int
        Number of Jacobi smoothing iterations. Values ``<= 0`` return
        ``grad`` unchanged without launching a compiled kernel.

    Returns
    -------
    jax.Array of shape (V, 2)
        Smoothed gradient array.

    Notes
    -----
    The canonical FreeSurfer multiscale schedule starts at ``n_iters=1024``
    and divides by 4 as optimization progresses
    (``1024 -> 256 -> 64 -> 16 -> 4 -> 1 -> 0``).

    References
    ----------
    Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based
    analysis II: Inflation, flattening, and a surface-based coordinate system.
    NeuroImage, 9(2), 195-207.
    """
    if n_iters <= 0:
        return grad

    return _smooth_gradient_dynamic(
        grad, neighbors, mask, counts, jnp.asarray(n_iters, dtype=jnp.int32)
    )
