"""Geodesic graph construction and local shortest-path kernels for RIGA.

Provides parallel Numba shortest-path solvers and sparse graph utilities used
to assemble local geodesic spring constraints on cortical surface meshes:

1. **Truncated k-hop BFS + subgraph Dijkstra** (:func:`build_kring_fast`):
   For each source vertex, gathers its ``k_hops`` topological neighborhood up
   to a bounded queue capacity via breadth-first search and evaluates Dijkstra
   shortest paths restricted to that induced local subgraph, emitting unique
   undirected upper-triangular pairs (``src < dst``).
2. **FreeSurfer graph-distance correction**: Polyhedral edge-graph paths
   systematically overestimate smooth surface geodesics; raw shortest-path
   lengths are divided by ``distance_correction`` (typically ``~1.078`` for
   fine meshes or ``(1 + sqrt(2)) / 2`` in FreeSurfer).
3. **Exact fine-mesh truncated Dijkstra between coarse anchor pairs**
   (:func:`exact_fine_dijkstra_for_coarse_pairs`): Avoids coarse-mesh chord
   shortcuts across gyri and sulci by running truncated single-source Dijkstra
   on the high-resolution fine mesh from each coarse anchor vertex up to
   ``max_dist``.
4. **Degree-balanced spring weighting** (:func:`build_edge_graph_csr`,
   :func:`compute_degree_balanced_weights`): Constructs the symmetric 3D
   Euclidean edge-length CSR graph and normalizes spring weights inversely by
   endpoint degree and total squared target distance so optimization energy is
   dimensionless and scale-covariant with the target surface area.
"""

from __future__ import annotations

from dataclasses import dataclass

import igl
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

# Sentinel distance exceeding any realistic surface path length.
_INF_DIST = 1e30
# Threshold below _INF_DIST separating reachable vertices from sentinel values.
_VALID_DIST_CUTOFF = 1e29
# Lower bound on per-source k-ring BFS/heap buffer capacity.
_MIN_KRING_QUEUE_CAP = 8192
# Quadratic hop-scaling multiplier for k-ring BFS buffer capacity.
_KRING_CAP_FACTOR = 128
# Numerical floor preventing division by zero in area-normalized spring weights.
_MIN_EDGE_LEN_SQ_SUM = 1e-300


@dataclass(frozen=True)
class KRingSprings:
    """Undirected k-ring geodesic spring constraints for surface optimization.

    Attributes
    ----------
    src : ndarray of shape (E,) and dtype int32
        Source vertex indices with ``src < dst``.
    dst : ndarray of shape (E,) and dtype int32
        Destination vertex indices.
    target_dist : ndarray of shape (E,) and dtype float64
        Corrected target geodesic distances between ``src`` and ``dst``.
    weights : ndarray of shape (E,) and dtype float64
        Dimensionless degree-balanced spring weights scaled to surface area.
    """

    src: np.ndarray
    dst: np.ndarray
    target_dist: np.ndarray
    weights: np.ndarray


@njit(inline="always")
def _heap_sift_down(
    heap_dists: np.ndarray,
    heap_nodes: np.ndarray,
    heap_pos: np.ndarray,
    heap_size: int,
) -> None:
    """Restore min-heap order after popping the root and moving the tail to index 0.

    Parameters
    ----------
    heap_dists : ndarray of shape (cap,) and dtype float64
        Heap priority keys (shortest known distances).
    heap_nodes : ndarray of shape (cap,) and dtype int32
        Heap payload identifiers (local subgraph or global vertex indices).
    heap_pos : ndarray of shape (n,) and dtype int32
        Inverse index array mapping each node identifier to its heap slot, or
        ``-1`` when absent from the heap.
    heap_size : int
        Number of items remaining in the heap after popping index ``0``; the
        displaced tail element is read from ``heap_dists[heap_size]`` and
        ``heap_nodes[heap_size]``.

    Notes
    -----
    Assumes the caller has already decremented ``heap_size`` and marked the
    popped root absent in ``heap_pos``.
    """
    if heap_size <= 0:
        return
    last_dist = heap_dists[heap_size]
    last_node = heap_nodes[heap_size]
    pos = 0
    while True:
        left = 2 * pos + 1
        if left >= heap_size:
            break
        right = left + 1
        best = (
            right
            if (right < heap_size and heap_dists[right] < heap_dists[left])
            else left
        )
        if heap_dists[best] < last_dist:
            best_node = heap_nodes[best]
            heap_dists[pos] = heap_dists[best]
            heap_nodes[pos] = best_node
            heap_pos[best_node] = pos
            pos = best
        else:
            break
    heap_dists[pos] = last_dist
    heap_nodes[pos] = last_node
    heap_pos[last_node] = pos


@njit(inline="always")
def _heap_sift_up(
    heap_dists: np.ndarray,
    heap_nodes: np.ndarray,
    heap_pos: np.ndarray,
    pos: int,
    node_id: int,
    new_dist: float,
) -> None:
    """Insert or decrease-key ``node_id`` at ``pos`` and sift up in the min-heap.

    Parameters
    ----------
    heap_dists : ndarray of shape (cap,) and dtype float64
        Heap priority keys (shortest known distances).
    heap_nodes : ndarray of shape (cap,) and dtype int32
        Heap payload identifiers (local subgraph or global vertex indices).
    heap_pos : ndarray of shape (n,) and dtype int32
        Inverse index array mapping each node identifier to its heap slot.
    pos : int
        Starting slot in the heap (either a newly allocated ``heap_size - 1``
        or the existing ``heap_pos[node_id]`` for a decrease-key update).
    node_id : int
        Identifier of the node being inserted or updated.
    new_dist : float
        New shorter distance key for ``node_id``.

    Notes
    -----
    Updates ``heap_dists``, ``heap_nodes``, and ``heap_pos`` in place without
    allocating memory.
    """
    while pos > 0:
        parent = (pos - 1) >> 1
        if new_dist < heap_dists[parent]:
            parent_node = heap_nodes[parent]
            heap_dists[pos] = heap_dists[parent]
            heap_nodes[pos] = parent_node
            heap_pos[parent_node] = pos
            pos = parent
        else:
            break
    heap_dists[pos] = new_dist
    heap_nodes[pos] = node_id
    heap_pos[node_id] = pos


@njit(parallel=True, cache=True)
def build_kring_fast(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_lengths: np.ndarray,
    k_hops: int,
    distance_correction: float,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute undirected upper-triangular k-ring geodesic distances in parallel.

    For each source vertex ``s``, performs a truncated ``k_hops`` breadth-first
    search to collect its local topological neighborhood, then runs Dijkstra's
    algorithm on that induced subgraph to compute shortest graph path lengths
    to all neighbors ``dst > s``.

    Parameters
    ----------
    indptr : ndarray of shape (V + 1,) and dtype int32
        CSR row pointer array of the symmetric surface edge graph.
    indices : ndarray of shape (2 * M,) and dtype int32
        CSR column indices of adjacent vertices.
    edge_lengths : ndarray of shape (2 * M,) and dtype float64
        Euclidean 3D lengths corresponding to each directed edge in ``indices``.
    k_hops : int
        Maximum topological hop radius around each source vertex.
    distance_correction : float
        FreeSurfer graph-distance correction factor dividing raw polyhedral path
        lengths to compensate for shortest-path overestimation (e.g., ``1.078``
        or ``(1 + sqrt(2)) / 2``).
    n_threads : int
        Maximum number of parallel Numba worker threads to use.

    Returns
    -------
    edge_src : ndarray of shape (E,) and dtype int32
        Source vertex indices (with ``edge_src < edge_dst``).
    edge_dst : ndarray of shape (E,) and dtype int32
        Destination vertex indices.
    edge_dists : ndarray of shape (E,) and dtype float64
        Corrected shortest-path geodesic distances for each pair.

    Notes
    -----
    The per-source BFS queue and subgraph Dijkstra heap are capped at
    ``min(max(8192, 128 * k_hops**2), V + 1)`` vertices so memory and runtime
    remain bounded even near high-degree vertices. Because distances are
    evaluated inside the truncated ``k_hops`` subgraph rather than the full
    mesh, paths are O(k-ring size) to compute and strictly local.
    """
    n_vertices = len(indptr) - 1
    n_workers = max(1, min(n_threads, n_vertices))
    queue_cap = min(
        max(_MIN_KRING_QUEUE_CAP, _KRING_CAP_FACTOR * k_hops * k_hops),
        n_vertices + 1,
    )
    heap_cap = queue_cap
    pair_counts = np.zeros(n_vertices, dtype=np.int64)
    visit_stamps = np.zeros((n_workers, n_vertices), dtype=np.int32)
    chunk_size = (n_vertices + n_workers - 1) // n_workers

    # Pass 1: Count upper-triangular (src < neighbor) k-hop pairs per source
    # vertex so exact-sized flat output buffers can be allocated before Pass 2.
    for worker_id in prange(n_workers):
        start_vertex = worker_id * chunk_size
        end_vertex = min(n_vertices, start_vertex + chunk_size)
        visit_stamp = visit_stamps[worker_id]
        queue_vertices = np.empty(queue_cap, dtype=np.int32)
        queue_hops = np.empty(queue_cap, dtype=np.int32)
        token = 0
        for src in range(start_vertex, end_vertex):
            token += 1
            visit_stamp[src] = token
            queue_vertices[0] = src
            queue_hops[0] = 0
            head = 0
            tail = 1
            upper_count = 0
            while head < tail:
                curr_vertex = queue_vertices[head]
                curr_hop = queue_hops[head]
                head += 1
                if curr_hop >= k_hops:
                    continue
                for edge_idx in range(indptr[curr_vertex], indptr[curr_vertex + 1]):
                    neighbor = indices[edge_idx]
                    if visit_stamp[neighbor] != token and tail < queue_cap:
                        visit_stamp[neighbor] = token
                        queue_vertices[tail] = neighbor
                        queue_hops[tail] = curr_hop + 1
                        tail += 1
                        if neighbor > src:
                            upper_count += 1
            pair_counts[src] = upper_count

    # Prefix sum of per-source pair counts gives disjoint output write offsets.
    offsets = np.empty(n_vertices + 1, dtype=np.int64)
    offsets[0] = 0
    for vertex_idx in range(n_vertices):
        offsets[vertex_idx + 1] = offsets[vertex_idx] + pair_counts[vertex_idx]
    total_pairs = offsets[n_vertices]
    edge_src = np.empty(total_pairs, dtype=np.int32)
    edge_dst = np.empty(total_pairs, dtype=np.int32)
    edge_dists = np.empty(total_pairs, dtype=np.float64)

    # Pass 2: Reconstruct each source's k-hop subgraph, run binary-heap
    # Dijkstra restricted to those local vertices, and write corrected lengths.
    visit_stamps[:, :] = 0
    local_idx_arrays = np.zeros((n_workers, n_vertices), dtype=np.int32)
    for worker_id in prange(n_workers):
        start_vertex = worker_id * chunk_size
        end_vertex = min(n_vertices, start_vertex + chunk_size)
        visit_stamp = visit_stamps[worker_id]
        local_idx_map = local_idx_arrays[worker_id]
        queue_vertices = np.empty(queue_cap, dtype=np.int32)
        queue_hops = np.empty(queue_cap, dtype=np.int32)
        local_dists = np.empty(queue_cap, dtype=np.float64)
        heap_dists = np.empty(heap_cap, dtype=np.float64)
        heap_nodes = np.empty(heap_cap, dtype=np.int32)
        heap_pos = np.full(queue_cap, -1, dtype=np.int32)
        token = 0
        for src in range(start_vertex, end_vertex):
            token += 1
            visit_stamp[src] = token
            local_idx_map[src] = 0
            queue_vertices[0] = src
            queue_hops[0] = 0
            head = 0
            tail = 1
            while head < tail:
                curr_vertex = queue_vertices[head]
                curr_hop = queue_hops[head]
                head += 1
                if curr_hop >= k_hops:
                    continue
                for edge_idx in range(indptr[curr_vertex], indptr[curr_vertex + 1]):
                    neighbor = indices[edge_idx]
                    if visit_stamp[neighbor] != token and tail < queue_cap:
                        visit_stamp[neighbor] = token
                        local_idx_map[neighbor] = tail
                        queue_vertices[tail] = neighbor
                        queue_hops[tail] = curr_hop + 1
                        tail += 1

            for local_idx in range(tail):
                local_dists[local_idx] = _INF_DIST
                heap_pos[local_idx] = -1
            local_dists[0] = 0.0
            heap_dists[0] = 0.0
            heap_nodes[0] = 0
            heap_pos[0] = 0
            heap_size = 1

            while heap_size > 0:
                curr_dist = heap_dists[0]
                curr_local = heap_nodes[0]
                heap_pos[curr_local] = -1
                heap_size -= 1
                if heap_size > 0:
                    _heap_sift_down(heap_dists, heap_nodes, heap_pos, heap_size)
                curr_vertex = queue_vertices[curr_local]
                for edge_idx in range(indptr[curr_vertex], indptr[curr_vertex + 1]):
                    neighbor = indices[edge_idx]
                    if visit_stamp[neighbor] == token:
                        neighbor_local = local_idx_map[neighbor]
                        new_dist = curr_dist + edge_lengths[edge_idx]
                        if new_dist < local_dists[neighbor_local]:
                            local_dists[neighbor_local] = new_dist
                            pos = heap_pos[neighbor_local]
                            if pos < 0:
                                if heap_size >= heap_cap:
                                    continue
                                pos = heap_size
                                heap_size += 1
                            _heap_sift_up(
                                heap_dists,
                                heap_nodes,
                                heap_pos,
                                pos,
                                neighbor_local,
                                new_dist,
                            )

            out_idx = offsets[src]
            for local_idx in range(1, tail):
                neighbor = queue_vertices[local_idx]
                if neighbor > src:
                    edge_src[out_idx] = src
                    edge_dst[out_idx] = neighbor
                    raw_dist = local_dists[local_idx]
                    edge_dists[out_idx] = (
                        raw_dist / distance_correction
                        if raw_dist < _VALID_DIST_CUTOFF
                        else 0.0
                    )
                    out_idx += 1

    return edge_src, edge_dst, edge_dists


@njit(parallel=True, cache=True)
def exact_fine_dijkstra_for_coarse_pairs(
    indptr: np.ndarray,
    indices: np.ndarray,
    edge_lengths: np.ndarray,
    anchor_fine_idx: np.ndarray,
    coarse_nbr_ptr: np.ndarray,
    coarse_nbr_idx: np.ndarray,
    max_dist: float,
    distance_correction: float,
    n_threads: int,
) -> np.ndarray:
    """Compute exact fine-mesh truncated Dijkstra distances for coarse pairs.

    Evaluates single-source shortest paths on the high-resolution fine mesh
    starting from each coarse anchor vertex ``anchor_fine_idx[c]`` and stops
    as soon as all requested upper-triangular coarse targets ``c' > c`` are
    settled or the search distance exceeds ``max_dist``.

    Parameters
    ----------
    indptr : ndarray of shape (V_fine + 1,) and dtype int32
        CSR row pointer array of the fine-mesh symmetric edge graph.
    indices : ndarray of shape (2 * M_fine,) and dtype int32
        CSR column indices of adjacent fine vertices.
    edge_lengths : ndarray of shape (2 * M_fine,) and dtype float64
        Euclidean 3D edge lengths on the fine mesh.
    anchor_fine_idx : ndarray of shape (V_coarse,) and dtype int32
        Mapping from each coarse vertex index to its fine-mesh anchor vertex.
    coarse_nbr_ptr : ndarray of shape (V_coarse + 1,) and dtype int32
        CSR row pointers specifying coarse target pairs per coarse source.
    coarse_nbr_idx : ndarray of shape (E_coarse,) and dtype int32
        CSR column indices of coarse target vertices paired with each source.
    max_dist : float
        Maximum raw (uncorrected) fine-mesh path length to explore before
        truncating the Dijkstra search.
    distance_correction : float
        FreeSurfer graph-distance correction factor dividing raw fine-mesh path
        lengths.
    n_threads : int
        Maximum number of parallel Numba worker threads to use.

    Returns
    -------
    out_dists : ndarray of shape (E_coarse,) and dtype float64
        Corrected exact fine-mesh geodesic distances aligned with
        ``coarse_nbr_idx``; pairs not reached within ``max_dist`` (or with
        out-of-range anchor indices) remain ``0.0``.

    Notes
    -----
    Per-thread scratch arrays are allocated once across ``V_fine`` vertices and
    reused across coarse sources via monotonic ``visit_stamp`` tokens, keeping
    per-source work ``O(visited)`` rather than ``O(V_fine)``.
    """
    n_coarse = len(anchor_fine_idx)
    n_fine = len(indptr) - 1
    n_workers = max(1, min(n_threads, n_coarse))
    fine_to_coarse = np.full(n_fine, -1, dtype=np.int32)
    for coarse_idx in range(n_coarse):
        fine_idx = anchor_fine_idx[coarse_idx]
        if 0 <= fine_idx < n_fine:
            fine_to_coarse[fine_idx] = coarse_idx

    out_dists = np.zeros(len(coarse_nbr_idx), dtype=np.float64)
    visit_stamps = np.zeros((n_workers, n_fine), dtype=np.int32)
    dists = np.zeros((n_workers, n_fine), dtype=np.float64)
    heap_pos_all = np.full((n_workers, n_fine), -1, dtype=np.int32)
    heap_dists_all = np.empty((n_workers, n_fine), dtype=np.float64)
    heap_nodes_all = np.empty((n_workers, n_fine), dtype=np.int32)
    chunk_size = (n_coarse + n_workers - 1) // n_workers

    for worker_id in prange(n_workers):
        start_coarse = worker_id * chunk_size
        end_coarse = min(n_coarse, start_coarse + chunk_size)
        visit_stamp = visit_stamps[worker_id]
        dist = dists[worker_id]
        heap_pos = heap_pos_all[worker_id]
        heap_dists = heap_dists_all[worker_id]
        heap_nodes = heap_nodes_all[worker_id]
        token = 0
        for coarse_src in range(start_coarse, end_coarse):
            nbr_start = coarse_nbr_ptr[coarse_src]
            nbr_end = coarse_nbr_ptr[coarse_src + 1]
            n_targets = nbr_end - nbr_start
            if n_targets == 0:
                continue
            src_fine = anchor_fine_idx[coarse_src]
            if src_fine < 0 or src_fine >= n_fine:
                continue
            token += 1
            visit_stamp[src_fine] = token
            dist[src_fine] = 0.0
            heap_dists[0] = 0.0
            heap_nodes[0] = src_fine
            heap_pos[src_fine] = 0
            heap_size = 1
            n_found = 0
            while heap_size > 0:
                curr_dist = heap_dists[0]
                curr_fine = heap_nodes[0]
                heap_pos[curr_fine] = -1
                heap_size -= 1
                if heap_size > 0:
                    _heap_sift_down(heap_dists, heap_nodes, heap_pos, heap_size)
                if curr_dist > max_dist:
                    break
                target_coarse = fine_to_coarse[curr_fine]
                if target_coarse > coarse_src:
                    for pair_idx in range(nbr_start, nbr_end):
                        if coarse_nbr_idx[pair_idx] == target_coarse:
                            out_dists[pair_idx] = curr_dist / distance_correction
                            n_found += 1
                            break
                    if n_found == n_targets:
                        break
                for edge_idx in range(indptr[curr_fine], indptr[curr_fine + 1]):
                    neighbor = indices[edge_idx]
                    new_dist = curr_dist + edge_lengths[edge_idx]
                    if new_dist > max_dist:
                        continue
                    # CRITICAL INVARIANT: `heap_pos` is NOT reset between
                    # coarse sources across all `n_fine` vertices (keeping
                    # per-source work O(visited) instead of O(V_fine)).
                    # When visiting `neighbor` with `visit_stamp[neighbor] !=
                    # token` (first visit for the current source), ALWAYS
                    # allocate `pos = heap_size; heap_size += 1` without
                    # reading `heap_pos[neighbor]` (which may hold a stale
                    # index from an earlier source); ONLY read `pos =
                    # heap_pos[neighbor]` in the `elif new_dist <
                    # dist[neighbor]:` branch where `visit_stamp[neighbor] ==
                    # token`.
                    if visit_stamp[neighbor] != token:
                        visit_stamp[neighbor] = token
                        dist[neighbor] = new_dist
                        pos = heap_size
                        heap_size += 1
                    elif new_dist < dist[neighbor]:
                        dist[neighbor] = new_dist
                        pos = heap_pos[neighbor]
                        if pos < 0:
                            pos = heap_size
                            heap_size += 1
                    else:
                        continue
                    _heap_sift_up(
                        heap_dists,
                        heap_nodes,
                        heap_pos,
                        pos,
                        neighbor,
                        new_dist,
                    )

    return out_dists


def build_edge_graph_csr(vertices_3d: np.ndarray, faces: np.ndarray) -> sp.csr_matrix:
    """Build a symmetric CSR adjacency graph weighted by 3D Euclidean edge lengths.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3)
        3D vertex coordinates on the reference surface (typically fiducial
        coordinates for anatomical distances).
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.

    Returns
    -------
    graph : scipy.sparse.csr_matrix of shape (V, V)
        Symmetric sparse adjacency matrix whose entries store the 3D Euclidean
        length of each mesh edge. Explicit zero-length entries (for coincident
        vertices) are preserved in the sparsity structure.

    Notes
    -----
    Uses :func:`igl.edges` to extract unique undirected edges and inserts both
    ``(u, v)`` and ``(v, u)`` entries so CSR row lookups yield all incident
    neighbors.
    """
    n_vertices = len(vertices_3d)
    edges = igl.edges(faces)
    edge_lengths = np.linalg.norm(
        vertices_3d[edges[:, 0]] - vertices_3d[edges[:, 1]], axis=1
    ).astype(np.float64, copy=False)
    return sp.csr_matrix(
        (
            np.concatenate([edge_lengths, edge_lengths]),
            (
                np.concatenate([edges[:, 0], edges[:, 1]]),
                np.concatenate([edges[:, 1], edges[:, 0]]),
            ),
        ),
        shape=(n_vertices, n_vertices),
    )


_build_edge_graph_csr = build_edge_graph_csr


def compute_degree_balanced_weights(
    edge_src: np.ndarray,
    edge_dst: np.ndarray,
    target_dist: np.ndarray,
    n_vertices: int,
    orig_area: float,
    scale_mult: float = 1.0,
) -> np.ndarray:
    """Compute dimensionless degree-balanced geodesic spring weights.

    Reweights undirected k-ring springs inversely by endpoint graph degree so
    irregularly triangulated vertices do not dominate the stress objective,
    then normalizes by the total weighted squared target distance so the
    resulting spring energy is dimensionless and scale-covariant with
    ``orig_area``.

    Parameters
    ----------
    edge_src : ndarray of shape (E,)
        Source vertex indices for each spring edge.
    edge_dst : ndarray of shape (E,)
        Destination vertex indices for each spring edge.
    target_dist : ndarray of shape (E,)
        Target geodesic distances for each spring edge.
    n_vertices : int
        Total number of vertices in the mesh.
    orig_area : float
        Total 3D surface area of the reference mesh used for scale-covariant
        normalization.
    scale_mult : float, default=1.0
        Overall scalar multiplier applied to the normalized spring weights.

    Returns
    -------
    weights : ndarray of shape (E,) and dtype float64
        Normalized degree-balanced spring weights satisfying
        ``sum(weights * target_dist**2) == scale_mult * orig_area`` whenever
        at least one spring has positive target distance.

    Notes
    -----
    For each edge ``(u, v)``, the degree-balancing factor is
    ``0.5 * (mean_deg / max(deg[u], 1) + mean_deg / max(deg[v], 1))``, where
    ``deg`` counts incident spring endpoints across ``(edge_src, edge_dst)``.
    """
    if n_vertices <= 0 or len(edge_src) == 0:
        return np.zeros(len(edge_src), dtype=np.float64)
    degrees = np.bincount(edge_src, minlength=n_vertices) + np.bincount(
        edge_dst, minlength=n_vertices
    )
    mean_degree = float(np.mean(degrees))
    raw_weights = 0.5 * (
        mean_degree / np.maximum(degrees[edge_src], 1)
        + mean_degree / np.maximum(degrees[edge_dst], 1)
    )
    denom = max(
        float(np.sum(raw_weights * target_dist * target_dist)),
        _MIN_EDGE_LEN_SQ_SUM,
    )
    return float(scale_mult) * raw_weights * (orig_area / denom)


_degree_balanced_weights = compute_degree_balanced_weights


__all__ = [
    "KRingSprings",
    "build_edge_graph_csr",
    "build_kring_fast",
    "compute_degree_balanced_weights",
    "exact_fine_dijkstra_for_coarse_pairs",
]
