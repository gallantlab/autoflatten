"""Core functions for autoflatten."""

import os
import warnings
from collections import deque

import networkx as nx
import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse import csgraph
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from ..io import load_surface
from ..mesh import count_boundary_loops

# Distance thresholds for geodesic refinement anchor selection (mm)
# NEAR_MWALL_THRESHOLD_MM: Cut vertices within this distance are considered "near" medial wall
# ANCHOR_SEARCH_RADIUS_MM: Search for candidate anchors within this distance of the cut
NEAR_MWALL_THRESHOLD_MM = 10.0
ANCHOR_SEARCH_RADIUS_MM = 15.0

# Thresholds for trapped vertex detection in _find_trapped_vertices
# A vertex is considered trapped if BFS can only reach fewer than MIN_REACHABLE vertices
# We limit BFS to MAX_BFS_VERTICES to avoid expensive traversals of well-connected regions
TRAPPED_VERTEX_MIN_REACHABLE = 100
TRAPPED_VERTEX_MAX_BFS = 200

# Maximum iterations for hole filling to prevent infinite loops
# Typically 1-2 iterations suffice; 10 provides ample margin for complex cases
HOLE_FILL_MAX_ITERATIONS = 10

# Template keys that denote a *solid* removed region (a 2D area, not a 1D cut line):
# the anatomical medial wall, or a parcel complement under "excluded". These are excluded
# from cut-continuity repair (already one connected blob). Note that
# refine_cuts_with_geodesic only special-cases "mwall", so templates with an "excluded"
# region should not be combined with geodesic refinement.
_SOLID_REGION_KEYS = frozenset({"mwall", "excluded"})


def _find_geometric_endpoints(cut_vertices, pts):
    """Find the two most geometrically distant vertices in a cut.

    Parameters
    ----------
    cut_vertices : array-like
        Vertex indices of the cut.
    pts : ndarray of shape (V, 3)
        Vertex coordinates.

    Returns
    -------
    start : int
        First endpoint vertex index.
    end : int
        Second endpoint vertex index.
    max_dist : float
        Euclidean distance between the endpoints.
    """
    cut_vertices = np.asarray(cut_vertices)
    coords = pts[cut_vertices]
    dist_matrix = cdist(coords, coords)
    i, j = np.unravel_index(dist_matrix.argmax(), dist_matrix.shape)
    return cut_vertices[i], cut_vertices[j], dist_matrix[i, j]


def _build_surface_graph(pts, polys):
    """Build a weighted surface graph from vertices and faces.

    Parameters
    ----------
    pts : ndarray of shape (V, 3)
        Vertex coordinates (used for edge weights).
    polys : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    G : networkx.Graph
        Surface graph with Euclidean distance edge weights.
    """
    # Extract all edges from triangles: (v0,v1), (v0,v2), (v1,v2) per face
    polys = np.asarray(polys)
    edges_01 = polys[:, [0, 1]]
    edges_02 = polys[:, [0, 2]]
    edges_12 = polys[:, [1, 2]]
    all_edges = np.vstack([edges_01, edges_02, edges_12])

    # Compute edge weights (Euclidean distances) in batch
    weights = np.linalg.norm(pts[all_edges[:, 0]] - pts[all_edges[:, 1]], axis=1)

    # Build graph with all edges at once
    G = nx.Graph()
    G.add_nodes_from(range(len(pts)))
    G.add_weighted_edges_from(
        zip(all_edges[:, 0].tolist(), all_edges[:, 1].tolist(), weights.tolist())
    )

    return G


def _build_surface_csr(pts, polys):
    """Build a deduplicated symmetric weighted CSR adjacency matrix from faces."""
    n_verts = len(pts)
    if n_verts >= (1 << 31):
        raise ValueError(
            f"Vertex count {n_verts} exceeds int32 bit-packing limit for edge keys"
        )
    polys = np.asarray(polys)
    if len(polys) == 0:
        return sparse.csr_matrix((n_verts, n_verts), dtype=np.float64)
    if np.any(polys < 0) or np.any(polys >= n_verts):
        raise IndexError(
            f"Face vertex index out of range [0, {n_verts}): "
            f"min={int(polys.min())}, max={int(polys.max())}"
        )

    e0 = polys[:, [0, 1, 2]].ravel()
    e1 = polys[:, [1, 2, 0]].ravel()
    u = np.minimum(e0, e1)
    v = np.maximum(e0, e1)
    valid = u != v
    u = u[valid].astype(np.int64, copy=False)
    v = v[valid].astype(np.int64, copy=False)

    # Deduplicate undirected edges so interior edges keep 1x distance (not 2x)
    keys = (u << 32) | v
    _, unique_idx = np.unique(keys, return_index=True)
    u = u[unique_idx]
    v = v[unique_idx]

    w = np.linalg.norm(pts[u] - pts[v], axis=1).astype(np.float64)
    w = np.maximum(w, np.finfo(np.float64).tiny)

    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.concatenate([w, w])
    return sparse.csr_matrix((data, (rows, cols)), shape=(n_verts, n_verts))


@njit(cache=True)
def _dijkstra_csr_nb(indptr, indices, data, src, dst, n_verts):
    """Early-stopping binary-heap Dijkstra on a weighted CSR graph."""
    dist = np.full(n_verts, np.inf, dtype=np.float64)
    pred = np.full(n_verts, -1, dtype=np.int64)
    closed = np.zeros(n_verts, dtype=np.bool_)
    dist[src] = 0.0

    cap = 1024
    heap_d = np.empty(cap, dtype=np.float64)
    heap_v = np.empty(cap, dtype=np.int64)
    h_size = 1
    heap_d[0] = 0.0
    heap_v[0] = src

    found = False
    while h_size > 0:
        d = heap_d[0]
        u = heap_v[0]
        h_size -= 1
        if h_size > 0:
            last_d = heap_d[h_size]
            last_v = heap_v[h_size]
            idx = 0
            while True:
                left = 2 * idx + 1
                if left >= h_size:
                    break
                right = left + 1
                smallest = left
                if right < h_size and heap_d[right] < heap_d[left]:
                    smallest = right
                if heap_d[smallest] < last_d:
                    heap_d[idx] = heap_d[smallest]
                    heap_v[idx] = heap_v[smallest]
                    idx = smallest
                else:
                    break
            heap_d[idx] = last_d
            heap_v[idx] = last_v

        if closed[u]:
            continue
        closed[u] = True
        if u == dst:
            found = True
            break

        for k in range(indptr[u], indptr[u + 1]):
            v = indices[k]
            if closed[v]:
                continue
            nd = d + data[k]
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                if h_size >= cap:
                    cap *= 2
                    new_d = np.empty(cap, dtype=np.float64)
                    new_v = np.empty(cap, dtype=np.int64)
                    new_d[:h_size] = heap_d[:h_size]
                    new_v[:h_size] = heap_v[:h_size]
                    heap_d = new_d
                    heap_v = new_v
                cur = h_size
                h_size += 1
                while cur > 0:
                    parent = (cur - 1) // 2
                    if heap_d[parent] > nd:
                        heap_d[cur] = heap_d[parent]
                        heap_v[cur] = heap_v[parent]
                        cur = parent
                    else:
                        break
                heap_d[cur] = nd
                heap_v[cur] = v

    if not found:
        return np.empty(0, dtype=np.int64)

    n_p = 1
    cur = dst
    while cur != src and cur >= 0:
        n_p += 1
        cur = pred[cur]
    if cur != src:
        return np.empty(0, dtype=np.int64)
    out = np.empty(n_p, dtype=np.int64)
    cur = dst
    for i in range(n_p - 1, -1, -1):
        out[i] = cur
        cur = pred[cur]
    return out


def _shortest_path_csr(csr, src, dst):
    """Return shortest vertex path between ``src`` and ``dst`` on ``csr``, or None."""
    n_verts = csr.shape[0]
    src_i = int(src)
    dst_i = int(dst)
    if not (0 <= src_i < n_verts and 0 <= dst_i < n_verts):
        raise IndexError(
            f"Vertex index out of range [0, {n_verts}): src={src_i}, dst={dst_i}"
        )
    if src_i == dst_i:
        return [src_i]

    # When NUMBA_DISABLE_JIT=1 (e.g. coverage CI), @njit executes in pure Python;
    # dispatch to SciPy's C csgraph.dijkstra instead to avoid pure-Python loop cost.
    if not hasattr(_dijkstra_csr_nb, "signatures"):
        dist, pred = csgraph.dijkstra(
            csr, directed=False, indices=src_i, return_predecessors=True
        )
        if not np.isfinite(dist[dst_i]):
            return None
        path = []
        cur = dst_i
        while cur != src_i and cur >= 0:
            path.append(cur)
            cur = int(pred[cur])
        if cur != src_i:
            return None
        path.append(src_i)
        path.reverse()
        return path

    path = _dijkstra_csr_nb(csr.indptr, csr.indices, csr.data, src_i, dst_i, n_verts)
    if path.size == 0:
        return None
    return path.tolist()


def _find_farthest_vertex(start, candidates, pts):
    """Find the vertex in candidates farthest from start.

    Parameters
    ----------
    start : int
        Starting vertex index.
    candidates : array-like
        Candidate vertex indices to search.
    pts : ndarray of shape (V, 3)
        Vertex coordinates.

    Returns
    -------
    farthest : int
        Index of the farthest vertex.
    max_dist : float
        Distance to the farthest vertex.
    """
    candidates = np.fromiter(candidates, dtype=int)
    if len(candidates) == 0:
        return start, 0.0
    dists = np.linalg.norm(pts[candidates] - pts[start], axis=1)
    idx = np.argmax(dists)
    return candidates[idx], dists[idx]


def ensure_continuous_cuts(
    vertex_dict,
    subject,
    hemi,
    solid_keys=None,
    subjects_dir=None,
    pts_inflated=None,
    polys=None,
    pts_fiducial=None,
):
    """
    Make cuts continuous using Euclidean distances on the inflated surface for speed.

    Parameters
    ----------
    vertex_dict : dict
        Dictionary containing medial wall and cut vertices.
    subject : str
        Subject identifier.
    hemi : str
        Hemisphere identifier ('lh' or 'rh').
    solid_keys : set of str, optional
        Keys that denote *solid* removed regions (2D areas, not 1D cut lines) and should
        be skipped by continuity repair. Defaults to ``_SOLID_REGION_KEYS``
        (``{"mwall", "excluded"}``) when None.
    subjects_dir : str, optional
        Path to the FreeSurfer subjects directory. If None, uses ``$SUBJECTS_DIR``.
    pts_inflated : ndarray of shape (V, 3), optional
        Preloaded inflated surface vertex coordinates.
    polys : ndarray of shape (F, 3), optional
        Preloaded triangle face indices.
    pts_fiducial : ndarray of shape (V, 3), optional
        Preloaded fiducial surface vertex coordinates.

    Returns
    -------
    vertex_dict : dict
        Updated dictionary with continuous cuts.

    Notes
    -----
    Every key in ``vertex_dict`` that is not in ``solid_keys`` and not underscore-prefixed
    gets continuity repair. Solid 2D removed regions (e.g. the medial wall, or a parcel
    complement) must be listed in ``solid_keys`` -- the defaults cover the shipped
    ``mwall`` and the demo's ``excluded``. This matters because repairing a
    multi-component solid region connects its components with shortest paths that cut
    straight through the patch, silently deleting a line of patch vertices. "Solid vs
    thin" cannot be inferred geometrically: a dilated relaxation cut is thin by intent
    but can look solid by any interior-vertex or interior-fraction test.
    """
    solid_keys = _SOLID_REGION_KEYS if solid_keys is None else frozenset(solid_keys)

    # Get INFLATED surface geometry instead of fiducial
    if pts_inflated is None or polys is None:
        print("Loading inflated surface...")
        loaded_pts, loaded_polys = load_surface(
            subject, "inflated", hemi, subjects_dir=subjects_dir
        )
        if pts_inflated is None:
            pts_inflated = loaded_pts
        if polys is None:
            polys = loaded_polys

    # Also get fiducial for accurate path finding
    if pts_fiducial is None:
        try:
            pts_fiducial, _ = load_surface(
                subject, "fiducial", hemi, subjects_dir=subjects_dir
            )
        except FileNotFoundError:
            print("Fiducial surface not found, computing it from smoothwm and pial.")
            # Need to compute it from smoothwm and pial
            pts_wm, _ = load_surface(
                subject, "smoothwm", hemi, subjects_dir=subjects_dir
            )
            pts_pial, _ = load_surface(subject, "pial", hemi, subjects_dir=subjects_dir)
            pts_fiducial = (pts_wm + pts_pial) / 2.0

    # Create sparse surface graph for path finding (using fiducial)
    print("Creating surface graph...")
    csr = _build_surface_csr(pts_fiducial, polys)

    # Process every thin-cut key in the template. Solid removed regions (listed in
    # solid_keys) are skipped: they are already a single connected blob, so "making them
    # continuous" is a meaningless no-op on a huge subgraph. Internal bookkeeping keys
    # (e.g. "_hole_fill") are skipped too. This lets a custom cut (e.g. a relaxation cut
    # on an arbitrary patch) get continuity repair, not just the five shipped anatomical
    # cuts.
    cut_keys = [
        key
        for key in vertex_dict
        if key not in solid_keys and not str(key).startswith("_")
    ]
    for cut_key in cut_keys:
        if len(vertex_dict[cut_key]) == 0:
            continue

        print(f"Processing {cut_key}...")
        cut_arr = np.unique(np.asarray(list(vertex_dict[cut_key]), dtype=np.int64))
        if (cut_arr < 0).any() or (cut_arr >= len(pts_fiducial)).any():
            raise IndexError(
                f"Cut {cut_key!r} contains out-of-range vertex index for "
                f"mesh with {len(pts_fiducial)} vertices"
            )

        # Step 1: Find connected components on induced cut subgraph
        sub_csr = csr[cut_arr][:, cut_arr]
        n_comp, labels = csgraph.connected_components(sub_csr, directed=False)

        if n_comp == 1:
            print(f"{cut_key} is already continuous.")
            continue

        print(f"{cut_key} has {n_comp} disconnected components")

        # Step 2: Find endpoints of each component using Euclidean distances
        sub_deg = np.diff(sub_csr.indptr)
        component_list = [cut_arr[labels == comp_id] for comp_id in range(n_comp)]
        component_endpoints = []

        for comp_id, comp_verts in enumerate(component_list):
            if len(comp_verts) == 1:
                # Single vertex component
                v0 = int(comp_verts[0])
                component_endpoints.append((v0, v0))
                continue

            comp_mask = labels == comp_id
            deg1_vertices = comp_verts[sub_deg[comp_mask] == 1]

            if len(deg1_vertices) > 0:
                if len(deg1_vertices) == 1:
                    start = int(deg1_vertices[0])
                    end, _ = _find_farthest_vertex(start, comp_verts, pts_inflated)
                    component_endpoints.append((start, int(end)))
                else:
                    start, end, _ = _find_geometric_endpoints(
                        deg1_vertices, pts_inflated
                    )
                    component_endpoints.append((int(start), int(end)))
            else:
                # No degree-1 vertices - find diameter using two-pass approach
                start = int(comp_verts[0])
                far_vertex, _ = _find_farthest_vertex(start, comp_verts, pts_inflated)
                end, _ = _find_farthest_vertex(far_vertex, comp_verts, pts_inflated)
                component_endpoints.append((int(far_vertex), int(end)))

        # Step 3: Find global start and end points using Euclidean distances
        flat_endpoints = [
            (v, comp_idx)
            for comp_idx, (start, end) in enumerate(component_endpoints)
            for v in (start, end)
        ]

        ep_vertices = np.array([v for v, _ in flat_endpoints], dtype=np.int64)
        ep_comps = np.array([c for _, c in flat_endpoints], dtype=np.int64)
        ep_coords = pts_inflated[ep_vertices]
        ep_dist_matrix = cdist(ep_coords, ep_coords)

        # Mask out same-component pairs by setting their distance to -1
        same_comp = ep_comps[:, None] == ep_comps[None, :]
        ep_dist_matrix[same_comp] = -1

        # Defensive: if all pairs are same-component (should not happen since
        # we only reach here with 2+ components), fall back to first two endpoints
        if ep_dist_matrix.max() < 0:
            global_start_idx, global_end_idx = 0, min(1, len(flat_endpoints) - 1)
        else:
            global_start_idx, global_end_idx = np.unravel_index(
                ep_dist_matrix.argmax(), ep_dist_matrix.shape
            )

        # Get global endpoints
        global_start, start_comp = flat_endpoints[global_start_idx]
        global_end, end_comp = flat_endpoints[global_end_idx]

        print(f"Global start: vertex {global_start} in component {start_comp}")
        print(f"Global end: vertex {global_end} in component {end_comp}")

        # Step 4: Connect components from start to end
        # Initialize with original vertices
        final_vertices = set(cut_arr.tolist())

        # Track connected, remaining, and unreachable components
        connected = {start_comp}
        remaining = set(range(n_comp)) - connected
        unreachable = set()

        # If start and end are in same component, no need to connect
        if start_comp == end_comp:
            print("Start and end are in same component, no need to connect.")
            continue

        # Connect components in sequence
        while remaining and end_comp in remaining:
            # Find closest remaining component to any connected component
            min_dist = float("inf")
            best_remain = None
            closest_v1 = None
            closest_v2 = None

            for conn_idx in connected:
                conn_verts = component_list[conn_idx]
                conn_coords = pts_inflated[conn_verts]

                for remain_idx in remaining:
                    if remain_idx in unreachable:
                        continue
                    remain_verts = component_list[remain_idx]
                    remain_coords = pts_inflated[remain_verts]

                    dist_matrix = cdist(conn_coords, remain_coords)
                    min_idx = np.unravel_index(dist_matrix.argmin(), dist_matrix.shape)
                    dist = dist_matrix[min_idx]

                    if dist < min_dist:
                        min_dist = dist
                        best_remain = remain_idx
                        closest_v1 = int(conn_verts[min_idx[0]])
                        closest_v2 = int(remain_verts[min_idx[1]])

            if closest_v1 is not None and closest_v2 is not None:
                path = _shortest_path_csr(csr, closest_v1, closest_v2)
                if path is not None:
                    final_vertices.update(path)
                    connected.add(best_remain)
                    remaining.remove(best_remain)
                    print(
                        f"Connected component {best_remain} with path of length {len(path)}"
                    )
                    if best_remain == end_comp:
                        break
                else:
                    print(
                        f"Warning: No path between closest vertices ({closest_v1}, {closest_v2})"
                    )
                    if best_remain == end_comp:
                        break
                    unreachable.add(best_remain)
                    remaining.remove(best_remain)
            else:
                print("Warning: Could not connect all components")
                break

        # Step 5: Ensure global start and end points are connected
        final_arr = np.fromiter(final_vertices, dtype=np.int64)
        final_arr.sort()
        sub_final = csr[final_arr][:, final_arr]
        gs_pos = int(np.searchsorted(final_arr, global_start))
        ge_pos = int(np.searchsorted(final_arr, global_end))
        path = _shortest_path_csr(sub_final, gs_pos, ge_pos)
        if path is not None:
            print(f"Verified connection from start to end: path length {len(path)}")
        else:
            direct_path = _shortest_path_csr(csr, global_start, global_end)
            if direct_path is not None:
                final_vertices.update(direct_path)
                print(f"Added direct path from start to end: length {len(direct_path)}")
            else:
                print("Warning: Could not connect global endpoints")

        # Update the vertex dictionary
        vertex_dict[cut_key] = np.array(sorted(final_vertices), dtype=np.int64)
        print(
            f"Final continuous cut has {len(final_vertices)} vertices "
            f"(originally {len(cut_arr)})"
        )

    return vertex_dict


def _find_trapped_vertices(G, excluded, mwall_set, anchor):
    """Find vertices that would become isolated if excluded vertices are removed.

    A vertex is "trapped" if its only connections to the main patch go through
    the excluded set (mwall + cut). These trapped vertices would form holes in
    the patch and should be added to the cut.

    Parameters
    ----------
    G : networkx.Graph
        Surface graph.
    excluded : set
        Vertices that are excluded (mwall + geodesic path).
    mwall_set : set
        Medial wall vertices.
    anchor : int
        The anchor vertex (end of geodesic path, adjacent to mwall).

    Returns
    -------
    list
        Trapped vertices that should be added to the cut.
    """
    # Find all non-mwall, non-cut neighbors of the anchor
    potential_trapped = set()
    for neighbor in G.neighbors(anchor):
        if neighbor not in excluded:
            potential_trapped.add(neighbor)

    if not potential_trapped:
        return []

    # For each potential trapped vertex, check if it can reach a "safe" vertex
    # (one that's far from the excluded set) without going through excluded
    trapped = set()
    for v in potential_trapped:
        # Use BFS to check connectivity to the rest of the mesh
        # If we can reach many vertices without going through excluded,
        # then v is connected to the main patch and not trapped
        visited = {v}
        queue = deque([v])

        while queue and len(visited) < TRAPPED_VERTEX_MAX_BFS:
            current = queue.popleft()
            for neighbor in G.neighbors(current):
                if neighbor not in visited and neighbor not in excluded:
                    visited.add(neighbor)
                    queue.append(neighbor)

        # If we could only reach a small number of vertices, it's trapped
        if len(visited) < TRAPPED_VERTEX_MIN_REACHABLE:
            trapped.add(v)
            # Also add any other vertices in this small isolated region
            trapped.update(visited)

    return list(trapped)


def fill_holes_in_patch(faces, excluded_vertices):
    """Fill holes in a patch by excluding hole boundary vertices.

    A patch should have exactly one boundary loop (the outer boundary). Multiple
    boundary loops indicate holes in the patch. This function detects holes and
    returns the additional vertices that should be excluded to fill them.

    This function also handles T-junctions, where a hole boundary shares a vertex
    with the main boundary, creating vertices with >2 boundary neighbors. Such
    vertices are treated as hole vertices and excluded to allow proper loop detection.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle face indices for the full surface.
    excluded_vertices : set
        Set of vertex indices to exclude (medial wall + cuts).

    Returns
    -------
    hole_vertices : set
        Additional vertices to exclude to fill holes. Empty set if no holes.
    """
    # Convert first so Python lists are supported before checking .size
    faces = np.asarray(faces, dtype=np.int64)
    if faces.size == 0:
        return set()
    if np.any(faces < 0):
        raise ValueError(f"Face indices must be non-negative (min={int(faces.min())})")

    n_verts = int(faces.max()) + 1
    if n_verts >= (1 << 31):
        raise ValueError(
            f"Vertex count {n_verts} exceeds int32 bit-packing limit for edge keys"
        )

    in_patch = np.ones(n_verts, dtype=bool)
    for v in excluded_vertices:
        vi = int(v)
        if 0 <= vi < n_verts:
            in_patch[vi] = False

    all_hole_vertices = set()

    for iteration in range(HOLE_FILL_MAX_ITERATIONS):
        # Build patch faces via vectorized vertex membership mask
        face_mask = (
            in_patch[faces[:, 0]] & in_patch[faces[:, 1]] & in_patch[faces[:, 2]]
        )
        patch_faces = faces[face_mask]

        if len(patch_faces) == 0:
            break

        # Extract boundary edges (appearing in exactly 1 face) using bit-packed int64 keys
        e0 = patch_faces[:, [0, 1, 2]].ravel()
        e1 = patch_faces[:, [1, 2, 0]].ravel()
        u = np.minimum(e0, e1)
        v = np.maximum(e0, e1)
        keys = np.sort((u << 32) | v)
        diff_prev = np.empty(len(keys), dtype=bool)
        diff_prev[0] = True
        diff_prev[1:] = keys[1:] != keys[:-1]
        diff_next = np.empty(len(keys), dtype=bool)
        diff_next[:-1] = keys[:-1] != keys[1:]
        diff_next[-1] = True
        boundary_keys = keys[diff_prev & diff_next]

        if boundary_keys.size == 0:
            break

        # Detect T-junction vertices (boundary vertices with >2 boundary neighbors)
        bnd_u = boundary_keys >> 32
        bnd_v = boundary_keys & 0xFFFFFFFF
        non_self = bnd_u != bnd_v
        bnd_deg = np.bincount(
            np.concatenate([bnd_u[non_self], bnd_v[non_self]]), minlength=n_verts
        )
        tjunction_vertices = np.flatnonzero(bnd_deg > 2)

        if tjunction_vertices.size > 0:
            # T-junctions found: mark them as hole vertices and continue
            # This "breaks" the junction, allowing proper loop detection next iteration
            print(
                f"  Iteration {iteration + 1}: Found {tjunction_vertices.size} "
                f"T-junction vertices, excluding them"
            )
            in_patch[tjunction_vertices] = False
            all_hole_vertices.update(tjunction_vertices.tolist())
            continue

        # No T-junctions: count boundary loops normally
        n_loops, loops = count_boundary_loops(patch_faces)

        if n_loops <= 1:
            # No holes (or no boundary - shouldn't happen)
            break

        # Find the largest loop (main boundary) and mark smaller ones as holes
        loops_sorted = sorted(loops, key=len, reverse=True)
        hole_loops = loops_sorted[1:]

        # Collect all vertices in hole boundary loops
        new_hole_vertices = set()
        for loop in hole_loops:
            new_hole_vertices.update(int(x) for x in loop)

        if not new_hole_vertices:
            break

        print(
            f"  Iteration {iteration + 1}: Found {len(hole_loops)} hole(s) with "
            f"{len(new_hole_vertices)} boundary vertices"
        )
        idx_arr = np.fromiter(new_hole_vertices, dtype=np.int64)
        in_patch[idx_arr] = False
        all_hole_vertices.update(new_hole_vertices)
    else:
        # Loop completed without break - max iterations reached
        warnings.warn(
            f"Hole filling reached maximum iterations ({HOLE_FILL_MAX_ITERATIONS}). "
            "This may indicate unexpected mesh topology. "
            f"Total hole vertices found: {len(all_hole_vertices)}"
        )

    return all_hole_vertices


def refine_cuts_with_geodesic(
    vertex_dict,
    subject,
    hemi,
    medial_wall_vertices=None,
    subjects_dir=None,
    pts_inflated=None,
    polys=None,
    pts_fiducial=None,
):
    """
    Refine cuts by replacing them with geodesic shortest paths between endpoints.

    This function takes projected cuts (which may have some wiggling from registration)
    and replaces them with the shortest geodesic path on the target surface between
    the cut endpoints. This should produce more anatomically direct cuts and reduce
    distortion during flattening.

    Parameters
    ----------
    vertex_dict : dict
        Dictionary containing medial wall and cut vertices.
    subject : str
        Subject identifier.
    hemi : str
        Hemisphere identifier ('lh' or 'rh').
    medial_wall_vertices : array-like, optional
        Vertices of the medial wall. If provided, endpoints will be chosen from
        vertices that border the medial wall. If None, uses geometric endpoints.
    subjects_dir : str, optional
        Path to the FreeSurfer subjects directory. If None, uses ``$SUBJECTS_DIR``.
    pts_inflated : ndarray of shape (V, 3), optional
        Preloaded inflated surface vertex coordinates.
    polys : ndarray of shape (F, 3), optional
        Preloaded triangle face indices.
    pts_fiducial : ndarray of shape (V, 3), optional
        Preloaded fiducial surface vertex coordinates.

    Returns
    -------
    vertex_dict : dict
        Updated dictionary with geodesically refined cuts.
    """
    print("\n=== Refining cuts with geodesic shortest paths ===")

    # Create a copy to avoid modifying the input dict in-place
    vertex_dict = {k: np.array(v) for k, v in vertex_dict.items()}

    # Load fiducial surface for accurate geodesic distances
    if pts_fiducial is None or polys is None:
        print("Loading fiducial surface...")
        try:
            loaded_fid, loaded_polys = load_surface(
                subject, "fiducial", hemi, subjects_dir=subjects_dir
            )
        except FileNotFoundError:
            print("Fiducial surface not found, computing it from smoothwm and pial.")
            pts_wm, _ = load_surface(
                subject, "smoothwm", hemi, subjects_dir=subjects_dir
            )
            pts_pial, loaded_polys = load_surface(
                subject, "pial", hemi, subjects_dir=subjects_dir
            )
            loaded_fid = (pts_wm + pts_pial) / 2.0
        if pts_fiducial is None:
            pts_fiducial = loaded_fid
        if polys is None:
            polys = loaded_polys

    # Also load inflated for reference
    if pts_inflated is None:
        pts_inflated, _ = load_surface(
            subject, "inflated", hemi, subjects_dir=subjects_dir
        )

    # Create surface graph with geodesic weights
    print("Creating surface graph with geodesic weights...")
    G = _build_surface_graph(pts_fiducial, polys)

    # Convert medial wall to set for fast lookup
    mwall_set = set(medial_wall_vertices) if medial_wall_vertices is not None else set()

    # Process each cut in the vertex_dict (excluding solid regions like mwall/excluded)
    for cut_key in vertex_dict.keys():
        if cut_key in _SOLID_REGION_KEYS or str(cut_key).startswith("_"):
            continue
        if len(vertex_dict[cut_key]) == 0:
            continue

        print(f"\nRefining {cut_key}...")
        cut_vertices = vertex_dict[cut_key]

        if len(cut_vertices) < 2:
            print(f"  {cut_key} has fewer than 2 vertices, skipping")
            continue

        # Step 1: Find endpoints of the cut
        # Strategy:
        # - Start point: cut vertex FARTHEST from medial wall (in the cortex)
        # - End point: optimal anchor on medial wall border that creates a path
        #   with maximum clearance from the medial wall
        if mwall_set:
            mwall_list = list(mwall_set)
            mwall_coords = pts_inflated[mwall_list]
            cut_coords = pts_inflated[cut_vertices]

            # For each cut vertex, find minimum Euclidean distance to any medial wall
            # vertex. We use Euclidean rather than geodesic distance here for
            # efficiency, since we only need a rough proximity measure to identify
            # which cut vertices are "near" the medial wall.
            dist_to_mwall = cdist(cut_coords, mwall_coords).min(axis=1)

            # Start point: cut vertex FARTHEST from medial wall
            farthest_idx = np.argmax(dist_to_mwall)
            start = cut_vertices[farthest_idx]
            start_dist_to_mwall = dist_to_mwall[farthest_idx]

            print(
                f"  Start (farthest from mwall): vertex {start} "
                f"(dist to mwall: {start_dist_to_mwall:.2f}mm)"
            )

            # Build set of medial wall border vertices (non-mwall vertices adjacent
            # to mwall). These are potential anchor points for cuts.
            mwall_border_set = set()
            for mw_v in mwall_set:
                for neighbor in G.neighbors(mw_v):
                    if neighbor not in mwall_set:
                        mwall_border_set.add(neighbor)

            # Find cut vertices that are near the medial wall (potential anchor region).
            # These define the region where we should look for anchor points.
            cut_near_mwall_mask = dist_to_mwall < NEAR_MWALL_THRESHOLD_MM
            if not cut_near_mwall_mask.any():
                # If no cut vertices are near mwall, use the closest one
                cut_near_mwall_mask = np.zeros(len(cut_vertices), dtype=bool)
                cut_near_mwall_mask[np.argmin(dist_to_mwall)] = True

            cut_near_mwall = cut_vertices[cut_near_mwall_mask]
            cut_near_mwall_coords = pts_inflated[cut_near_mwall]

            # Find candidate anchor points: mwall border vertices near the cut's
            # mwall-adjacent region.
            candidate_anchors = []
            for border_v in mwall_border_set:
                border_coord = pts_inflated[border_v]
                dist_to_cut = np.linalg.norm(
                    cut_near_mwall_coords - border_coord, axis=1
                ).min()
                if dist_to_cut < ANCHOR_SEARCH_RADIUS_MM:
                    candidate_anchors.append(border_v)

            if not candidate_anchors:
                # Fallback: use nearest border vertex to closest cut vertex
                closest_cut_v = cut_vertices[np.argmin(dist_to_mwall)]
                min_dist = float("inf")
                for border_v in mwall_border_set:
                    dist = np.linalg.norm(
                        pts_inflated[border_v] - pts_inflated[closest_cut_v]
                    )
                    if dist < min_dist:
                        min_dist = dist
                        candidate_anchors = [border_v]

            # Check if we have any candidate anchors (mwall_border_set might be empty)
            if not candidate_anchors:
                print(
                    "  WARNING: No candidate anchors found on medial wall border. "
                    "Using geometric endpoints."
                )
                start, end, _ = _find_geometric_endpoints(cut_vertices, pts_inflated)
            else:
                print(
                    f"  Found {len(candidate_anchors)} candidate anchor points on mwall"
                )

                # Evaluate each candidate anchor: find the one whose geodesic path
                # to start has the maximum minimum distance from the medial wall
                best_anchor = candidate_anchors[0]
                best_min_clearance = -1
                found_valid_path = False

                for anchor in candidate_anchors:
                    try:
                        path = nx.shortest_path(G, start, anchor, weight="weight")

                        # Compute minimum distance to mwall along this path
                        path_coords = pts_inflated[path]
                        path_to_mwall_dists = cdist(path_coords, mwall_coords).min(
                            axis=1
                        )
                        min_clearance = path_to_mwall_dists.min()

                        if min_clearance > best_min_clearance:
                            best_min_clearance = min_clearance
                            best_anchor = anchor
                            found_valid_path = True

                    except nx.NetworkXNoPath:
                        continue

                if found_valid_path:
                    end = best_anchor
                    print(
                        f"  Best anchor: vertex {end} "
                        f"(path min clearance: {best_min_clearance:.2f}mm)"
                    )
                else:
                    # No valid geodesic path to any anchor - use geometric fallback
                    print(
                        "  WARNING: No valid geodesic path to any anchor. "
                        "Using geometric endpoints."
                    )
                    start, end, _ = _find_geometric_endpoints(
                        cut_vertices, pts_inflated
                    )

        else:
            # No medial wall provided - use geometric endpoints
            start, end, max_cut_dist = _find_geometric_endpoints(
                cut_vertices, pts_inflated
            )
            print(
                f"  No medial wall provided, using geometric endpoints: "
                f"{start}, {end} (dist: {max_cut_dist:.2f}mm)"
            )

        # Step 2: Compute geodesic shortest path between endpoints
        try:
            geodesic_path = nx.shortest_path(G, start, end, weight="weight")

            # Calculate path length
            path_length = sum(
                G[geodesic_path[i]][geodesic_path[i + 1]]["weight"]
                for i in range(len(geodesic_path) - 1)
            )

            print(f"  Original cut: {len(cut_vertices)} vertices")
            print(
                f"  Geodesic path: {len(geodesic_path)} vertices, length: {path_length:.2f}"
            )

            # Step 3: Find and include any trapped vertices
            # A vertex is "trapped" if excluding mwall + geodesic_path would
            # isolate it from the rest of the patch (creating a hole)
            geodesic_set = set(geodesic_path)
            excluded = mwall_set | geodesic_set

            # Find vertices that would be trapped by this cut
            trapped_vertices = _find_trapped_vertices(
                G,
                excluded,
                mwall_set,
                geodesic_path[-1],  # anchor is last vertex
            )

            if trapped_vertices:
                print(
                    f"  Found {len(trapped_vertices)} trapped vertices, adding to cut"
                )
                geodesic_path = list(geodesic_path) + list(trapped_vertices)

            # Step 4: Replace cut with geodesic path + trapped vertices
            vertex_dict[cut_key] = np.array(geodesic_path)

            # Calculate reduction
            original_len = len(cut_vertices)
            new_len = len(geodesic_path)
            reduction_pct = 100 * (1 - new_len / original_len)
            print(f"  Reduced by {reduction_pct:.1f}%")

        except nx.NetworkXNoPath:
            print(
                f"  WARNING: No path found between {start} and {end}, keeping original cut"
            )
        except Exception as e:
            print(f"  ERROR: Failed to compute geodesic path: {e}")
            print("  Keeping original cut")

    # Post-processing: find and absorb any isolated small regions that would
    # create holes in the patch
    all_vertices = set(G.nodes())
    excluded_final = set()

    # Collect all excluded vertices
    if mwall_set:
        excluded_final.update(mwall_set)
    for key in vertex_dict.keys():
        if key == "mwall":
            continue
        if len(vertex_dict[key]) > 0:
            excluded_final.update(int(v) for v in vertex_dict[key])

    # Find connected components of patch vertices
    patch_vertices = all_vertices - excluded_final
    patch_subgraph = G.subgraph(patch_vertices)
    components = list(nx.connected_components(patch_subgraph))

    if len(components) > 1:
        # Find the largest component (main patch)
        components.sort(key=len, reverse=True)
        isolated_regions = components[1:]

        total_isolated = sum(len(c) for c in isolated_regions)
        print(
            f"\nPost-processing: Found {len(isolated_regions)} isolated regions "
            f"({total_isolated} vertices total)"
        )

        # Add isolated vertices to the nearest cut
        for region in isolated_regions:
            region_vertices = list(region)
            # Find which cut is nearest to this region
            best_cut = None
            best_dist = float("inf")

            for key in vertex_dict.keys():
                if key in _SOLID_REGION_KEYS or str(key).startswith("_"):
                    continue
                if len(vertex_dict[key]) > 0:
                    cut_verts = vertex_dict[key]
                    cut_coords = pts_fiducial[cut_verts]
                    region_coords = pts_fiducial[region_vertices]
                    dists = cdist(region_coords, cut_coords)
                    min_dist = dists.min()
                    if min_dist < best_dist:
                        best_dist = min_dist
                        best_cut = key

            if best_cut is not None:
                print(f"  Adding {len(region_vertices)} vertices to {best_cut}")
                vertex_dict[best_cut] = np.concatenate(
                    [vertex_dict[best_cut], np.array(region_vertices)]
                )

    return vertex_dict


def map_label_surface(
    src_sphere, trg_sphere, src_label_idx, nearest_src=None, trg_tree=None
):
    """Map surface vertex indices between subjects via ``sphere.reg`` nearest neighbors.

    Reproduces FreeSurfer's ``mri_label2label --regmethod surface`` as the union
    of two nearest-neighbor passes on the registered sphere:

    - *pull* (target-driven): include every target vertex whose nearest source
      vertex is in ``src_label_idx``.
    - *push* (source-driven): include the nearest target vertex for each vertex in
      ``src_label_idx`` (recovering boundary target vertices when target density
      differs from source density).

    Parameters
    ----------
    src_sphere : ndarray of shape (Ns, 3)
        Source ``sphere.reg`` coordinates.
    trg_sphere : ndarray of shape (Nt, 3)
        Target ``sphere.reg`` coordinates.
    src_label_idx : array-like of int
        Source-subject vertex indices to map.
    nearest_src : ndarray of shape (Nt,), optional
        Precomputed target-to-nearest-source index array (shared across cuts).
    trg_tree : scipy.spatial.cKDTree, optional
        Prebuilt ``cKDTree(trg_sphere)`` (shared across cuts).

    Returns
    -------
    ndarray of int64
        Sorted unique target-subject vertex indices.
    """
    src_label = np.unique(np.asarray(src_label_idx, dtype=np.int64))
    if src_label.size == 0:
        return np.array([], dtype=np.int64)

    if nearest_src is None:
        _, nearest_src = cKDTree(src_sphere).query(trg_sphere, k=1)
    in_label = np.zeros(src_sphere.shape[0], dtype=bool)
    in_label[src_label] = True
    pull = np.nonzero(in_label[nearest_src])[0]

    if trg_tree is None:
        trg_tree = cKDTree(trg_sphere)
    _, push = trg_tree.query(src_sphere[src_label], k=1)

    return np.union1d(pull, push).astype(np.int64)


def _load_sphere_reg(subject, hemi, subjects_dir=None, search_freesurfer_home=False):
    """Load ``{hemi}.sphere.reg`` coordinates from candidate subjects directories."""
    candidates = []
    fs_home = os.environ.get("FREESURFER_HOME")
    for candidate in (
        subjects_dir,
        os.environ.get("SUBJECTS_DIR"),
        os.path.join(fs_home, "subjects")
        if (search_freesurfer_home and fs_home)
        else None,
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    if not candidates:
        coords, _ = load_surface(subject, "sphere.reg", hemi, subjects_dir=None)
        return np.asarray(coords, dtype=np.float64)

    checked = []
    for cand in candidates:
        try:
            coords, _ = load_surface(subject, "sphere.reg", hemi, subjects_dir=cand)
            return np.asarray(coords, dtype=np.float64)
        except FileNotFoundError:
            checked.append(os.path.join(cand, subject, "surf", f"{hemi}.sphere.reg"))

    raise FileNotFoundError(
        f"Could not find {hemi}.sphere.reg for '{subject}'. Checked:\n  - "
        + "\n  - ".join(checked)
        + f"\nProvide {subject}/surf/{hemi}.sphere.reg in your subjects directory, "
        "$SUBJECTS_DIR, or $FREESURFER_HOME/subjects."
    )


def map_cuts_to_subject(
    vertex_dict,
    target_subject,
    hemi,
    source_subject="fsaverage",
    subjects_dir=None,
    src_sphere=None,
    trg_sphere=None,
):
    """Map cutting vertices from a source subject to a target subject via ``sphere.reg``.

    Uses pure-Python ``cKDTree`` ``union(pull, push)`` nearest-neighbor lookup on
    ``{hemi}.sphere.reg``, matching ``mri_label2label --regmethod surface`` without
    requiring a FreeSurfer installation.

    Parameters
    ----------
    vertex_dict : dict
        Dictionary mapping cut names to sequences/arrays of source vertex indices.
    target_subject : str
        Subject ID for the target subject.
    hemi : str
        Hemisphere (``'lh'`` or ``'rh'``).
    source_subject : str, optional
        Source subject ID (default: ``"fsaverage"``).
    subjects_dir : str, optional
        Subjects directory containing ``target_subject`` (and optionally
        ``source_subject``). Falls back to ``$SUBJECTS_DIR``, and for
        ``source_subject`` also ``$FREESURFER_HOME/subjects``.
    src_sphere : ndarray of shape (Ns, 3), optional
        Preloaded source ``sphere.reg`` coordinates.
    trg_sphere : ndarray of shape (Nt, 3), optional
        Preloaded target ``sphere.reg`` coordinates.

    Returns
    -------
    dict
        Dictionary with the same keys as ``vertex_dict``, mapped to target-subject
        vertex index arrays.
    """
    if src_sphere is None:
        src_sphere = _load_sphere_reg(
            source_subject, hemi, subjects_dir=subjects_dir, search_freesurfer_home=True
        )
    else:
        src_sphere = np.asarray(src_sphere, dtype=np.float64)

    if trg_sphere is None:
        trg_sphere = _load_sphere_reg(
            target_subject,
            hemi,
            subjects_dir=subjects_dir,
            search_freesurfer_home=False,
        )
    else:
        trg_sphere = np.asarray(trg_sphere, dtype=np.float64)

    # Precompute KD-tree lookups once and reuse across all cuts
    _, nearest_src = cKDTree(src_sphere).query(trg_sphere, k=1)
    trg_tree = cKDTree(trg_sphere)

    mapped_cuts = {}
    for cut_name, vertices in vertex_dict.items():
        if not isinstance(vertices, (list, np.ndarray)) or len(vertices) == 0:
            print(f"Warning: No vertices for {cut_name}, skipping")
            mapped_cuts[cut_name] = np.array([], dtype=np.int64)
            continue

        mapped_vertices = map_label_surface(
            src_sphere,
            trg_sphere,
            vertices,
            nearest_src=nearest_src,
            trg_tree=trg_tree,
        )
        mapped_cuts[cut_name] = mapped_vertices
        print(
            f"Successfully mapped {len(vertices)} source vertices to "
            f"{len(mapped_vertices)} target vertices for {cut_name}"
        )

    return mapped_cuts
