"""JAX-free mesh topology, projection, area, and snapshot callback utilities.

Shared by both ``pyflatten`` (``algorithm.py``) and ``riga`` (``riga.py``) so
the RIGA backend has zero dependency on JAX/XLA.
"""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict

import igl
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


class TopologyError(Exception):
    """Raised when surface topology is incompatible with flattening."""

    pass


def remove_isolated_vertices(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove vertices not referenced by any face, return reindexed mesh.

    Args:
        vertices: (V, 3) vertex coordinates
        faces: (F, 3) face indices

    Returns:
        Tuple of (new_vertices, new_faces, used_vertex_indices)
    """
    used = np.unique(faces)
    old_to_new = np.full(len(vertices), -1)
    old_to_new[used] = np.arange(len(used))
    return vertices[used], old_to_new[faces], used


def remove_small_components(
    vertices: np.ndarray,
    faces: np.ndarray,
    max_small_component_size: int = 20,
    warn_medium_threshold: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove small disconnected components, keeping only the largest.

    This function identifies connected components in the mesh and removes
    any components with at most max_small_component_size vertices. This is
    useful for cleaning up small isolated triangles that can cause topology
    errors (Euler characteristic != 1).

    The function is conservative: it only removes very small components
    (default <= 20 vertices) to avoid masking more serious topology issues.
    If medium-sized disconnected components are found, a warning is raised.

    Parameters
    ----------
    vertices : ndarray of shape (V, 3)
        Vertex coordinates.
    faces : ndarray of shape (F, 3)
        Face indices.
    max_small_component_size : int, default=20
        Maximum size of components to automatically remove. Components larger
        than this will not be removed.
    warn_medium_threshold : int, default=100
        If a secondary component is larger than max_small_component_size but
        smaller than this threshold, a warning is logged.

    Returns
    -------
    new_vertices : ndarray of shape (V', 3)
        Vertices after removing small components.
    new_faces : ndarray of shape (F', 3)
        Faces after removing small components.
    used_vertex_indices : ndarray of shape (V',)
        Original indices of the kept vertices.

    Raises
    ------
    TopologyError
        If a secondary component is found that is larger than
        warn_medium_threshold, indicating a potentially serious issue.
    """
    logger = logging.getLogger(__name__)
    n_verts = len(vertices)

    row = np.concatenate(
        [faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    )
    col = np.concatenate(
        [faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    )
    data = np.ones(len(row), dtype=np.int8)
    adj = csr_matrix((data, (row, col)), shape=(n_verts, n_verts))

    n_components, labels = connected_components(adj, directed=False)

    if n_components == 1:
        return vertices, faces, np.arange(n_verts)

    component_sizes = np.bincount(labels, minlength=n_components)

    largest_idx = np.argmax(component_sizes)
    largest_size = component_sizes[largest_idx]

    secondary_sizes = np.delete(component_sizes, largest_idx)
    max_secondary_size = secondary_sizes.max()

    if max_secondary_size > warn_medium_threshold:
        raise TopologyError(
            f"Mesh has {n_components} disconnected components. "
            f"Largest: {largest_size:,} vertices, "
            f"secondary: {max_secondary_size:,} vertices. "
            f"The secondary component is too large (>{warn_medium_threshold}) "
            f"to be an isolated triangle artifact. "
            f"This indicates a fundamental issue with the patch creation."
        )

    if max_secondary_size > max_small_component_size:
        logger.warning(
            f"Mesh has {n_components} disconnected components. "
            f"Largest: {largest_size:,} vertices, "
            f"secondary: {max_secondary_size:,} vertices. "
            f"Secondary component is larger than {max_small_component_size} vertices."
        )

    small_component_mask = component_sizes <= max_small_component_size
    small_component_mask[largest_idx] = False
    small_component_labels = np.where(small_component_mask)[0]

    remove_mask = np.isin(labels, small_component_labels)

    if not remove_mask.any():
        return vertices, faces, np.arange(n_verts)

    removed_sizes = component_sizes[small_component_labels]
    n_removed_verts = remove_mask.sum()
    logger.info(
        f"Removing {len(small_component_labels)} small disconnected component(s) "
        f"with sizes {np.sort(removed_sizes).tolist()} ({n_removed_verts} total vertices)"
    )

    keep_mask = ~remove_mask
    face_mask = np.all(keep_mask[faces], axis=1)
    new_faces = faces[face_mask]

    return remove_isolated_vertices(vertices, new_faces)


def validate_topology(
    vertices: np.ndarray, faces: np.ndarray, strict: bool = True
) -> int:
    """Validate that surface has disk topology suitable for flattening.

    A surface patch must have Euler characteristic χ = 1 to be homeomorphic
    to a disk and thus flattenable to a plane without cuts or self-intersections.

    χ = V - E + F where V=vertices, E=edges, F=faces

    Args:
        vertices: (V, 3) vertex coordinates
        faces: (F, 3) face indices
        strict: If True, raise TopologyError for χ ≠ 1. If False, just warn.

    Returns:
        Euler characteristic

    Raises:
        TopologyError: If strict=True and χ ≠ 1
    """
    n_vertices = len(vertices)
    n_edges = len(igl.edges(faces))
    n_faces = len(faces)
    euler = n_vertices - n_edges + n_faces

    if euler != 1:
        msg = (
            f"Surface has Euler characteristic χ = {euler} (expected 1 for disk topology).\n"
            f"  Vertices: {n_vertices:,}, Edges: {n_edges:,}, Faces: {n_faces:,}\n"
            f"  This indicates the surface has topological defects "
            f"(holes, handles, or disconnected components).\n"
            f"  A surface with χ ≠ 1 cannot be flattened to a plane without "
            f"self-intersections.\n"
            f"  Consider using mris_cut to create a disk-like patch, or check "
            f"the surface for defects."
        )
        if strict:
            raise TopologyError(msg)
        else:
            print(f"WARNING: {msg}")

    return euler


def count_boundary_loops(faces: np.ndarray) -> tuple[int, list[np.ndarray]]:
    """Count all boundary loops in a mesh.

    A mesh with disk topology should have exactly one boundary loop.
    Multiple loops indicate holes or disconnected boundaries.

    Uses edge-face counting to find boundary edges (edges appearing in
    exactly one face), then traces connected loops.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle face indices.

    Returns
    -------
    n_loops : int
        Number of boundary loops.
    loops : list of ndarray
        List of arrays, each containing vertex indices for one loop.
    """
    if len(faces) == 0:
        return 0, []

    f = np.asarray(faces, dtype=np.int64)
    e0 = f[:, [0, 1, 2]].ravel()
    e1 = f[:, [1, 2, 0]].ravel()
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
        return 0, []

    boundary_adj = defaultdict(set)
    for v1, v2 in zip(
        (boundary_keys >> 32).tolist(), (boundary_keys & 0xFFFFFFFF).tolist()
    ):
        boundary_adj[v1].add(v2)
        boundary_adj[v2].add(v1)

    for v, neighbors in boundary_adj.items():
        if len(neighbors) != 2:
            warnings.warn(
                f"Boundary vertex {v} has {len(neighbors)} neighbors (expected 2). "
                "This may indicate mesh topology issues."
            )

    loops = []
    visited = set()

    for start in boundary_adj:
        if start in visited:
            continue

        loop = [start]
        visited.add(start)
        current = start

        while True:
            neighbors = boundary_adj[current] - visited
            if not neighbors:
                break
            current = next(iter(neighbors))
            loop.append(current)
            visited.add(current)

        if len(loop) > 1 and start not in boundary_adj[loop[-1]]:
            warnings.warn(
                f"Loop starting at vertex {start} may not be properly closed. "
                f"Last vertex {loop[-1]} is not connected back to start."
            )

        loops.append(np.array(loop))

    return len(loops), loops


def freesurfer_projection(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Project onto plane perpendicular to average surface normal.

    This implements FreeSurfer's MRISflattenPatch initial projection strategy.
    The algorithm:
    1. Computes vertex normals (average of adjacent face normals per vertex)
    2. Sums vertex normals to get average normal direction
    3. Centers vertices at origin
    4. Rotates mesh so average normal aligns with +Z axis
    5. Takes XY coordinates as the 2D projection

    The rotation uses FreeSurfer's exact transform() function formulation.
    No hemisphere-specific logic is used - the geometry naturally determines
    the orientation.

    Args:
        vertices: (V, 3) vertex coordinates
        faces: (F, 3) face indices

    Returns:
        (V, 2) UV coordinates
    """
    vertex_normals = igl.per_vertex_normals(vertices, faces)
    avg_normal = vertex_normals.sum(axis=0)

    centroid = vertices.mean(axis=0)
    centered = vertices - centroid

    norm_len = float(np.linalg.norm(avg_normal))
    if not np.isfinite(norm_len) or norm_len <= 1e-15:
        return centered[:, :2]

    avg_normal = avg_normal / norm_len
    nx, ny, nz = avg_normal
    d = np.sqrt(nx * nx + ny * ny)

    if d > 1e-6:
        R = np.array(
            [
                [nx * nz / d, ny * nz / d, -d],
                [-ny / d, nx / d, 0.0],
                [nx, ny, nz],
            ]
        )
        rotated = centered @ R.T
    elif nz < 0.0:
        # Proper 180-degree rotation about Y maps (0, 0, -1) -> (0, 0, +1).
        R = np.diag([-1.0, 1.0, -1.0])
        rotated = centered @ R.T
    else:
        rotated = centered

    return rotated[:, :2]


def compute_3d_surface_area_np(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute total 3D surface area of a triangle mesh in pure NumPy."""
    if len(faces) == 0:
        return 0.0
    v = np.asarray(vertices, dtype=np.float64)
    v0 = v[faces[:, 0]]
    v1 = v[faces[:, 1]]
    v2 = v[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    return float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))


def _wrap_callback(cb, phase_name):
    """Wrap snapshot callback to inject phase name into metadata.

    The wrapped callback calls ``cb(uv, metadata=meta)`` where *meta*
    is a dict with at least a ``"phase"`` key.
    """
    if cb is None:
        return None

    def wrapper(uv, metadata=None):
        meta = metadata or {}
        meta.setdefault("phase", phase_name)
        cb(uv, metadata=meta)

    return wrapper


def _emit_snapshot(callback, uv, **metadata):
    """Invoke snapshot callback safely, disabling it on failure.

    Returns the callback (or None if it failed and was disabled).
    """
    if callback is None:
        return None
    try:
        callback(np.array(uv), metadata=metadata)
        return callback
    except Exception as e:
        print(
            f"Warning: Snapshot callback failed: {e}. "
            f"Disabling snapshot capture for this phase."
        )
        return None
