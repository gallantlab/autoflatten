"""JAX-free mesh topology, projection, orientation, and snapshot utilities.

Shared by ``autoflatten.project``, ``autoflatten.backend``, and downstream
reporting/visualization modules without introducing a JAX dependency.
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


def remove_isolated_vertices(
    vertices: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove vertices not referenced by any face, return reindexed mesh."""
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
    """Remove small disconnected components, keeping only the largest."""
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
    """Validate that surface has disk topology suitable for flattening (chi = 1)."""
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
    """Count all boundary loops in a mesh."""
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
    """Project onto plane perpendicular to average surface normal."""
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


def count_flipped_triangles_np(uv: np.ndarray, faces: np.ndarray) -> int:
    """Count triangles with non-positive signed area in pure NumPy."""
    if len(faces) == 0:
        return 0
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    return int(np.sum(areas <= 0.0))


def scale_to_area(uv: np.ndarray, faces: np.ndarray, target_area: float) -> np.ndarray:
    """Uniformly scale ``uv`` so its total (unsigned) 2D area matches ``target_area``."""
    v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    area2d = float(
        np.abs(
            0.5
            * (
                (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
                - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
            )
        ).sum()
    )
    if not (
        np.isfinite(area2d)
        and np.isfinite(target_area)
        and area2d > 0
        and target_area > 0
    ):
        return uv
    s = np.sqrt(target_area / area2d)
    centroid = uv.mean(axis=0)
    return (uv - centroid) * s + centroid


def align_to_freesurfer_orientation(
    uv: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Orthogonally align a flat map to FreeSurfer's average-normal projection."""
    ref = freesurfer_projection(np.asarray(vertices), np.asarray(faces))
    uv = np.asarray(uv, dtype=float)
    uc = uv - uv.mean(axis=0)
    rc = ref - ref.mean(axis=0)
    cross = uc.T @ rc
    u_mat, _, vt = np.linalg.svd(cross)
    rot = u_mat @ vt
    return uc @ rot


def align_to_freesurfer_orientation_ccw(
    uv: np.ndarray, vertices: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Proper-rotation align ``uv`` to FreeSurfer orientation, preserving CCW chirality."""
    uv = np.asarray(uv, dtype=np.float64)
    uc = uv - uv.mean(axis=0, keepdims=True)
    ref = freesurfer_projection(np.asarray(vertices), np.asarray(faces))
    if not np.all(np.isfinite(ref)) or not np.all(np.isfinite(uc)):
        return uc
    rc = ref - ref.mean(axis=0, keepdims=True)
    cross = uc.T @ rc
    if float(np.linalg.norm(cross)) <= 1e-30:
        return uc
    try:
        u_mat, _, vt = np.linalg.svd(cross)
    except np.linalg.LinAlgError:
        return uc
    if np.linalg.det(u_mat @ vt) < 0.0:
        vt = vt.copy()
        vt[-1, :] *= -1.0
    rot = u_mat @ vt
    return uc @ rot


def _invoke_snapshot_callback(cb, uv: np.ndarray, metadata: dict) -> None:
    """Invoke a snapshot callback expecting ``(uv, metadata)`` or ``(uv, metadata=...)``."""
    try:
        cb(uv, metadata)
    except TypeError as exc:
        msg = str(exc)
        if "keyword-only" in msg or "positional argument" in msg:
            cb(uv, metadata=metadata)
        else:
            raise


def _wrap_callback(cb, phase_name):
    """Wrap snapshot callback to inject phase name into metadata."""
    if cb is None:
        return None

    def wrapper(uv, metadata=None):
        meta = dict(metadata) if metadata is not None else {}
        meta.setdefault("phase", phase_name)
        _invoke_snapshot_callback(cb, uv, meta)

    return wrapper


def _emit_snapshot(callback, uv, **metadata):
    """Invoke snapshot callback safely, disabling it on failure."""
    if callback is None:
        return None
    try:
        _invoke_snapshot_callback(callback, np.array(uv), dict(metadata))
        return callback
    except Exception as e:
        print(
            f"Warning: Snapshot callback failed: {e}. "
            f"Disabling snapshot capture for this phase."
        )
        return None


__all__ = [
    "TopologyError",
    "_emit_snapshot",
    "_wrap_callback",
    "align_to_freesurfer_orientation",
    "align_to_freesurfer_orientation_ccw",
    "compute_3d_surface_area_np",
    "count_boundary_loops",
    "count_flipped_triangles_np",
    "freesurfer_projection",
    "remove_isolated_vertices",
    "remove_small_components",
    "scale_to_area",
    "validate_topology",
]
