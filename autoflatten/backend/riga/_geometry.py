"""Differential geometry, P1 FEM operators, and Tutte initialization for RIGA.

Provides Numba-accelerated local rest-frame extraction, exact piecewise-linear
(P1) FEM stiffness assembly, SPD-clamped positive cotangent Laplacians,
2D Jacobian determinant diagnostics, and flip-free Tutte harmonic embeddings
for disk-topology cortical surface patches.

Mathematical Formulation
------------------------
1. **Local 2D Orthonormal Rest Frames and Inverse Edge Matrices ``M_t``**:
   For each 3D rest triangle ``t = (i_0, i_1, i_2)`` with edge vectors
   ``e_1 = v_{i_1} - v_{i_0}`` and ``e_2 = v_{i_2} - v_{i_0}``, we construct an
   isometric local 2D orthonormal frame ``(e_x, e_y)`` aligned with ``e_1``:

   .. code-block:: text

       x_{10} = ||e_1||,   x_{20} = (e_1 . e_2) / x_{10},   y_{20} = 2 A_t / x_{10}

   where ``A_t = 0.5 ||e_1 x e_2||`` is the 3D triangle area. Stacking the
   local 2D rest edge vectors as columns of ``X_t = [[x_{10}, x_{20}], [0, y_{20}]]``
   yields the upper-triangular inverse rest-edge matrix:

   .. code-block:: text

       M_t = X_t^{-1} = [[m_{00}, m_{01}], [0, m_{11}]]
           = [[1 / x_{10}, -x_{20} / (x_{10} y_{20})], [0, 1 / y_{20}]]

   Given a planar map ``u : V -> R^2`` with deformed edges
   ``U_t = [u_{i_1} - u_{i_0}, u_{i_2} - u_{i_0}]``, the constant P1 deformation
   gradient on triangle ``t`` is ``J_t = U_t M_t``. Scale-invariant clamping
   relative to the mean edge length ``l_ref`` prevents NaN/Inf blowup on
   collapsed or sliver triangles.

2. **Exact P1 Piecewise-Linear Stiffness Assembly**:
   In the local frame of triangle ``t``, the P1 hat-function gradients are
   ``grad phi_1 = (m_{00}, m_{01})``, ``grad phi_2 = (0, m_{11})``, and
   ``grad phi_0 = -(grad phi_1 + grad phi_2)``. The weighted element stiffness
   matrix is ``K_t = w_t G_t^T G_t`` with entries
   ``(K_t)_{pq} = w_t (grad phi_p . grad phi_q)``. When ``w_t = A_t``, this
   assembles the exact cotangent / ARAP Dirichlet Laplacian ``L_arap``.

3. **SPD-Clamped Positive Cotangent Laplacian**:
   On obtuse triangles, classical cotangent weights ``-L_{ij} = 0.5 cot(theta)``
   can become negative, violating the discrete maximum principle and breaking
   Tutte's injectivity guarantee. Clamping off-diagonal edge conductances to
   ``w_{ij} = max(-L_{ij}, min_weight) > 0`` and recomputing the diagonal
   ``L^+_{ii} = sum_{j != i} w_{ij}`` yields a symmetric M-matrix (SPD under
   Dirichlet boundary pinning) whose harmonic map onto a strictly convex loop
   is guaranteed flip-free.

4. **Normalized Jacobian Determinants ``det J_t = A_2D / A_3D``**:
   Since ``det(X_t) = x_{10} y_{20} = 2 A_{3D, t}`` and
   ``det(U_t) = 2 A_{2D, t}``, the deformation-gradient determinant satisfies
   ``det J_t = det(U_t M_t) = A_{2D, t} / A_{3D, t}``. Positive values across
   all triangles indicate a locally orientation-preserving (flip-free) map.
"""

from __future__ import annotations

from dataclasses import dataclass

import igl
import numpy as np
import scipy.sparse as sp
from numba import njit, prange

from ...mesh import align_to_freesurfer_orientation_ccw, scale_to_area

# Regularization and numerical stability floors
_MIN_REF_LENGTH = 1e-300
_REL_EDGE_FLOOR = 1e-12
_REL_AREA_FLOOR = 1e-12
_MIN_HEIGHT_RATIO = 1e-5
_MIN_AREA_DENOM = 1e-300
_BOUNDARY_EDGE_FLOOR_FRAC = 1e-7
_MIN_SINGLE_TRI_LEN = 1e-12


@dataclass(frozen=True)
class TriangleRestFrames:
    """Per-triangle local 2D orthonormal inverse rest frames and areas.

    Stores the upper-triangular inverse rest-edge matrix entries
    ``M_t = [[m00, m01], [0, m11]]`` and regularized 3D rest areas ``areas``
    for all triangles in a surface mesh.

    Attributes
    ----------
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entry ``1 / x_{10}`` of ``M_t``.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entry ``-x_{20} / (x_{10} y_{20})`` of ``M_t``.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entry ``1 / y_{20}`` of ``M_t``.
    areas : ndarray of shape (F,), dtype float64
        Scale-invariant clamped 3D triangle areas ``A_t``.
    """

    m00: np.ndarray
    m01: np.ndarray
    m11: np.ndarray
    areas: np.ndarray


@njit(parallel=True, cache=True)
def precompute_arap_frames(
    vertices_3d: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle local 2D orthonormal inverse frames and areas.

    Builds the upper-triangular inverse rest-edge matrix ``M_t`` and clamped
    3D area for every triangle using scale-invariant floors derived from the
    mesh mean primary edge length.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3), dtype float64
        3D vertex coordinates of the reference surface.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.

    Returns
    -------
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entry of the inverse rest-edge matrix ``M_t``.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entry of the inverse rest-edge matrix ``M_t``.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entry of the inverse rest-edge matrix ``M_t``.
    areas : ndarray of shape (F,), dtype float64
        Clamped 3D triangle areas.

    Notes
    -----
    All clamping thresholds (``eps_edge``, ``eps_area``, and minimum triangle
    height ``y20 >= 1e-5 * x10``) scale proportionally with the mesh geometry
    so outputs remain covariant under uniform rescaling of ``vertices_3d``.
    """
    n_faces = len(faces)
    m00 = np.empty(n_faces, dtype=np.float64)
    m01 = np.empty(n_faces, dtype=np.float64)
    m11 = np.empty(n_faces, dtype=np.float64)
    areas = np.empty(n_faces, dtype=np.float64)

    sum_edge_lengths = 0.0
    for t in prange(n_faces):
        i0, i1 = faces[t, 0], faces[t, 1]
        ex = vertices_3d[i1, 0] - vertices_3d[i0, 0]
        ey = vertices_3d[i1, 1] - vertices_3d[i0, 1]
        ez = vertices_3d[i1, 2] - vertices_3d[i0, 2]
        sum_edge_lengths += np.sqrt(ex * ex + ey * ey + ez * ez)
    ref_length = max(sum_edge_lengths / max(n_faces, 1), _MIN_REF_LENGTH)
    eps_edge = _REL_EDGE_FLOOR * ref_length
    eps_area = _REL_AREA_FLOOR * ref_length * ref_length

    for t in prange(n_faces):
        i0, i1, i2 = faces[t, 0], faces[t, 1], faces[t, 2]
        e1x = vertices_3d[i1, 0] - vertices_3d[i0, 0]
        e1y = vertices_3d[i1, 1] - vertices_3d[i0, 1]
        e1z = vertices_3d[i1, 2] - vertices_3d[i0, 2]
        e2x = vertices_3d[i2, 0] - vertices_3d[i0, 0]
        e2y = vertices_3d[i2, 1] - vertices_3d[i0, 1]
        e2z = vertices_3d[i2, 2] - vertices_3d[i0, 2]

        x10 = max(np.sqrt(e1x * e1x + e1y * e1y + e1z * e1z), eps_edge)
        cx = e1y * e2z - e1z * e2y
        cy = e1z * e2x - e1x * e2z
        cz = e1x * e2y - e1y * e2x
        area = max(0.5 * np.sqrt(cx * cx + cy * cy + cz * cz), eps_area)

        x20 = (e1x * e2x + e1y * e2y + e1z * e2z) / x10
        y20 = max(2.0 * area / x10, _MIN_HEIGHT_RATIO * x10)

        m00[t] = 1.0 / x10
        m01[t] = -x20 / (x10 * y20)
        m11[t] = 1.0 / y20
        areas[t] = area

    return m00, m01, m11, areas


def compute_rest_frames(
    vertices_3d: np.ndarray, faces: np.ndarray
) -> TriangleRestFrames:
    """Compute local 2D orthonormal rest frames packaged as ``TriangleRestFrames``.

    Normalizes input array dtypes and contiguity before invoking
    :func:`precompute_arap_frames`.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3)
        3D vertex coordinates of the reference surface.
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.

    Returns
    -------
    TriangleRestFrames
        Frozen dataclass containing ``m00``, ``m01``, ``m11``, and ``areas``.
    """
    v3d = np.ascontiguousarray(vertices_3d, dtype=np.float64)
    faces_arr = np.ascontiguousarray(faces, dtype=np.int64)
    m00, m01, m11, areas = precompute_arap_frames(v3d, faces_arr)
    return TriangleRestFrames(m00=m00, m01=m01, m11=m11, areas=areas)


@njit(parallel=True, cache=True)
def build_exact_jacobian_laplacian_coo(
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    weighted_areas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble exact P1 cotangent/Jacobian stiffness matrix triplets.

    Computes the 9 coordinate-format entries ``w_t (grad phi_p . grad phi_q)``
    per triangle from the P1 basis gradients encoded in ``M_t``.

    Parameters
    ----------
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entries of the inverse rest-edge matrices ``M_t``.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entries of the inverse rest-edge matrices ``M_t``.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entries of the inverse rest-edge matrices ``M_t``.
    weighted_areas : ndarray of shape (F,), dtype float64
        Per-triangle quadrature weights (typically the 3D rest areas ``A_t``).

    Returns
    -------
    rows : ndarray of shape (9 * F,), dtype int32
        Triplet row indices.
    cols : ndarray of shape (9 * F,), dtype int32
        Triplet column indices.
    vals : ndarray of shape (9 * F,), dtype float64
        Triplet stiffness matrix values.

    Notes
    -----
    Duplicate ``(row, col)`` triplets across shared vertices and edges are
    summed automatically when passed to ``scipy.sparse.csc_matrix``.
    """
    n_faces = len(faces)
    rows = np.empty(n_faces * 9, dtype=np.int32)
    cols = np.empty(n_faces * 9, dtype=np.int32)
    vals = np.empty(n_faces * 9, dtype=np.float64)

    for t in prange(n_faces):
        area_weight = weighted_areas[t]
        grad1_x = m00[t]
        grad1_y = m01[t]
        grad2_x = 0.0
        grad2_y = m11[t]
        grad0_x = -grad1_x
        grad0_y = -(grad1_y + grad2_y)
        grad_x = (grad0_x, grad1_x, grad2_x)
        grad_y = (grad0_y, grad1_y, grad2_y)
        vert_idx = (faces[t, 0], faces[t, 1], faces[t, 2])
        base = t * 9
        k = 0
        for p in range(3):
            for q in range(3):
                rows[base + k] = vert_idx[p]
                cols[base + k] = vert_idx[q]
                vals[base + k] = area_weight * (
                    grad_x[p] * grad_x[q] + grad_y[p] * grad_y[q]
                )
                k += 1

    return rows, cols, vals


def assemble_arap_laplacian(
    faces: np.ndarray,
    frames: TriangleRestFrames,
    n_vertices: int,
) -> sp.csc_matrix:
    """Assemble the global sparse P1 ARAP / cotangent Laplacian matrix.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.
    frames : TriangleRestFrames
        Precomputed per-triangle rest frames and areas.
    n_vertices : int
        Total number of mesh vertices ``V``.

    Returns
    -------
    scipy.sparse.csc_matrix
        Symmetric positive semidefinite ``(V, V)`` stiffness matrix.
    """
    faces_arr = np.ascontiguousarray(faces, dtype=np.int64)
    rows, cols, vals = build_exact_jacobian_laplacian_coo(
        faces_arr, frames.m00, frames.m01, frames.m11, frames.areas
    )
    return sp.csc_matrix((vals, (rows, cols)), shape=(n_vertices, n_vertices))


def build_positive_cot_laplacian(
    arap_laplacian: sp.csc_matrix,
    n_vertices: int,
    min_weight: float,
) -> sp.csc_matrix:
    """Build an SPD-clamped positive cotangent Laplacian from an ARAP stiffness matrix.

    Clamps all off-diagonal edge conductances ``w_{ij} = -L_{ij}`` below at
    ``min_weight > 0`` and restores zero row sums via the diagonal, producing
    a symmetric M-matrix that satisfies the discrete maximum principle even on
    meshes containing obtuse triangles.

    Parameters
    ----------
    arap_laplacian : scipy.sparse.csc_matrix
        Assembled P1 cotangent/ARAP stiffness matrix of shape ``(V, V)``.
    n_vertices : int
        Number of vertices ``V``.
    min_weight : float
        Minimum positive edge conductance floor for off-diagonal entries.

    Returns
    -------
    scipy.sparse.csc_matrix
        Positive-weight ``(V, V)`` graph Laplacian in CSC format.

    References
    ----------
    .. [1] W. T. Tutte, "How to draw a graph," Proc. London Math. Soc.,
       vol. 13, no. 1, pp. 743-767, 1963.
    """
    lap_coo = arap_laplacian.tocoo()
    off_diag = lap_coo.row != lap_coo.col
    rows_off = lap_coo.row[off_diag]
    cols_off = lap_coo.col[off_diag]
    weights_off = np.maximum(-lap_coo.data[off_diag], float(min_weight))
    diag_weights = np.bincount(rows_off, weights=weights_off, minlength=n_vertices)
    vert_diag = np.arange(n_vertices)
    return sp.csc_matrix(
        (
            np.concatenate([-weights_off, diag_weights]),
            (
                np.concatenate([rows_off, vert_diag]),
                np.concatenate([cols_off, vert_diag]),
            ),
        ),
        shape=(n_vertices, n_vertices),
    )


def signed_triangle_areas_2d(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute signed 2D areas ``A_2D`` for all triangles in ``faces``.

    Uses the standard 2D cross-product formula
    ``0.5 * ((v1_x - v0_x)*(v2_y - v0_y) - (v2_x - v0_x)*(v1_y - v0_y))``.
    Positive values correspond to counter-clockwise (CCW) orientation and
    non-positive values indicate flipped or degenerate triangles.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D planar vertex coordinates.
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.

    Returns
    -------
    ndarray of shape (F,), dtype float64
        Signed triangle areas in 2D.
    """
    if len(faces) == 0:
        return np.empty(0, dtype=np.float64)
    uv_arr = np.asarray(uv, dtype=np.float64)
    v0 = uv_arr[faces[:, 0]]
    v1 = uv_arr[faces[:, 1]]
    v2 = uv_arr[faces[:, 2]]
    return 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )


def min_normalized_jacobian_det(
    uv: np.ndarray, faces: np.ndarray, tri_areas: np.ndarray
) -> float:
    """Return minimum normalized Jacobian determinant ``A_2D / A_3D`` over faces.

    Parameters
    ----------
    uv : ndarray of shape (V, 2)
        2D planar vertex coordinates.
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.
    tri_areas : ndarray of shape (F,)
        Reference 3D triangle areas ``A_3D``.

    Returns
    -------
    float
        Minimum ``A_{2D, t} / max(A_{3D, t}, 1e-300)`` across faces, or
        ``1.0`` when ``faces`` is empty.

    Notes
    -----
    Because ``det J_t = A_{2D, t} / A_{3D, t}``, a strictly positive return
    value certifies that every triangle is orientation-preserving and non-degenerate.
    """
    if len(faces) == 0:
        return 1.0
    areas_2d = signed_triangle_areas_2d(uv, faces)
    return float(np.min(areas_2d / np.maximum(tri_areas, _MIN_AREA_DENOM)))


def map_boundary_to_unit_circle(
    vertices_3d: np.ndarray, boundary: np.ndarray
) -> np.ndarray:
    """Map an ordered boundary loop onto the unit circle with positive spacing.

    Distributes boundary vertices around ``S^1`` proportionally to their 3D
    boundary arc lengths, while enforcing a small uniform edge-length floor so
    coincident boundary vertices still receive strictly distinct angles.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3)
        3D vertex coordinates.
    boundary : ndarray of shape (B,)
        Ordered vertex indices along the single disk boundary loop.

    Returns
    -------
    ndarray of shape (B, 2), dtype float64
        2D coordinates on the unit circle ``(cos theta, sin theta)``.

    Notes
    -----
    If the total boundary perimeter is non-finite or negligible, vertices are
    spaced uniformly around ``[0, 2 * pi)``.
    """
    v3d = np.asarray(vertices_3d, dtype=np.float64)
    bnd = np.asarray(boundary, dtype=np.int64)
    n_boundary = len(bnd)
    if n_boundary == 0:
        return np.empty((0, 2), dtype=np.float64)
    next_bnd = np.roll(bnd, -1)
    edge_lengths = np.linalg.norm(v3d[next_bnd] - v3d[bnd], axis=1)
    total_length = float(np.sum(edge_lengths))
    if not np.isfinite(total_length) or total_length <= _MIN_REF_LENGTH:
        angles = np.linspace(0.0, 2.0 * np.pi, n_boundary, endpoint=False)
    else:
        edge_floor = _BOUNDARY_EDGE_FLOOR_FRAC * (total_length / n_boundary)
        edge_lengths = np.maximum(edge_lengths, edge_floor)
        cum_lengths = np.concatenate([[0.0], np.cumsum(edge_lengths[:-1])])
        angles = 2.0 * np.pi * (cum_lengths / float(np.sum(edge_lengths)))
    return np.column_stack([np.cos(angles), np.sin(angles)])


def compute_tutte_embedding(
    vertices_3d: np.ndarray,
    faces: np.ndarray,
    boundary: np.ndarray,
    positive_laplacian: sp.csc_matrix,
    orig_area: float,
    ref_vertices: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a strictly flip-free Tutte initialization from a positive Laplacian.

    Pins the ordered boundary loop onto the unit circle via
    :func:`map_boundary_to_unit_circle`, solves the harmonic Dirichlet problem
    with ``positive_laplacian``, ensures positive CCW orientation, rescales to
    ``orig_area``, and optionally aligns to FreeSurfer projection orientation.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3)
        3D vertex coordinates of the surface patch.
    faces : ndarray of shape (F, 3)
        Triangle vertex indices.
    boundary : ndarray of shape (B,)
        Ordered vertex indices of the boundary loop.
    positive_laplacian : scipy.sparse.csc_matrix
        SPD-clamped positive-weight Laplacian of shape ``(V, V)``.
    orig_area : float
        Target 3D surface area for uniform rescaling.
    ref_vertices : ndarray of shape (V, 3) or None, optional
        Reference 3D coordinates used for proper ``SO(2)`` FreeSurfer
        orientation alignment when provided.

    Returns
    -------
    ndarray of shape (V, 2), dtype float64
        Flip-free 2D Tutte embedding scaled to ``orig_area``.

    Raises
    ------
    RuntimeError
        If the Cholesky factorization for the constrained Dirichlet solve fails.

    References
    ----------
    .. [1] W. T. Tutte, "How to draw a graph," Proc. London Math. Soc.,
       vol. 13, no. 1, pp. 743-767, 1963.
    """
    n_vertices = len(vertices_3d)
    bnd_idx = np.asarray(boundary, dtype=np.int64)
    boundary_coords = map_boundary_to_unit_circle(vertices_3d, bnd_idx)
    if len(bnd_idx) >= n_vertices:
        uv = np.zeros((n_vertices, 2), dtype=np.float64)
        uv[bnd_idx] = boundary_coords
    else:
        mq_data = igl.min_quad_with_fixed_data()
        ok = igl.min_quad_with_fixed_precompute(
            positive_laplacian,
            bnd_idx,
            sp.csc_matrix((0, n_vertices)),
            True,
            mq_data,
        )
        if ok is False:
            raise RuntimeError(
                "Tutte positive-cotangent Cholesky factorization failed."
            )
        uv = igl.min_quad_with_fixed_solve(
            mq_data,
            np.zeros((n_vertices, 2), dtype=np.float64),
            np.ascontiguousarray(boundary_coords, dtype=np.float64),
            np.zeros((0, 2), dtype=np.float64),
        )
    signed_areas = signed_triangle_areas_2d(uv, faces)
    if float(np.sum(signed_areas)) < 0.0:
        uv[:, 0] = -uv[:, 0]
    uv = scale_to_area(uv, faces, orig_area)
    if ref_vertices is not None:
        uv = align_to_freesurfer_orientation_ccw(uv, ref_vertices, faces)
    return uv


def trivial_single_triangle_uv(
    vertices_3d: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Return exact isometric 2D coordinates for a single-triangle mesh.

    Embeds the single triangle ``(i_0, i_1, i_2)`` in its own local orthonormal
    plane with positive CCW orientation and zero-centered coordinates.

    Parameters
    ----------
    vertices_3d : ndarray of shape (V, 3)
        3D vertex coordinates (with ``V >= 3``; typically ``V == 3``).
    faces : ndarray of shape (1, 3)
        Single-triangle vertex indices.

    Returns
    -------
    ndarray of shape (V, 2), dtype float64
        Mean-centered 2D isometric coordinates.
    """
    v3d = np.asarray(vertices_3d, dtype=np.float64)
    i0, i1, i2 = int(faces[0, 0]), int(faces[0, 1]), int(faces[0, 2])
    e1 = v3d[i1] - v3d[i0]
    e2 = v3d[i2] - v3d[i0]
    x10 = max(float(np.linalg.norm(e1)), _MIN_SINGLE_TRI_LEN)
    x20 = float(np.dot(e1, e2)) / x10
    y20 = max(float(np.linalg.norm(np.cross(e1, e2))) / x10, _MIN_SINGLE_TRI_LEN)
    uv = np.zeros((len(v3d), 2), dtype=np.float64)
    uv[i1] = [x10, 0.0]
    uv[i2] = [x20, y20]
    uv -= uv.mean(axis=0, keepdims=True)
    return uv


# Backward-compatible private aliases used during incremental refactoring
_build_positive_cot_laplacian = build_positive_cot_laplacian
_min_normalized_det = min_normalized_jacobian_det
_map_boundary_to_circle = map_boundary_to_unit_circle
_tutte_init_positive_cot = compute_tutte_embedding
_trivial_single_triangle_uv = trivial_single_triangle_uv


__all__ = [
    "TriangleRestFrames",
    "assemble_arap_laplacian",
    "build_exact_jacobian_laplacian_coo",
    "build_positive_cot_laplacian",
    "compute_rest_frames",
    "compute_tutte_embedding",
    "map_boundary_to_unit_circle",
    "min_normalized_jacobian_det",
    "precompute_arap_frames",
    "signed_triangle_areas_2d",
    "trivial_single_triangle_uv",
]
