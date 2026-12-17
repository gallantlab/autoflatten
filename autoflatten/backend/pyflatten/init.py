"""Flip-free (Tutte / LSCM) initial 2D projections for PyFlatten.

This module provides JAX-free 2D surface parameterization initializers for
disk-topology cortical patches:

- **Tutte harmonic mapping**: maps the patch boundary onto the unit circle by
  arc length and solves a discrete Dirichlet harmonic problem on interior
  vertices, falling back to strictly positive clamped cotangent weights or
  uniform graph weights when negative cotangents on obtuse triangles induce
  flipped faces.
- **Least Squares Conformal Maps (LSCM)**: minimizes conformal distortion
  energy with two opposite boundary vertices pinned to fix translation,
  rotation, and scale.
- **Orientation normalization**: mirrors the UV x-coordinate when the median
  signed triangle area is negative so patches adopt positive counter-clockwise
  winding.
"""

from __future__ import annotations

import numpy as np

from ...mesh import count_flipped_triangles_np

_DEFAULT_MIN_TUTTE_WEIGHT = 1e-6
_COTANGENT_CROSS_NORM_EPS = 1e-12

__all__ = ["_solve_positive_tutte", "ensure_positive_ccw", "flipfree_init"]


def _compute_positive_cotangent_weights(
    vertices: np.ndarray,
    faces: np.ndarray,
    min_weight: float = _DEFAULT_MIN_TUTTE_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly positive clamped cotangent weights per triangle edge.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        3D vertex coordinates.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices with shape ``(n_faces, 3)``.
    min_weight : float, default=1e-6
        Lower bound applied to each half-cotangent edge weight
        ``0.5 * cot(theta)`` to guarantee strictly positive off-diagonal
        weights on obtuse triangles.

    Returns
    -------
    w01 : ndarray of shape (n_faces,)
        Clamped half-cotangent weight for edge ``(i0, i1)``, opposite vertex
        ``i2``.
    w12 : ndarray of shape (n_faces,)
        Clamped half-cotangent weight for edge ``(i1, i2)``, opposite vertex
        ``i0``.
    w20 : ndarray of shape (n_faces,)
        Clamped half-cotangent weight for edge ``(i2, i0)``, opposite vertex
        ``i1``.

    Notes
    -----
    For triangle ``(i0, i1, i2)`` with cyclic edge vectors
    ``e0 = v[i2] - v[i1]``, ``e1 = v[i0] - v[i2]``, and
    ``e2 = v[i1] - v[i0]``, the cotangent of the angle at each opposite vertex
    is evaluated as ``dot(a, b) / max(||a x b||, _COTANGENT_CROSS_NORM_EPS)``
    where ``a`` and ``b`` are the two outgoing edge vectors from that vertex.
    Clamping ``0.5 * cot`` from below by ``min_weight > 0`` prevents negative
    weights on obtuse corners so the resulting graph Laplacian remains an
    M-matrix.

    References
    ----------
    .. [1] W. T. Tutte, "How to draw a graph," Proceedings of the London
       Mathematical Society, vol. s3-13, no. 1, pp. 743-767, 1963.
    """
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    e0 = vertices[i2] - vertices[i1]
    e1 = vertices[i0] - vertices[i2]
    e2 = vertices[i1] - vertices[i0]

    # Cotangent at the vertex opposite each edge:
    # corner i0 opposite e0 -> (-e1, e2);
    # corner i1 opposite e1 -> (-e2, e0);
    # corner i2 opposite e2 -> (-e0, e1).
    cotangents = []
    for vec_a, vec_b in ((-e1, e2), (-e2, e0), (-e0, e1)):
        cross_norm = np.maximum(
            np.linalg.norm(np.cross(vec_a, vec_b), axis=1),
            _COTANGENT_CROSS_NORM_EPS,
        )
        cotangents.append(np.sum(vec_a * vec_b, axis=1) / cross_norm)
    c0, c1, c2 = cotangents

    w01 = np.maximum(0.5 * c2, min_weight)
    w12 = np.maximum(0.5 * c0, min_weight)
    w20 = np.maximum(0.5 * c1, min_weight)
    return w01, w12, w20


def _solve_positive_tutte(
    v: np.ndarray,
    f: np.ndarray,
    bnd: np.ndarray,
    bc: np.ndarray,
    *,
    uniform: bool = False,
    min_weight: float = _DEFAULT_MIN_TUTTE_WEIGHT,
) -> np.ndarray:
    """Solve Dirichlet harmonic map on interior vertices with positive weights.

    Parameters
    ----------
    v : ndarray of shape (n_vertices, 3)
        3D vertex coordinates.
    f : ndarray of shape (n_faces, 3)
        Triangle vertex indices.
    bnd : ndarray of shape (n_boundary,)
        Boundary vertex indices forming the outer loop.
    bc : ndarray of shape (n_boundary, 2)
        Target 2D boundary coordinates corresponding to ``bnd``.
    uniform : bool, default=False
        If True, assign uniform unit weight (``1.0``) to every half-edge
        contribution (classical barycentric Tutte embedding). If False, use
        clamped positive cotangent weights computed by
        :func:`_compute_positive_cotangent_weights`.
    min_weight : float, default=1e-6
        Lower bound on positive cotangent edge weights when
        ``uniform=False``.

    Returns
    -------
    uv : ndarray of shape (n_vertices, 2)
        2D vertex coordinates oriented with positive counter-clockwise area via
        :func:`ensure_positive_ccw`.

    Notes
    -----
    Assembles the symmetric sparse edge-weight matrix :math:`W` and weighted
    graph Laplacian :math:`L = D - W`, fixes boundary coordinates
    ``uv[bnd] = bc``, and solves the interior Dirichlet linear system

    .. math::

        L_{II} u_I = -L_{IB} u_B

    with ``scipy.sparse.linalg.spsolve``. Because all edge weights are strictly
    positive, every interior vertex lies in the strict convex hull of its
    neighbors. By Tutte's spring-embedding theorem [1]_, when ``bc`` traces a
    convex polygon (such as the unit circle), the resulting planar straight-line
    embedding is guaranteed to be flip-free.

    References
    ----------
    .. [1] W. T. Tutte, "How to draw a graph," Proceedings of the London
       Mathematical Society, vol. s3-13, no. 1, pp. 743-767, 1963.
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    n_v = len(v)
    i0, i1, i2 = f[:, 0], f[:, 1], f[:, 2]
    if uniform:
        w01 = w12 = w20 = np.ones(len(f), dtype=np.float64)
    else:
        w01, w12, w20 = _compute_positive_cotangent_weights(v, f, min_weight)

    # Assemble symmetric edge-weight matrix W and graph Laplacian L = D - W.
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    vals = np.concatenate([w01, w01, w12, w12, w20, w20])
    w_mat = sp.csr_matrix((vals, (rows, cols)), shape=(n_v, n_v))
    deg = np.asarray(w_mat.sum(axis=1)).ravel()
    lap = (sp.diags(deg, format="csr") - w_mat).tocsc()

    # Partition vertices into Dirichlet boundary and free interior sets.
    bnd_i = np.asarray(bnd, dtype=np.int64)
    is_bnd = np.zeros(n_v, dtype=bool)
    is_bnd[bnd_i] = True
    int_idx = np.flatnonzero(~is_bnd)

    # Solve L_II u_I = -L_IB u_B for interior coordinates.
    uv = np.zeros((n_v, 2), dtype=np.float64)
    uv[bnd_i] = bc
    if len(int_idx) > 0:
        rhs = -lap[int_idx][:, bnd_i].dot(bc)
        uv[int_idx] = spla.spsolve(lap[int_idx][:, int_idx], rhs)
    return ensure_positive_ccw(uv, f)


def flipfree_init(
    vertices: np.ndarray,
    faces: np.ndarray,
    method: str = "tutte",
    boundary: np.ndarray | None = None,
) -> np.ndarray:
    """Compute a flip-free 2D embedding of a disk-topology patch.

    Parameters
    ----------
    vertices : ndarray of shape (n_vertices, 3)
        3D vertex coordinates of the surface patch.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices defining a single disk-topology surface
        (Euler characteristic 1).
    method : {"tutte", "lscm"}, default="tutte"
        Initialization algorithm to run:

        - ``"tutte"``: maps ``boundary`` onto the unit circle by arc length
          and solves a discrete harmonic map, automatically falling back to
          strictly positive cotangent weights and then uniform weights if any
          triangles invert [1]_.
        - ``"lscm"``: solves Least Squares Conformal Maps [2]_ with two
          diametrically indexed boundary vertices pinned at ``(0, 0)`` and
          ``(1, 0)``.
    boundary : ndarray of shape (n_boundary,) or None, default=None
        Ordered boundary loop vertex indices. If ``None``, the boundary loop
        is extracted automatically with ``igl.boundary_loop``.

    Returns
    -------
    uv : ndarray of shape (n_vertices, 2)
        Initial 2D vertex coordinates as a ``float64`` array.

    Raises
    ------
    ValueError
        If no boundary loop is found (for example, on a closed or empty mesh),
        or if ``method`` is not ``"tutte"`` or ``"lscm"``.

    Notes
    -----
    For ``method="tutte"``, three harmonic solves are attempted in cascade:

    1. Standard libigl cotangent harmonic mapping (``igl.harmonic`` of order 1)
       followed by :func:`ensure_positive_ccw`.
    2. If any triangle has non-positive signed area, clamped positive
       cotangent Tutte (:func:`_solve_positive_tutte` with ``uniform=False``).
    3. If any flip still remains, uniform-weight barycentric Tutte
       (:func:`_solve_positive_tutte` with ``uniform=True``), which satisfies
       Tutte's theorem [1]_ unconditionally on 3-connected planar graphs with a
       convex boundary.

    For ``method="lscm"``, two boundary vertices (``bnd[0]`` and
    ``bnd[len(bnd) // 2]``) are pinned to remove global similarity ambiguity
    before calling ``igl.lscm`` [2]_. LSCM yields low angular distortion on
    near-developable patches without constraining the boundary to a circle,
    though it does not carry Tutte's strict zero-flip guarantee.

    References
    ----------
    .. [1] W. T. Tutte, "How to draw a graph," Proceedings of the London
       Mathematical Society, vol. s3-13, no. 1, pp. 743-767, 1963.
    .. [2] B. Levy, S. Petitjean, N. Ray, and J. Maillot, "Least squares
       conformal maps for automatic texture atlas generation," ACM
       Transactions on Graphics (SIGGRAPH), vol. 21, no. 3, pp. 362-371, 2002.
    """
    import igl

    v = np.ascontiguousarray(vertices, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    bnd = igl.boundary_loop(f) if boundary is None else np.asarray(boundary)
    if bnd is None or len(bnd) == 0:
        raise ValueError("No boundary loop found; patch is not a disk.")

    if method == "tutte":
        bc = np.ascontiguousarray(
            igl.map_vertices_to_circle(v, bnd.astype(np.int32)), dtype=np.float64
        )
        uv = ensure_positive_ccw(
            np.asarray(
                igl.harmonic(v, f, bnd.astype(np.int64), bc, 1), dtype=np.float64
            ),
            f,
        )
        # Cotangent harmonic weights can become negative on obtuse triangles,
        # breaking Tutte's flip-free guarantee; fall back to strictly positive
        # weights.
        if count_flipped_triangles_np(uv, f) > 0:
            uv_pos = _solve_positive_tutte(v, f, bnd, bc, uniform=False)
            if count_flipped_triangles_np(uv_pos, f) == 0:
                return uv_pos
            return _solve_positive_tutte(v, f, bnd, bc, uniform=True)
    elif method == "lscm":
        b = np.array([bnd[0], bnd[len(bnd) // 2]], dtype=np.int64)
        bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        uv, _ = igl.lscm(v, f, b, bc)
    else:
        raise ValueError(f"Unknown init method: {method!r}")
    return np.asarray(uv, dtype=np.float64)


def ensure_positive_ccw(uv: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip the UV x-coordinate if the median signed triangle area is negative.

    Parameters
    ----------
    uv : ndarray of shape (n_vertices, 2)
        2D vertex coordinates.
    faces : ndarray of shape (n_faces, 3)
        Triangle vertex indices.

    Returns
    -------
    uv_oriented : ndarray of shape (n_vertices, 2)
        Coordinates with positive counter-clockwise orientation. Returned as a
        copy with negated x-coordinates if reflection was needed, or the input
        array unchanged otherwise.

    Notes
    -----
    Signed area per triangle is computed as
    ``0.5 * ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0))``. Using the
    median area (falling back to the total signed area when the median is
    exactly ``0.0``) avoids flipping the whole patch because of a few
    degenerate or inverted triangles. Reflecting ``x -> -x`` reverses triangle
    winding while preserving unsigned areas and angles.
    """
    if len(faces) == 0:
        return uv
    v0 = uv[faces[:, 0]]
    v1 = uv[faces[:, 1]]
    v2 = uv[faces[:, 2]]
    signed = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    med = float(np.median(signed))
    if med < 0.0 or (med == 0.0 and float(np.sum(signed)) < 0.0):
        uv = uv.copy()
        uv[:, 0] = -uv[:, 0]
    return uv
