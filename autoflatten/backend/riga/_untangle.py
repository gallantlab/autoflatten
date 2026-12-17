r"""Localized subpatch mesh untangling via Garanzha barrier continuation.

Implements the foldover-free untangling pipeline of Garanzha et al. (2021)
for planar cortical surface maps, decomposing global inversion repair into
independent local subpatch optimizations:

1. **Defect Detection**: Scans all triangles for inverted or near-collapsed
   normalized Jacobian determinants :math:`\det J_t = A_{2\mathrm{D}, t} /
   A_{3\mathrm{D}, t} \le 10^{-4}`.
2. **r-Ring Neighborhood Expansion**: Grows each set of defective seed faces
   by :math:`r = 5 + 5 p` topological edge hops across passes so surrounding
   healthy triangles provide geometric slack while exterior vertices remain
   pinned as Dirichlet boundary conditions.
3. **Connected-Component Pocket Splitting**: Partitions the expanded vertex
   neighborhood into connected components via
   ``scipy.sparse.csgraph.connected_components`` so disjoint foldover pockets
   are untangled independently without global interference.
4. **Micro-Triangle Equilateral Regularization**: Temporarily assigns clamped
   isotropic equilateral rest frames to ultra-tiny 3D defect triangles
   (:math:`A_{3\mathrm{D}, t} < 10^{-3} \overline{A}_{3\mathrm{D}}`) so large
   neighbors cannot crush them during barrier minimization, while convergence
   checks continue to monitor true unregularized Jacobian determinants.
5. **Scale-Invariant L-BFGS-B Continuation (:math:`\varepsilon \to 0`)**:
   Rescales each subpatch by its characteristic length
   :math:`\ell_{\mathrm{sub}} = \sqrt{\overline{A}_{\mathrm{sub}}}` and runs
   up to 10 rounds of ``L-BFGS-B`` on :func:`garanzha_subpatch_fg` with
   continuation parameter :math:`\varepsilon` decaying into the Theorem 3
   regime :math:`\varepsilon \in (0, 1)` from round 3 onward and best-iterate
   restoration.
6. **Post-Untangle Sliver Margin Lifting**: When ``local_only=False`` and
   ``min_det_margin > 0``, runs up to two localized follow-up passes around
   barely-positive sliver triangles (:math:`0 < \det J_t < \text{margin}`)
   with :math:`r = 5 + 4 m` to lift determinants away from the Symmetric
   Dirichlet barrier wall.
7. **Full-Mesh / Tutte Fallback**: When ``local_only=False`` and localized
   passes leave ``min(det J) <= min_det_tol``, attempts a full-mesh Garanzha
   pass (pinning one vertex to remove translation nullspace), returning
   ``uv_fallback`` (e.g., a flip-free positive-cotangent Tutte map) if valid,
   or the full-mesh iterate if it strictly reduces the flipped triangle count.

References
----------
- Garanzha, V., Kaporin, I., Kudryavtseva, L., Protais, F., Ray, N., &
  Sokolov, D. (2021). Foldover-Free Maps in 50 Lines of Code.
  *ACM Transactions on Graphics (TOG)*, 40(4), 102:1-102:16.
"""

from __future__ import annotations

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
from scipy.sparse import csgraph

from ...mesh import count_flipped_triangles_np
from ._energies import garanzha_subpatch_fg
from ._geometry import (
    TriangleRestFrames,
    min_normalized_jacobian_det,
    signed_triangle_areas_2d,
)

__all__ = ["untangle_garanzha_all"]

# Relative 3D area threshold below which triangles receive equilateral rest frames.
_MICRO_TRIANGLE_REL_AREA = 1e-3
# Minimal normalized Jacobian determinant threshold for local defect detection.
_LOCAL_STOP_DET = 1e-4
# Minimum normalized determinant target for non-local main untangling passes.
_MIN_GLOBAL_STOP_DET = 0.02
# Multiplier applied to effective_margin for post-untangle sliver lifting passes.
_MARGIN_PASS_SCALE = 1.8
# Minimum determinant target for post-untangle sliver lifting passes.
_MARGIN_PASS_MIN_STOP_DET = 0.06
# Maximum number of Garanzha continuation rounds per subpatch solve.
_MAX_CONTINUATION_ROUNDS = 10
# Continuation round index at which exponential epsilon decay begins.
_CONTINUATION_DECAY_START_ROUND = 3
# Base epsilon value at _CONTINUATION_DECAY_START_ROUND (Theorem 3 regime).
_CONTINUATION_DECAY_BASE = 0.45
# Multiplicative decay factor per round from _CONTINUATION_DECAY_START_ROUND.
_CONTINUATION_DECAY_RATE = 0.20
# Minimum epsilon floor when subpatch minimum determinant is non-positive.
_EPS_MIN_NONPOS_DET = 1e-11
# Squared regularization floor inside sqrt(floor + 0.04 * d^2) for non-positive det.
_EPS_REG_FLOOR_SQ = 1e-16
# Quadratic determinant scaling factor (0.2^2) for non-positive det epsilon.
_EPS_NEG_DET_SCALE_SQ = 0.04
# Minimum epsilon floor when subpatch minimum determinant is strictly positive.
_EPS_MIN_POS_DET = 1e-8
# Linear determinant scaling factor for strictly positive det epsilon.
_EPS_POS_DET_SCALE = 0.2
# Initial topological r-ring expansion radius for pocket extraction.
_BASE_RING_RADIUS = 5
# Per-pass r-ring radius increment during main untangling passes.
_MAIN_PASS_RING_STEP = 5
# Maximum L-BFGS-B iterations per continuation round in main passes.
_MAIN_PASS_MAXITER = 90
# Per-pass r-ring radius increment during sliver margin lifting passes.
_MARGIN_PASS_RING_STEP = 4
# Maximum number of post-untangle sliver margin lifting passes.
_MAX_MARGIN_PASSES = 2
# Maximum L-BFGS-B iterations per continuation round in margin passes.
_MARGIN_PASS_MAXITER = 60
# Dimensionless subpatch area floor after length-scale normalization.
_MIN_SUBPATCH_AREA_ND = 0.1
# Numerical floor preventing division by zero on degenerate 3D triangle areas.
_MIN_AREA_DENOM = 1e-300
# L-BFGS-B function and gradient convergence tolerances for subpatch solves.
_LBFGSB_FTOL = 1e-12
_LBFGSB_GTOL = 1e-8
# Determinant target and iteration budget for full-mesh fallback untangling.
_FULL_MESH_FALLBACK_STOP_DET = 0.01
_FULL_MESH_FALLBACK_MAXITER = 100


def _build_vertex_adjacency(faces: np.ndarray, n_vertices: int) -> sp.csr_matrix:
    """Build a symmetric binary vertex adjacency matrix from triangle faces.

    Parameters
    ----------
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    n_vertices : int
        Total number of mesh vertices ``V``.

    Returns
    -------
    scipy.sparse.csr_matrix
        Symmetric ``(V, V)`` CSR adjacency matrix whose non-zero entries denote
        mesh edges.
    """
    src_edges = np.concatenate(
        [faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 1], faces[:, 2], faces[:, 0]]
    )
    dst_edges = np.concatenate(
        [faces[:, 1], faces[:, 2], faces[:, 0], faces[:, 0], faces[:, 1], faces[:, 2]]
    )
    edge_ones = np.ones(len(src_edges), dtype=np.int8)
    return sp.csr_matrix(
        (edge_ones, (src_edges, dst_edges)), shape=(n_vertices, n_vertices)
    )


def _regularize_micro_triangle_frames(
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    tri_areas: np.ndarray,
) -> TriangleRestFrames:
    """Regularize ultra-tiny 3D defect triangles with equilateral rest frames.

    Triangles with 3D area below ``1e-3`` times the mesh mean area are clamped
    to that floor and assigned isotropic equilateral inverse edge matrices so
    surrounding large triangles cannot crush them during barrier untangling.

    Parameters
    ----------
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entry of each triangle's inverse rest-edge matrix ``M_t``.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entry of each triangle's inverse rest-edge matrix ``M_t``.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entry of each triangle's inverse rest-edge matrix ``M_t``.
    tri_areas : ndarray of shape (F,), dtype float64
        Reference 3D triangle areas ``A_t``.

    Returns
    -------
    TriangleRestFrames
        Rest frames and areas for untangling; copies arrays only when at least
        one micro-triangle requires regularization.
    """
    if len(tri_areas) == 0:
        return TriangleRestFrames(m00=m00, m01=m01, m11=m11, areas=tri_areas)
    mean_area_global = float(np.mean(tri_areas))
    min_area = _MICRO_TRIANGLE_REL_AREA * mean_area_global
    micro_mask = tri_areas < min_area
    if np.any(micro_mask):
        reg_areas = np.maximum(tri_areas, min_area)
        reg_m00 = m00.copy()
        reg_m01 = m01.copy()
        reg_m11 = m11.copy()
        side = np.sqrt((4.0 / np.sqrt(3.0)) * reg_areas[micro_mask])
        reg_m00[micro_mask] = 1.0 / side
        reg_m01[micro_mask] = -1.0 / (np.sqrt(3.0) * side)
        reg_m11[micro_mask] = 2.0 / (np.sqrt(3.0) * side)
        return TriangleRestFrames(
            m00=reg_m00, m01=reg_m01, m11=reg_m11, areas=reg_areas
        )
    return TriangleRestFrames(m00=m00, m01=m01, m11=m11, areas=tri_areas)


def _eval_subpatch_min_det(
    uv_sub: np.ndarray,
    sub_faces: np.ndarray,
    true_areas_nd: np.ndarray,
) -> float:
    """Return minimum normalized Jacobian determinant over a normalized subpatch.

    Parameters
    ----------
    uv_sub : ndarray of shape (V_sub, 2), dtype float64
        Nondimensionalized 2D vertex coordinates of the subpatch.
    sub_faces : ndarray of shape (F_sub, 3), dtype int64
        Subpatch triangle indices into ``uv_sub``.
    true_areas_nd : ndarray of shape (F_sub,), dtype float64
        Nondimensionalized true 3D triangle areas (clamped away from zero).

    Returns
    -------
    float
        Minimum ratio ``A_{2D, t} / true_areas_nd[t]`` over ``sub_faces``.
    """
    areas_2d = signed_triangle_areas_2d(uv_sub, sub_faces)
    return float(np.min(areas_2d / true_areas_nd))


def _continuation_epsilon(min_det: float, round_idx: int) -> float:
    """Compute the Garanzha continuation parameter ``epsilon`` for one round.

    Parameters
    ----------
    min_det : float
        Current minimum normalized Jacobian determinant across the subpatch.
    round_idx : int
        Zero-based continuation round index.

    Returns
    -------
    float
        Positive barrier regularization parameter ``epsilon`` for
        :func:`garanzha_subpatch_fg`.

    Notes
    -----
    For ``round_idx >= 3``, caps ``epsilon`` by an exponential decay schedule
    ``0.45 * 0.20 ** (round_idx - 3)`` so the solver enters the Theorem 3
    regime ``epsilon in (0, 1)`` of Garanzha et al. (2021) and tightens toward
    zero even on stubborn inversions.
    """
    if min_det <= 0.0:
        eps = max(
            _EPS_MIN_NONPOS_DET,
            float(
                np.sqrt(_EPS_REG_FLOOR_SQ + _EPS_NEG_DET_SCALE_SQ * (min_det * min_det))
            ),
        )
    else:
        eps = max(_EPS_MIN_POS_DET, _EPS_POS_DET_SCALE * min_det)
    if round_idx >= _CONTINUATION_DECAY_START_ROUND:
        # Enter Theorem 3 regime eps in (0, 1) with monotone decay down to ~3e-5.
        eps = min(
            eps,
            _CONTINUATION_DECAY_BASE
            * (
                _CONTINUATION_DECAY_RATE
                ** (round_idx - _CONTINUATION_DECAY_START_ROUND)
            ),
        )
    return eps


def _untangle_subpatch(
    uv: np.ndarray,
    faces: np.ndarray,
    face_indices: np.ndarray,
    reg_frames: TriangleRestFrames,
    true_areas: np.ndarray,
    vertex_face_count: np.ndarray,
    stop_det: float = _LOCAL_STOP_DET,
    maxiter: int = _MAIN_PASS_MAXITER,
) -> np.ndarray:
    """Solve scale-invariant Garanzha continuation on a single face subpatch.

    Pins every subpatch vertex that also touches triangles outside
    ``face_indices`` (or pins one vertex when the entire mesh is selected),
    nondimensionalizes coordinates and rest frames by the subpatch mean
    triangle length scale, and runs ``L-BFGS-B`` continuation rounds until the
    minimum true normalized Jacobian determinant exceeds ``stop_det``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Current global 2D vertex coordinates (never mutated in place).
    faces : ndarray of shape (F, 3), dtype int64
        Global triangle vertex indices.
    face_indices : ndarray of shape (F_sub,), dtype int64
        Indices into ``faces`` defining the local subpatch.
    reg_frames : TriangleRestFrames
        Regularized per-triangle inverse rest frames and area weights.
    true_areas : ndarray of shape (F,), dtype float64
        True unregularized 3D triangle areas used for determinant evaluation.
    vertex_face_count : ndarray of shape (V,), dtype int64
        Number of global faces incident to each mesh vertex.
    stop_det : float, default=1e-4
        Target minimum normalized Jacobian determinant for early termination
        after at least one optimization round.
    maxiter : int, default=90
        Maximum ``L-BFGS-B`` iterations per continuation round.

    Returns
    -------
    ndarray of shape (V, 2), dtype float64
        Updated global 2D coordinates if untangling succeeded or improved
        positive determinants, otherwise the input ``uv`` reference.
    """
    if len(face_indices) == 0:
        return uv
    sub_faces_global = faces[face_indices]
    sub_verts, sub_faces_flat = np.unique(sub_faces_global, return_inverse=True)
    sub_faces = sub_faces_flat.reshape(sub_faces_global.shape).astype(np.int64)
    # A vertex is pinned when some incident face lies outside the subpatch.
    in_subpatch_count = np.bincount(sub_faces_flat.ravel(), minlength=len(sub_verts))
    touches_outside = vertex_face_count[sub_verts] > in_subpatch_count
    free_idx = np.flatnonzero(~touches_outside).astype(np.int64)
    if len(free_idx) == len(sub_verts) and len(free_idx) > 1:
        # Whole mesh selected on small synthetic meshes: pin 1 vertex for translation.
        free_idx = free_idx[1:]
    if len(free_idx) == 0:
        return uv

    sm00 = reg_frames.m00[face_indices]
    sm01 = reg_frames.m01[face_indices]
    sm11 = reg_frames.m11[face_indices]
    sareas = reg_frames.areas[face_indices]
    true_sareas = true_areas[face_indices]
    # Rescale coordinates and inverse frames by l_sub so L-BFGS-B is scale-invariant.
    l_sub = float(np.sqrt(max(float(np.mean(sareas)), _MIN_AREA_DENOM)))
    uv_sub = uv[sub_verts] / l_sub
    sm00_nd = sm00 * l_sub
    sm01_nd = sm01 * l_sub
    sm11_nd = sm11 * l_sub
    sareas_nd = np.maximum(sareas / (l_sub * l_sub), _MIN_SUBPATCH_AREA_ND)
    true_sareas_nd = np.maximum(true_sareas / (l_sub * l_sub), _MIN_AREA_DENOM)

    d_min_init = _eval_subpatch_min_det(uv_sub, sub_faces, true_sareas_nd)
    x = uv_sub[free_idx].ravel().copy()
    best_x = x.copy()
    best_d = d_min_init

    for round_idx in range(_MAX_CONTINUATION_ROUNDS):
        uv_sub[free_idx, 0] = x[0::2]
        uv_sub[free_idx, 1] = x[1::2]
        d_min = _eval_subpatch_min_det(uv_sub, sub_faces, true_sareas_nd)
        if d_min > best_d:
            best_d = d_min
            best_x = x.copy()
        if d_min > stop_det and round_idx >= 1:
            break
        eps = _continuation_epsilon(d_min, round_idx)
        res = opt.minimize(
            garanzha_subpatch_fg,
            x,
            args=(
                free_idx,
                uv_sub,
                sub_faces,
                sm00_nd,
                sm01_nd,
                sm11_nd,
                sareas_nd,
                eps,
            ),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": maxiter, "ftol": _LBFGSB_FTOL, "gtol": _LBFGSB_GTOL},
        )
        x = res.x

    uv_sub[free_idx, 0] = x[0::2]
    uv_sub[free_idx, 1] = x[1::2]
    d_final = _eval_subpatch_min_det(uv_sub, sub_faces, true_sareas_nd)
    if best_d > d_final:
        uv_sub[free_idx, 0] = best_x[0::2]
        uv_sub[free_idx, 1] = best_x[1::2]
        d_final = best_d

    if d_min_init > 0.0 and d_final <= d_min_init:
        return uv
    uv_out = uv.copy()
    uv_out[sub_verts] = uv_sub * l_sub
    return uv_out


def _untangle_pocket_components(
    uv: np.ndarray,
    faces: np.ndarray,
    seed_faces: np.ndarray,
    vertex_adj: sp.csr_matrix,
    reg_frames: TriangleRestFrames,
    true_areas: np.ndarray,
    vertex_face_count: np.ndarray,
    ring_radius: int,
    stop_det: float,
    maxiter: int,
) -> np.ndarray:
    """Expand seed defects by ``ring_radius`` hops and solve each pocket component.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Current global 2D vertex coordinates.
    faces : ndarray of shape (F, 3), dtype int64
        Global triangle vertex indices.
    seed_faces : ndarray of shape (K,), dtype int64
        Indices of defective or sliver seed triangles.
    vertex_adj : scipy.sparse.csr_matrix
        Symmetric ``(V, V)`` vertex adjacency matrix.
    reg_frames : TriangleRestFrames
        Regularized per-triangle inverse rest frames and area weights.
    true_areas : ndarray of shape (F,), dtype float64
        True unregularized 3D triangle areas.
    vertex_face_count : ndarray of shape (V,), dtype int64
        Number of global faces incident to each mesh vertex.
    ring_radius : int
        Number of topological edge-graph expansion hops around ``seed_faces``.
    stop_det : float
        Target minimum normalized Jacobian determinant for each component solve.
    maxiter : int
        Maximum ``L-BFGS-B`` iterations per continuation round.

    Returns
    -------
    ndarray of shape (V, 2), dtype float64
        Updated global 2D vertex coordinates after solving all connected
        components sequentially.
    """
    n_vertices = len(uv)
    mask_v = np.zeros(n_vertices, dtype=bool)
    mask_v[faces[seed_faces].ravel()] = True
    for _ in range(ring_radius):
        mask_v = mask_v | (vertex_adj.dot(mask_v.astype(np.int32)) > 0)
    sel_v = np.flatnonzero(mask_v)
    if len(sel_v) == 0:
        return uv
    sub_adj = vertex_adj[sel_v][:, sel_v]
    _, labels = csgraph.connected_components(sub_adj, directed=False)
    # Faces with all three vertices selected belong to exactly one component,
    # because their edges connect those vertices in ``sub_adj``.
    in_sel = mask_v[faces[:, 0]] & mask_v[faces[:, 1]] & mask_v[faces[:, 2]]
    sel_f = np.flatnonzero(in_sel)
    if len(sel_f) == 0:
        return uv
    v_label = np.full(n_vertices, -1, dtype=np.int64)
    v_label[sel_v] = labels
    f_label = v_label[faces[sel_f, 0]]
    order = np.argsort(f_label, kind="stable")
    sel_f = sel_f[order]
    f_label = f_label[order]
    bounds = np.flatnonzero(np.diff(f_label)) + 1
    for comp_faces in np.split(sel_f, bounds):
        uv = _untangle_subpatch(
            uv,
            faces,
            comp_faces,
            reg_frames,
            true_areas,
            vertex_face_count,
            stop_det=stop_det,
            maxiter=maxiter,
        )
    return uv


def untangle_garanzha_all(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    tri_areas: np.ndarray,
    max_passes: int = 6,
    uv_fallback: np.ndarray | None = None,
    local_only: bool = False,
    min_det_tol: float = 1e-12,
    min_det_margin: float = 0.03,
) -> np.ndarray:
    """Eliminate inverted or nearly collapsed triangles via Garanzha untangling.

    Solves each disconnected pocket independently with a decaying continuation
    schedule, safeguards degenerate micro-triangles, and optionally lifts
    barely-positive triangles above ``min_det_margin``. Falls back to a
    full-mesh pass (fixing 1 translation anchor, or returning ``uv_fallback``
    if provided) unless ``local_only=True``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Initial 2D vertex coordinates.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entry of each triangle's upper-triangular inverse rest frame.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    tri_areas : ndarray of shape (F,), dtype float64
        Reference 3D triangle areas ``A_{3D}``.
    max_passes : int, default=6
        Maximum number of expanding ``r``-ring untangling passes.
    uv_fallback : ndarray of shape (V, 2) or None, default=None
        Optional flip-free fallback layout (such as a positive-cotangent Tutte
        embedding) returned when ``local_only=False`` and full-mesh untangling
        still leaves ``min(det J) <= min_det_tol``.
    local_only : bool, default=False
        If ``True``, restricts optimization to localized ``r``-ring pockets
        with minimal determinant target ``1e-4``, disables sliver margin
        lifting, and disables full-mesh/``uv_fallback`` fallbacks.
    min_det_tol : float, default=1e-12
        Minimum acceptable normalized Jacobian determinant threshold used to
        trigger sliver margin lifting and global fallback passes.
    min_det_margin : float, default=0.03
        Target lower bound on ``A_{2D} / A_{3D}`` for post-untangle sliver
        lifting when ``local_only=False``.

    Returns
    -------
    ndarray of shape (V, 2), dtype float64
        Untangled 2D vertex coordinates (newly allocated copy).

    Notes
    -----
    All subpatch optimizations operate in dimensionless coordinates normalized
    by the local subpatch triangle length scale so convergence and step bounds
    are invariant under uniform spatial rescaling.

    References
    ----------
    .. [1] V. Garanzha, I. Kaporin, L. Kudryavtseva, F. Protais, N. Ray, and
       D. Sokolov, "Foldover-Free Maps in 50 Lines of Code," ACM Transactions
       on Graphics (TOG), vol. 40, no. 4, pp. 102:1-102:16, 2021.
    """
    if len(faces) == 0:
        return np.array(uv, dtype=np.float64, copy=True)

    faces_arr = np.asarray(faces, dtype=np.int64)
    m00_arr = np.asarray(m00, dtype=np.float64)
    m01_arr = np.asarray(m01, dtype=np.float64)
    m11_arr = np.asarray(m11, dtype=np.float64)
    tri_areas_arr = np.asarray(tri_areas, dtype=np.float64)
    uv_arr = np.asarray(uv, dtype=np.float64)

    effective_margin = 0.0 if local_only else max(0.0, float(min_det_margin))
    # Local-only callers (warm start, Stage 1b) accept the result only when the
    # displacement stays small, so they keep the minimal 1e-4 untangling target.
    main_stop_det = (
        _LOCAL_STOP_DET if local_only else max(_MIN_GLOBAL_STOP_DET, effective_margin)
    )
    if min_normalized_jacobian_det(uv_arr, faces_arr, tri_areas_arr) > max(
        _LOCAL_STOP_DET, effective_margin
    ):
        return uv_arr.copy()

    uv_cur = uv_arr.copy()
    n_vertices = len(uv_cur)
    vertex_adj = _build_vertex_adjacency(faces_arr, n_vertices)
    reg_frames = _regularize_micro_triangle_frames(
        m00_arr, m01_arr, m11_arr, tri_areas_arr
    )
    # Number of faces incident to each vertex, used to find subpatch vertices
    # that also touch faces outside the subpatch without scanning the whole mesh.
    vertex_face_count = np.bincount(faces_arr.ravel(), minlength=n_vertices)
    safe_tri_areas = np.maximum(tri_areas_arr, _MIN_AREA_DENOM)

    for pass_idx in range(max_passes):
        areas_2d = signed_triangle_areas_2d(uv_cur, faces_arr)
        bad_faces = np.flatnonzero(areas_2d / safe_tri_areas <= _LOCAL_STOP_DET)
        if len(bad_faces) == 0:
            break
        uv_cur = _untangle_pocket_components(
            uv_cur,
            faces_arr,
            bad_faces,
            vertex_adj,
            reg_frames,
            tri_areas_arr,
            vertex_face_count,
            ring_radius=_BASE_RING_RADIUS + _MAIN_PASS_RING_STEP * pass_idx,
            stop_det=main_stop_det,
            maxiter=_MAIN_PASS_MAXITER,
        )

    if (
        effective_margin > 0.0
        and min_normalized_jacobian_det(uv_cur, faces_arr, tri_areas_arr) > min_det_tol
    ):
        margin_stop_det = max(
            _MARGIN_PASS_MIN_STOP_DET, _MARGIN_PASS_SCALE * effective_margin
        )
        for margin_pass in range(_MAX_MARGIN_PASSES):
            areas_2d = signed_triangle_areas_2d(uv_cur, faces_arr)
            sliver_faces = np.flatnonzero(areas_2d / safe_tri_areas < effective_margin)
            if len(sliver_faces) == 0:
                break
            uv_cur = _untangle_pocket_components(
                uv_cur,
                faces_arr,
                sliver_faces,
                vertex_adj,
                reg_frames,
                tri_areas_arr,
                vertex_face_count,
                ring_radius=_BASE_RING_RADIUS + _MARGIN_PASS_RING_STEP * margin_pass,
                stop_det=margin_stop_det,
                maxiter=_MARGIN_PASS_MAXITER,
            )

    if (
        not local_only
        and min_normalized_jacobian_det(uv_cur, faces_arr, tri_areas_arr) <= min_det_tol
    ):
        uv_full = _untangle_subpatch(
            uv_cur.copy(),
            faces_arr,
            np.arange(len(faces_arr)),
            reg_frames,
            tri_areas_arr,
            vertex_face_count,
            stop_det=_FULL_MESH_FALLBACK_STOP_DET,
            maxiter=_FULL_MESH_FALLBACK_MAXITER,
        )
        if min_normalized_jacobian_det(uv_full, faces_arr, tri_areas_arr) > min_det_tol:
            return uv_full
        if (
            uv_fallback is not None
            and min_normalized_jacobian_det(uv_fallback, faces_arr, tri_areas_arr)
            > min_det_tol
        ):
            return np.array(uv_fallback, dtype=np.float64, copy=True)
        if count_flipped_triangles_np(uv_full, faces_arr) < count_flipped_triangles_np(
            uv_cur, faces_arr
        ):
            return uv_full

    return uv_cur
