r"""Optimization kernels and outer solvers for the RIGA cortical flattener.

Provides Numba-accelerated flip-free step bounds, translation-invariant local
Jacobi velocity smoothing, regularized Anderson-accelerated SMACOF, and
Sobolev (:math:`H^1`)-preconditioned two-loop L-BFGS with flip-free Armijo
backtracking and stall detection.

Algorithmic Components
----------------------
1. **Citardauq Flip-Free Step Bounds** (:func:`per_face_flipfree_steps`,
   :func:`max_flipfree_step`):
   Along a linear search step :math:`u(\alpha) = u + \alpha \, d`, the doubled
   signed area of triangle :math:`t = (i_0, i_1, i_2)` is the quadratic
   polynomial :math:`2 A_t(\alpha) = c_0 + c_1 \alpha + c_2 \alpha^2`. The
   smallest positive root :math:`\alpha_{\max, t} > 0` where :math:`A_t(\alpha)`
   crosses zero is computed via the cancellation-free Citardauq formula
   (:math:`c_0 / q` when :math:`c_1 < 0`, and :math:`q / (-c_2)` when
   :math:`c_1 \ge 0, c_2 < 0`), preventing catastrophic float64 cancellation
   on nearly collinear or sliver triangles.

2. **Translation-Invariant Local Jacobi Velocity Smoothing**
   (:func:`sparse_local_velocity_smooth`):
   When isolated sliver triangles severely cap the global flip-free step
   (:math:`\alpha_{\mathrm{raw}} \ll \alpha_{\mathrm{bulk}}`), damped Jacobi
   averaging (:math:`d_v \leftarrow (1 - \omega) d_v + \omega \bar{d}_{N(v)}`)
   is applied selectively within a local topological neighborhood of the
   flip-limiting seed faces. Because averaging over incident graph neighbors is
   affine-invariant with unit weights, bulk translation is preserved exactly
   while local shearing at sliver vertices is diffused away.

3. **Regularized Anderson-Accelerated SMACOF** (:func:`anderson_extrapolate`,
   :func:`run_smacof_loop`):
   Alternates coupled geodesic Guttman majorization + ARAP local-step
   right-hand sides with sparse Cholesky solves pinning vertex 0, accelerated
   by Type-II Anderson extrapolation (Walker & Ni, 2011) with scale-adaptive
   Tikhonov regularization and strict monotone energy-decrease safeguarding.

4. **Sobolev (:math:`H^1`)-Preconditioned Two-Loop L-BFGS**
   (:func:`run_sobolev_lbfgs`):
   Applies standard two-loop L-BFGS in the Sobolev metric induced by the
   positive-cotangent + mass-lumped preconditioner :math:`Q_{\mathrm{prec}}`
   with Barzilai-Borwein initial Hessian scaling
   :math:`\gamma_{\mathrm{BB}} = (s^\top Q_{\mathrm{prec}} s) / (s^\top y)`,
   mean-centered search directions, steepest-descent resets on non-descent or
   line-search failure, flip-free Armijo backtracking (with optional local
   velocity smoothing), and stall diagnostics distinguishing flip-bound
   deadzones from flat numerical minima.

References
----------
- Borg, I., & Groenen, P. J. F. (2005). *Modern Multidimensional Scaling:
  Theory and Applications* (2nd ed.). Springer.
- Walker, H. F., & Ni, P. (2011). Anderson acceleration for fixed-point
  iterations. *SIAM Journal on Numerical Analysis*, 49(4), 1715-1735.
- Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.).
  Springer.
- Smith, J., & Schaefer, S. (2015). Bijective parameterization with free
  boundaries. *ACM Transactions on Graphics (TOG)*, 34(4), 70:1-70:9.
- Kovalsky, S. Z., Galun, M., & Lipman, Y. (2016). Accelerated quadratic proxy
  for geometric optimization. *ACM Transactions on Graphics (TOG)*, 35(4),
  134:1-134:11.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import igl
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from numba import njit, prange

from ...mesh import _emit_snapshot
from ..base import FlattenCancelledError
from ._energies import smacof_coarse_rhs
from ._geometry import min_normalized_jacobian_det

# Flip-free step bounds and local velocity smoothing constants
_INF_STEP = 1e30
_FLIPFREE_STEP_SAFETY = 0.92
_LOCAL_SMOOTH_STEP_SAFETY = 0.90
_LOCAL_SMOOTH_TRIGGER_ALPHA = 0.05
_LOCAL_SMOOTH_CRITICAL_FLIP = 1e-4
_LOCAL_SMOOTH_BULK_RATIO = 4.0
_LOCAL_SMOOTH_ALPHA_FLOOR = 1e-30
_LOCAL_SMOOTH_BULK_QUANTILE_DENOM = 1000
_LOCAL_SMOOTH_SEED_MULT = 1.25
_LOCAL_SMOOTH_MIN_SEED_CAP = 50
_LOCAL_SMOOTH_SEED_FACE_DENOM = 20
_LOCAL_SMOOTH_THRESHOLD = 1.15
_LOCAL_SMOOTH_DONE_THRESHOLD = 1.12
_LOCAL_SMOOTH_ACTIVE_EXPANSION_RINGS = 2

# Armijo backtracking line search constants
_ARMIJO_C1 = 1e-4
_ARMIJO_BACKTRACK_FACTOR = 0.5
_MAX_ARMIJO_BACKTRACKS = 20
_MAX_LOCAL_ARMIJO_BACKTRACKS = 8
_FTOL_MIN_STEP = 0.5

# Sobolev Barzilai-Borwein scaling and curvature guard constants
_BB_GAMMA_MIN = 1e-3
_BB_GAMMA_MAX = 25.0
_BB_CURVATURE_TOL = 1e-8
_BB_CURVATURE_AREA_EPS = 1e-16

# Convergence, snapshot, and stall-detection thresholds
_MIN_AREA_SCALE = 1e-300
_REL_ENERGY_FLOOR = 1e-12
_INIT_LAST_SNAP_T = -1e30
_CONVERGENCE_STREAK_LIMIT = 2
_SMACOF_MIN_ITERS_BEFORE_STOP = 4
_MIN_ANDERSON_MEM = 2
_ANDERSON_REG_FRAC = 1e-10
_STALL_MIN_ITERS = 10
_STALL_MAX_STEP_SUM = 1.0
_STALL_MAX_MEDIAN_STEP = 1e-2
_STALL_MAX_FAILED_FLIP_STEP = 1e-2
_FLIP_CAPPED_ALPHA_MAX = 0.1
_FLIP_CAPPED_FRAC = 0.85
_CAP_STREAK_ALPHA_MAX = 0.06
_CAP_STREAK_FRAC = 0.90


@njit(parallel=True, cache=True)
def per_face_flipfree_steps(
    uv: np.ndarray, step: np.ndarray, faces: np.ndarray
) -> np.ndarray:
    """Compute exact per-face maximum step alpha > 0 before triangle inversion.

    Solves the per-triangle orientation polynomial
    ``c0 + c1 * alpha + c2 * alpha**2 = 0`` for its smallest strictly positive
    root using the cancellation-free Citardauq formulation.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Current orientation-preserving 2D vertex coordinates.
    step : ndarray of shape (V, 2), dtype float64
        Candidate vertex displacement vector.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.

    Returns
    -------
    ndarray of shape (F,), dtype float64
        Maximum admissible step ``alpha_t > 0`` per triangle before
        orientation reversal, ``0.0`` for already inverted or degenerate
        triangles (``c0 <= 0``), and ``1e30`` when no positive root exists.
        Returns an empty ``float64`` array when ``faces`` is empty.

    Notes
    -----
    For ``c0 > 0`` and ``c1 < 0``, the smallest positive root is evaluated as
    ``c0 / q`` with ``q = 0.5 * (-c1 + sqrt(c1**2 - 4 * c2 * c0))``, avoiding
    catastrophic float64 cancellation when ``|4 * c2 * c0| << c1**2``.
    """
    n_faces = len(faces)
    if n_faces == 0:
        return np.empty(0, dtype=np.float64)
    min_per_face = np.full(n_faces, _INF_STEP, dtype=np.float64)

    for tri_idx in prange(n_faces):
        i0, i1, i2 = faces[tri_idx, 0], faces[tri_idx, 1], faces[tri_idx, 2]
        dx1 = uv[i1, 0] - uv[i0, 0]
        dy1 = uv[i1, 1] - uv[i0, 1]
        dx2 = uv[i2, 0] - uv[i0, 0]
        dy2 = uv[i2, 1] - uv[i0, 1]
        vx1 = step[i1, 0] - step[i0, 0]
        vy1 = step[i1, 1] - step[i0, 1]
        vx2 = step[i2, 0] - step[i0, 0]
        vy2 = step[i2, 1] - step[i0, 1]

        c0 = dx1 * dy2 - dx2 * dy1
        c1 = dx1 * vy2 + vx1 * dy2 - dx2 * vy1 - vx2 * dy1
        c2 = vx1 * vy2 - vx2 * vy1

        best = _INF_STEP
        if c0 <= 0.0:
            best = 0.0
        elif c1 < 0.0:
            disc = c1 * c1 - 4.0 * c2 * c0
            if disc >= 0.0:
                q = 0.5 * (-c1 + np.sqrt(disc))
                if q > 0.0:
                    r1 = c0 / q
                    if r1 > 0.0 and r1 < best:
                        best = r1
        else:
            if c2 < 0.0:
                disc = c1 * c1 - 4.0 * c2 * c0
                q = 0.5 * (c1 + np.sqrt(disc))
                r1 = q / (-c2)
                if r1 > 0.0 and r1 < best:
                    best = r1
        min_per_face[tri_idx] = best

    return min_per_face


@njit(cache=True)
def max_flipfree_step(uv: np.ndarray, step: np.ndarray, faces: np.ndarray) -> float:
    """Compute exact maximum global step size alpha > 0 before any triangle flips.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Current 2D vertex coordinates.
    step : ndarray of shape (V, 2), dtype float64
        Candidate displacement direction.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.

    Returns
    -------
    float
        Minimum of :func:`per_face_flipfree_steps` across all faces, or
        ``1e30`` when ``faces`` is empty.
    """
    if len(faces) == 0:
        return _INF_STEP
    return float(np.min(per_face_flipfree_steps(uv, step, faces)))


@njit(cache=True)
def sparse_local_velocity_smooth(
    uv: np.ndarray,
    cur_dir: np.ndarray,
    faces: np.ndarray,
    seed_faces: np.ndarray,
    indptr: np.ndarray,
    indices: np.ndarray,
    expand_rings: int = 5,
    max_sweeps: int = 10,
    n_jacobi: int = 3,
    omega: float = 0.75,
) -> None:
    """Apply translation-invariant Jacobi velocity smoothing around flip-limiting faces.

    Mutates ``cur_dir`` in place solely at vertices inside the
    ``expand_rings``-hop BFS region of interest (ROI) around ``seed_faces``
    until every face touching the ROI reaches a flip-free step bound of at
    least ``1.12`` or ``max_sweeps`` sweeps complete.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Current 2D vertex coordinates.
    cur_dir : ndarray of shape (V, 2), dtype float64
        Candidate displacement field modified in place inside the local ROI.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    seed_faces : ndarray of shape (S,), dtype int32
        Indices of flip-limiting triangles seeding the local smoothing ROI.
    indptr : ndarray of shape (V + 1,), dtype int32
        CSR row pointer array of the off-diagonal vertex adjacency graph.
    indices : ndarray of shape (E,), dtype int32
        CSR column indices of adjacent vertices.
    expand_rings : int, default=5
        Topological BFS ring radius around ``seed_faces`` defining the fixed
        smoothing ROI.
    max_sweeps : int, default=10
        Maximum outer active-set sweeps.
    n_jacobi : int, default=3
        Number of damped Jacobi averaging passes per sweep.
    omega : float, default=0.75
        Damping factor in ``(0, 1]`` blending current vertex velocity with the
        unweighted neighbor average.

    Notes
    -----
    Because each Jacobi update forms a convex combination of ``cur_dir[v]``
    and the unweighted average of its CSR neighbors, adding a constant rigid
    translation vector to ``cur_dir`` commutes exactly with smoothing.
    Vertices outside the initial ``expand_rings`` BFS ROI are never mutated.
    """
    n_vertices = len(uv)
    if len(seed_faces) == 0 or n_vertices == 0 or len(faces) == 0:
        return

    visited = np.zeros(n_vertices, dtype=np.int8)
    queue_verts = np.empty(n_vertices, dtype=np.int32)
    queue_rings = np.empty(n_vertices, dtype=np.int32)
    tail = 0
    for k in range(len(seed_faces)):
        face_idx = seed_faces[k]
        for corner in range(3):
            vert = faces[face_idx, corner]
            if visited[vert] == 0 and tail < n_vertices:
                visited[vert] = 1
                queue_verts[tail] = vert
                queue_rings[tail] = 0
                tail += 1

    head = 0
    while head < tail:
        u = queue_verts[head]
        ring = queue_rings[head]
        head += 1
        if ring >= expand_rings:
            continue
        for idx in range(indptr[u], indptr[u + 1]):
            nbr = indices[idx]
            if visited[nbr] == 0 and tail < n_vertices:
                visited[nbr] = 1
                queue_verts[tail] = nbr
                queue_rings[tail] = ring + 1
                tail += 1

    roi_verts = queue_verts[:tail]
    sub_face_idx = np.empty(len(faces), dtype=np.int32)
    n_sub_faces = 0
    for tri_idx in range(len(faces)):
        if (
            visited[faces[tri_idx, 0]]
            or visited[faces[tri_idx, 1]]
            or visited[faces[tri_idx, 2]]
        ):
            sub_face_idx[n_sub_faces] = tri_idx
            n_sub_faces += 1
    if n_sub_faces == 0:
        return
    sub_faces = faces[sub_face_idx[:n_sub_faces]]

    active = np.zeros(n_vertices, dtype=np.int8)
    act_list = np.empty(tail, dtype=np.int32)
    tmp_dir = np.empty((tail, 2), dtype=np.float64)

    for _ in range(max_sweeps):
        af_sub = per_face_flipfree_steps(uv, cur_dir, sub_faces)
        min_af = _INF_STEP
        for k in range(tail):
            active[roi_verts[k]] = 0
        n_act = 0
        for k in range(n_sub_faces):
            alpha_face = af_sub[k]
            min_af = min(min_af, alpha_face)
            if alpha_face < _LOCAL_SMOOTH_THRESHOLD:
                for corner in range(3):
                    vert = sub_faces[k, corner]
                    # Only ROI vertices may be activated: act_list and tmp_dir hold
                    # ``tail`` entries and the reset above clears ROI vertices only.
                    if visited[vert] and active[vert] == 0:
                        active[vert] = 1
                        act_list[n_act] = vert
                        n_act += 1
        if min_af >= _LOCAL_SMOOTH_DONE_THRESHOLD or n_act == 0:
            break
        for _ in range(_LOCAL_SMOOTH_ACTIVE_EXPANSION_RINGS):
            prev_n = n_act
            for k in range(prev_n):
                u = act_list[k]
                for idx in range(indptr[u], indptr[u + 1]):
                    nbr = indices[idx]
                    if visited[nbr] and active[nbr] == 0 and n_act < tail:
                        active[nbr] = 1
                        act_list[n_act] = nbr
                        n_act += 1

        for _ in range(n_jacobi):
            for k in range(n_act):
                vert = act_list[k]
                row_start = indptr[vert]
                row_end = indptr[vert + 1]
                degree = row_end - row_start
                if degree <= 0:
                    tmp_dir[k, 0] = cur_dir[vert, 0]
                    tmp_dir[k, 1] = cur_dir[vert, 1]
                    continue
                sum_x = 0.0
                sum_y = 0.0
                for idx in range(row_start, row_end):
                    nbr = indices[idx]
                    sum_x += cur_dir[nbr, 0]
                    sum_y += cur_dir[nbr, 1]
                tmp_dir[k, 0] = (1.0 - omega) * cur_dir[vert, 0] + omega * (
                    sum_x / degree
                )
                tmp_dir[k, 1] = (1.0 - omega) * cur_dir[vert, 1] + omega * (
                    sum_y / degree
                )
            for k in range(n_act):
                vert = act_list[k]
                cur_dir[vert, 0] = tmp_dir[k, 0]
                cur_dir[vert, 1] = tmp_dir[k, 1]


def anderson_extrapolate(
    g_hist: list[np.ndarray],
    f_hist: list[np.ndarray],
    n_vertices: int,
    center: bool = False,
) -> np.ndarray | None:
    """Compute regularized Type-II Anderson acceleration iterate from history.

    Solves the regularized normal equations
    ``(dF^T dF + reg * I) gamma = dF^T f_{-1}`` over the last ``m`` fixed-point
    steps ``g_k = G(u_k)`` and residuals ``f_k = G(u_k) - u_k`` and returns
    ``g_{-1} - dG @ gamma`` reshaped to ``(n_vertices, 2)``.

    Parameters
    ----------
    g_hist : list of ndarray of shape (2 * n_vertices,)
        Flattened fixed-point outputs ``G(u_k)`` ordered oldest to newest.
    f_hist : list of ndarray of shape (2 * n_vertices,)
        Flattened fixed-point residuals ``G(u_k) - u_k`` paired with ``g_hist``.
    n_vertices : int
        Number of vertices ``V`` in the 2D embedding.
    center : bool, default=False
        If True, subtract the centroid of the extrapolated coordinates.

    Returns
    -------
    ndarray of shape (n_vertices, 2) or None
        Extrapolated 2D coordinates, or ``None`` if fewer than 2 history
        entries exist, the Gram trace is degenerate/non-finite, the linear
        solve fails, or the extrapolated iterate contains non-finite values.

    References
    ----------
    .. [1] H. F. Walker and P. Ni, "Anderson acceleration for fixed-point
       iterations," SIAM Journal on Numerical Analysis, vol. 49, no. 4,
       pp. 1715-1735, 2011.
    """
    if len(f_hist) < 2:
        return None
    hist_dim = len(f_hist) - 1
    d_f = np.column_stack([f_hist[j + 1] - f_hist[j] for j in range(hist_dim)])
    d_g = np.column_stack([g_hist[j + 1] - g_hist[j] for j in range(hist_dim)])
    gram = d_f.T @ d_f
    trace_val = float(np.trace(gram))
    if not np.isfinite(trace_val) or trace_val <= _MIN_AREA_SCALE:
        return None
    reg = max(_ANDERSON_REG_FRAC * trace_val / hist_dim, _MIN_AREA_SCALE)
    try:
        gamma = la.solve(
            gram + reg * np.eye(hist_dim), d_f.T @ f_hist[-1], assume_a="pos"
        )
    except la.LinAlgError:
        return None
    uv_acc = (g_hist[-1] - d_g @ gamma).reshape(n_vertices, 2)
    if not np.all(np.isfinite(uv_acc)):
        return None
    if center:
        uv_acc = uv_acc - uv_acc.mean(axis=0, keepdims=True)
    return uv_acc


def run_smacof_loop(
    uv: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    ew: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    l_arap: sp.csc_matrix,
    lam_arap: float,
    n_iters: int,
    anderson_mem: int,
    orig_area: float = 1.0,
    tol: float = 1e-6,
    cb: Callable[..., Any] | None = None,
    prolong_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    snap_stride: int = 1,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
    history: list[dict[str, Any]] | None = None,
    stage_name: str = "stage1a",
    t0_wall: float | None = None,
) -> tuple[np.ndarray, float]:
    """Run Anderson-accelerated coupled k-ring SMACOF + ARAP fixed-point loop.

    Pre-factorizes the coupled Laplacian system ``L_w + lam_arap * L_arap``
    with vertex ``0`` pinned via sparse Cholesky, then alternates Guttman + ARAP
    local-global updates with monotone-guarded Anderson acceleration until
    ``n_iters`` or two consecutive iterations satisfy ``rel_dE < tol`` and
    ``step_rms < tol``.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Initial 2D vertex coordinates.
    eu : ndarray of shape (E,), dtype int32
        First endpoint index of each undirected k-ring geodesic edge.
    ev : ndarray of shape (E,), dtype int32
        Second endpoint index of each undirected k-ring geodesic edge.
    ed : ndarray of shape (E,), dtype float64
        Target 3D geodesic edge distances.
    ew : ndarray of shape (E,), dtype float64
        Non-negative SMACOF edge weights.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    m00 : ndarray of shape (F,), dtype float64
        ``(0, 0)`` entry of each triangle's inverse rest frame.
    m01 : ndarray of shape (F,), dtype float64
        ``(0, 1)`` entry of each triangle's inverse rest frame.
    m11 : ndarray of shape (F,), dtype float64
        ``(1, 1)`` entry of each triangle's inverse rest frame.
    w_areas : ndarray of shape (F,), dtype float64
        Per-triangle rest area weights.
    l_arap : scipy.sparse.csc_matrix
        Assembled ``(V, V)`` P1 ARAP / cotangent stiffness matrix.
    lam_arap : float
        Non-negative coupling weight for the ARAP regularization term.
    n_iters : int
        Maximum number of SMACOF fixed-point iterations.
    anderson_mem : int
        Anderson acceleration history window size (clamped below at ``2``).
    orig_area : float, default=1.0
        Reference 3D surface area used for dimensionless step normalization.
    tol : float, default=1e-6
        Convergence threshold on both relative energy drop and area-normalized
        RMS step size (``0.0`` disables early stopping).
    cb : callable or None, default=None
        Optional snapshot callback receiving ``(uv_snap, metadata)``.
    prolong_fn : callable or None, default=None
        Optional prolongation map lifting coarse coordinates to fine resolution
        prior to snapshot emission.
    snap_stride : int, default=1
        Snapshot capture stride in iterations.
    snapshot_min_interval_s : float, default=0.0
        Minimum wall-clock interval in seconds between intermediate snapshots.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate raising
        :class:`~autoflatten.backend.base.FlattenCancelledError` when true.
    history : list of dict or None, default=None
        Optional list updated in place with per-iteration diagnostic records.
    stage_name : str, default="stage1a"
        Stage identifier stored in ``history`` entries.
    t0_wall : float or None, default=None
        ``time.perf_counter()`` reference timestamp for ``elapsed_s`` logging.

    Returns
    -------
    uv : ndarray of shape (V, 2), dtype float64
        Mean-centered 2D coordinates after SMACOF + ARAP optimization.
    energy : float
        Final coupled geodesic + ARAP energy value.

    Raises
    ------
    RuntimeError
        If sparse Cholesky pre-factorization of the coupled Laplacian fails.
    FlattenCancelledError
        If ``should_cancel()`` returns True before or during execution.
    """
    if should_cancel is not None and should_cancel():
        raise FlattenCancelledError()
    uv = uv - uv.mean(axis=0, keepdims=True)
    n_vertices = len(uv)
    vert_diag = np.arange(n_vertices, dtype=np.int32)
    lw_rows = np.concatenate([eu, ev, vert_diag])
    lw_cols = np.concatenate([ev, eu, vert_diag])
    diag_weights = np.bincount(eu, weights=ew, minlength=n_vertices) + np.bincount(
        ev, weights=ew, minlength=n_vertices
    )
    lw_mat = sp.csc_matrix(
        (np.concatenate([-ew, -ew, diag_weights]), (lw_rows, lw_cols)),
        (n_vertices, n_vertices),
    )
    system_mat = (lw_mat + lam_arap * l_arap).tocsc()

    mq = igl.min_quad_with_fixed_data()
    ok = igl.min_quad_with_fixed_precompute(
        system_mat,
        np.array([0], dtype=np.int64),
        sp.csc_matrix((0, n_vertices)),
        True,
        mq,
    )
    if ok is False:
        raise RuntimeError("SMACOF Cholesky precompute failed (disconnected mesh?).")
    zero_pin = np.zeros((1, 2), dtype=np.float64)
    empty_eq = np.zeros((0, 2), dtype=np.float64)

    g_hist: list[np.ndarray] = []
    f_hist: list[np.ndarray] = []
    max_hist = max(_MIN_ANDERSON_MEM, int(anderson_mem))
    e_curr, e_geo, e_arap, rhs = smacof_coarse_rhs(
        uv, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
    )
    if history is not None:
        history.append(
            {
                "stage": stage_name,
                "iter": 0,
                "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                "energy": float(e_curr),
                "e_geo": float(e_geo),
                "e_arap": float(e_arap),
                "rel_dE": 0.0,
                "step_rms": 0.0,
                "aa_accepted": False,
            }
        )

    small_streak = 0
    area_scale = max(float(orig_area), _MIN_AREA_SCALE)
    last_snap_t = _INIT_LAST_SNAP_T

    for it in range(n_iters):
        if should_cancel is not None and should_cancel():
            raise FlattenCancelledError()
        uv_next = igl.min_quad_with_fixed_solve(mq, -rhs, zero_pin, empty_eq)
        uv_next -= uv_next.mean(axis=0, keepdims=True)
        residual = (uv_next - uv).ravel()
        g_hist.append(uv_next.ravel().copy())
        f_hist.append(residual.copy())
        if len(g_hist) > max_hist:
            g_hist.pop(0)
            f_hist.pop(0)

        e_next, e_geo_next, e_arap_next, rhs_next = smacof_coarse_rhs(
            uv_next, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
        )
        aa_accepted = False
        uv_aa = anderson_extrapolate(g_hist, f_hist, n_vertices, center=True)
        if uv_aa is not None:
            e_aa, e_geo_aa, e_arap_aa, rhs_aa = smacof_coarse_rhs(
                uv_aa, eu, ev, ed, ew, faces, m00, m01, m11, w_areas, lam_arap
            )
            if e_aa < e_next:
                uv_next, e_next, e_geo_next, e_arap_next, rhs_next = (
                    uv_aa,
                    e_aa,
                    e_geo_aa,
                    e_arap_aa,
                    rhs_aa,
                )
                aa_accepted = True

        step_rms = float(
            np.sqrt(np.mean(np.sum((uv_next - uv) ** 2, axis=1)) / area_scale)
        )
        rel_de = (e_curr - e_next) / max(abs(e_curr), area_scale * _REL_ENERGY_FLOOR)

        uv, e_curr, e_geo, e_arap, rhs = (
            uv_next,
            e_next,
            e_geo_next,
            e_arap_next,
            rhs_next,
        )

        if history is not None:
            history.append(
                {
                    "stage": stage_name,
                    "iter": it + 1,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "energy": float(e_curr),
                    "e_geo": float(e_geo),
                    "e_arap": float(e_arap),
                    "rel_dE": float(rel_de),
                    "step_rms": float(step_rms),
                    "aa_accepted": aa_accepted,
                }
            )

        if (
            tol > 0.0
            and it >= _SMACOF_MIN_ITERS_BEFORE_STOP
            and 0.0 <= rel_de < tol
            and step_rms < tol
        ):
            small_streak += 1
        else:
            small_streak = 0
        done = small_streak >= _CONVERGENCE_STREAK_LIMIT or it == n_iters - 1

        if cb is not None and (it == 0 or (it + 1) % max(1, snap_stride) == 0 or done):
            now_t = time.perf_counter()
            if (
                snapshot_min_interval_s <= 0.0
                or it == 0
                or done
                or (now_t - last_snap_t) >= snapshot_min_interval_s
            ):
                last_snap_t = now_t
                uv_snap = prolong_fn(uv) if prolong_fn is not None else uv
                cb = _emit_snapshot(
                    cb,
                    uv_snap,
                    iteration=it + 1,
                    max_iters=int(n_iters),
                    energy=float(e_curr),
                )

        if small_streak >= _CONVERGENCE_STREAK_LIMIT:
            break

    return uv, float(e_curr)


@dataclass(frozen=True)
class _LineSearchOutcome:
    """Outcome of a single flip-free Armijo backtracking line search attempt."""

    accepted: bool
    uv: np.ndarray
    energy: float
    terms: np.ndarray
    effective_step: float
    raw_flip_step: float
    used_local_smoothing: bool


def _compute_lbfgs_direction(
    grad: np.ndarray,
    s_hist: list[np.ndarray],
    y_hist: list[np.ndarray],
    rho_hist: list[float],
    gamma_bb: float,
    mq_solver: igl.min_quad_with_fixed_data,
    empty_constraints: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute mean-centered Sobolev-preconditioned two-loop L-BFGS direction."""
    q_vec = grad.copy()
    alpha_hist: list[float] = []
    for s_vec, y_vec, rho in zip(
        reversed(s_hist), reversed(y_hist), reversed(rho_hist), strict=True
    ):
        alpha_i = rho * float(np.sum(s_vec * q_vec))
        alpha_hist.append(alpha_i)
        q_vec -= alpha_i * y_vec
    alpha_hist.reverse()

    z_vec = gamma_bb * igl.min_quad_with_fixed_solve(
        mq_solver, -q_vec, empty_constraints, empty_constraints
    )
    for s_vec, y_vec, rho, alpha_i in zip(
        s_hist, y_hist, rho_hist, alpha_hist, strict=True
    ):
        beta_i = rho * float(np.sum(y_vec * z_vec))
        z_vec += (alpha_i - beta_i) * s_vec

    direction = -z_vec
    direction -= direction.mean(axis=0, keepdims=True)
    directional_deriv = float(np.sum(grad * direction))
    return direction, directional_deriv


def _compute_sobolev_steepest_direction(
    grad: np.ndarray,
    mq_solver: igl.min_quad_with_fixed_data,
    empty_constraints: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute mean-centered Sobolev steepest-descent direction and slope."""
    direction = -igl.min_quad_with_fixed_solve(
        mq_solver, -grad, empty_constraints, empty_constraints
    )
    direction -= direction.mean(axis=0, keepdims=True)
    directional_deriv = float(np.sum(grad * direction))
    return direction, directional_deriv


def _extract_offdiag_csr_neighbors(
    preconditioner: sp.spmatrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract off-diagonal CSR adjacency arrays from a sparse preconditioner."""
    prec_csr = preconditioner.tocsr()
    offdiag = (prec_csr - sp.diags(prec_csr.diagonal())).tocsr()
    offdiag.eliminate_zeros()
    return offdiag.indptr.astype(np.int32), offdiag.indices.astype(np.int32)


def _try_locally_smoothed_armijo_step(
    uv: np.ndarray,
    grad: np.ndarray,
    f_val: float,
    search_dir: np.ndarray,
    dir_deriv: float,
    raw_flip_step: float,
    raw_init_alpha: float,
    fg_fn: Callable[[np.ndarray, bool], tuple[float, np.ndarray, np.ndarray]],
    faces: np.ndarray,
    indptr_nb: np.ndarray,
    indices_nb: np.ndarray,
) -> _LineSearchOutcome | None:
    """Attempt locally smoothed Armijo step when isolated slivers cap global step."""
    s_centered = search_dir - search_dir.mean(axis=0, keepdims=True)
    af_faces = per_face_flipfree_steps(uv, s_centered, faces)
    kth_bulk = max(
        1, min(len(faces) - 1, len(faces) // _LOCAL_SMOOTH_BULK_QUANTILE_DENOM)
    )
    af_bulk = float(np.partition(af_faces, kth_bulk)[kth_bulk])
    al_bulk = min(1.0, _LOCAL_SMOOTH_STEP_SAFETY * af_bulk)
    if al_bulk <= _LOCAL_SMOOTH_BULK_RATIO * max(
        raw_init_alpha, _LOCAL_SMOOTH_ALPHA_FLOOR
    ):
        return None

    seed_faces = np.flatnonzero(af_faces < (_LOCAL_SMOOTH_SEED_MULT * al_bulk)).astype(
        np.int32
    )
    max_seed_faces = max(
        _LOCAL_SMOOTH_MIN_SEED_CAP, len(faces) // _LOCAL_SMOOTH_SEED_FACE_DENOM
    )
    if not (0 < len(seed_faces) < max_seed_faces):
        return None

    cur_dir = (al_bulk * s_centered).copy()
    sparse_local_velocity_smooth(
        uv,
        cur_dir,
        faces,
        seed_faces,
        indptr_nb,
        indices_nb,
        expand_rings=5,
        max_sweeps=10,
        n_jacobi=3,
        omega=0.75,
    )
    af_loc = max_flipfree_step(uv, cur_dir, faces)
    gtp_loc = float(np.sum(grad * cur_dir))
    al_loc = min(1.0, _LOCAL_SMOOTH_STEP_SAFETY * af_loc)
    if not (gtp_loc < 0.0 and (al_loc * gtp_loc) < (raw_init_alpha * dir_deriv)):
        return None

    alpha = al_loc
    for _ in range(_MAX_LOCAL_ARMIJO_BACKTRACKS):
        if alpha <= 0.0:
            break
        cand = uv + alpha * cur_dir
        cand_f, _, cand_terms = fg_fn(cand, False)
        if np.isfinite(cand_f) and cand_f <= f_val + _ARMIJO_C1 * alpha * gtp_loc:
            return _LineSearchOutcome(
                accepted=True,
                uv=cand,
                energy=float(cand_f),
                terms=cand_terms,
                effective_step=float(alpha * al_bulk),
                raw_flip_step=float(raw_flip_step),
                used_local_smoothing=True,
            )
        alpha *= _ARMIJO_BACKTRACK_FACTOR
    return None


def _flipfree_armijo_search(
    uv: np.ndarray,
    grad: np.ndarray,
    f_val: float,
    terms: np.ndarray,
    search_dir: np.ndarray,
    dir_deriv: float,
    fg_fn: Callable[[np.ndarray, bool], tuple[float, np.ndarray, np.ndarray]],
    faces: np.ndarray,
    q_prec: sp.spmatrix,
    enable_local_step_smoothing: bool,
    cap_streak: int,
    neighbor_csr: tuple[np.ndarray, np.ndarray] | None,
) -> tuple[_LineSearchOutcome, tuple[np.ndarray, np.ndarray] | None]:
    """Run flip-free Armijo line search with optional local velocity smoothing."""
    af_raw = max_flipfree_step(uv, search_dir, faces)
    al_raw = min(1.0, _FLIPFREE_STEP_SAFETY * af_raw)

    if (
        enable_local_step_smoothing
        and len(faces) > 1
        and al_raw < _LOCAL_SMOOTH_TRIGGER_ALPHA
        and (cap_streak >= 1 or af_raw < _LOCAL_SMOOTH_CRITICAL_FLIP)
    ):
        if neighbor_csr is None:
            neighbor_csr = _extract_offdiag_csr_neighbors(q_prec)
        indptr_nb, indices_nb = neighbor_csr
        local_outcome = _try_locally_smoothed_armijo_step(
            uv=uv,
            grad=grad,
            f_val=f_val,
            search_dir=search_dir,
            dir_deriv=dir_deriv,
            raw_flip_step=af_raw,
            raw_init_alpha=al_raw,
            fg_fn=fg_fn,
            faces=faces,
            indptr_nb=indptr_nb,
            indices_nb=indices_nb,
        )
        if local_outcome is not None:
            return local_outcome, neighbor_csr

    alpha = al_raw
    for _ in range(_MAX_ARMIJO_BACKTRACKS):
        if alpha <= 0.0:
            break
        cand = uv + alpha * search_dir
        cand_f, _, cand_terms = fg_fn(cand, False)
        if np.isfinite(cand_f) and cand_f <= f_val + _ARMIJO_C1 * alpha * dir_deriv:
            return (
                _LineSearchOutcome(
                    accepted=True,
                    uv=cand,
                    energy=float(cand_f),
                    terms=cand_terms,
                    effective_step=float(alpha),
                    raw_flip_step=float(af_raw),
                    used_local_smoothing=False,
                ),
                neighbor_csr,
            )
        alpha *= _ARMIJO_BACKTRACK_FACTOR

    return (
        _LineSearchOutcome(
            accepted=False,
            uv=uv,
            energy=float(f_val),
            terms=terms,
            effective_step=float(alpha),
            raw_flip_step=float(af_raw),
            used_local_smoothing=False,
        ),
        neighbor_csr,
    )


def _summarize_sobolev_lbfgs_stats(
    alphas_taken: list[float],
    flip_capped_iters: int,
    local_smoothed_iters: int,
    n_iters: int,
    converged_tol: bool,
    exit_reason: str,
    failed_raw_flip_step: float,
    *,
    nonfinite_abort: bool = False,
) -> dict[str, Any]:
    """Summarize Sobolev L-BFGS step statistics and classify stall state."""
    step_sum = float(sum(alphas_taken))
    median_step = float(np.median(alphas_taken)) if alphas_taken else 0.0
    small_steps = len(alphas_taken) == 0 or (
        step_sum < _STALL_MAX_STEP_SUM and median_step < _STALL_MAX_MEDIAN_STEP
    )
    # A stall means the flip-free bound kept the steps small. A line search that
    # fails with a loose bound, or a non-descent exit, means the energy is already
    # at a numerical minimum, which is convergence rather than a stall.
    cap_binding = (
        exit_reason == "line_search"
        and failed_raw_flip_step < _STALL_MAX_FAILED_FLIP_STEP
    ) or (len(alphas_taken) > 0 and 2 * flip_capped_iters >= len(alphas_taken))
    stalled = bool(
        nonfinite_abort
        or (
            n_iters >= _STALL_MIN_ITERS
            and not converged_tol
            and exit_reason in ("max_iters", "line_search")
            and small_steps
            and cap_binding
        )
    )
    return {
        "iters_run": len(alphas_taken),
        "step_sum": step_sum,
        "median_step": median_step,
        "flip_capped_iters": int(flip_capped_iters),
        "local_smoothed_iters": int(local_smoothed_iters),
        "converged_tol": bool(converged_tol),
        "exit_reason": "nonfinite" if nonfinite_abort else exit_reason,
        "nonfinite_abort": bool(nonfinite_abort),
        "stalled": stalled,
    }


def run_sobolev_lbfgs(
    uv: np.ndarray,
    mq_s: igl.min_quad_with_fixed_data,
    q_prec: sp.csc_matrix,
    fg_fn: Callable[[np.ndarray, bool], tuple[float, np.ndarray, np.ndarray]],
    faces: np.ndarray,
    tri_areas: np.ndarray,
    orig_area: float,
    n_iters: int,
    lbfgs_mem: int,
    gtol: float = 1e-6,
    ftol: float = 1e-7,
    cb: Callable[..., Any] | None = None,
    prolong_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    snap_stride: int = 1,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
    history: list[dict[str, Any]] | None = None,
    stage_name: str = "stage3",
    t0_wall: float | None = None,
    enable_local_step_smoothing: bool = False,
    stats_out: dict[str, Any] | None = None,
) -> tuple[np.ndarray, float]:
    """Run flip-free Sobolev-preconditioned L-BFGS with steepest reset and Armijo.

    Optimizes a continuous orientation-preserving objective ``fg_fn`` using a
    two-loop L-BFGS recursion preconditioned by the positive-cotangent +
    mass-lumped Sobolev metric ``q_prec`` (solved via ``mq_s``), Barzilai-Borwein
    initial Hessian scaling, flip-free Armijo line search (with optional local
    Jacobi velocity smoothing around sliver faces), and stall detection.

    Parameters
    ----------
    uv : ndarray of shape (V, 2), dtype float64
        Initial strictly flip-free 2D vertex coordinates.
    mq_s : igl.min_quad_with_fixed_data
        Pre-factorized unconstrained sparse Cholesky solver for ``q_prec``.
    q_prec : scipy.sparse.csc_matrix
        Symmetric positive-definite ``(V, V)`` Sobolev preconditioner.
    fg_fn : callable
        Objective callback ``fg_fn(uv, want_grad)`` returning
        ``(energy, grad, terms)`` where ``terms`` is a 4-element breakdown
        ``[e_ring, e_arap, e_area, e_sd]``.
    faces : ndarray of shape (F, 3), dtype int64
        Triangle vertex indices.
    tri_areas : ndarray of shape (F,), dtype float64
        Reference 3D triangle areas used for ``min_det_j`` diagnostics.
    orig_area : float
        Reference 3D patch area used to normalize ``grad_rms`` and ``rel_dE``.
    n_iters : int
        Maximum L-BFGS iterations.
    lbfgs_mem : int
        Maximum number of L-BFGS curvature pairs ``(s, y)`` stored (``0``
        reduces to Sobolev-preconditioned steepest descent with BB scaling).
    gtol : float, default=1e-6
        Stopping threshold on area-normalized RMS gradient norm
        (``0.0`` disables gradient stopping).
    ftol : float, default=1e-7
        Stopping threshold on relative energy decrease over two consecutive
        steps with effective step ``alpha >= 0.5`` (``0.0`` disables).
    cb : callable or None, default=None
        Optional snapshot callback receiving ``(uv_snap, metadata)``.
    prolong_fn : callable or None, default=None
        Optional prolongation map lifting coarse coordinates to fine resolution
        prior to snapshot emission.
    snap_stride : int, default=1
        Snapshot capture stride in iterations.
    snapshot_min_interval_s : float, default=0.0
        Minimum wall-clock interval in seconds between intermediate snapshots.
    should_cancel : callable or None, default=None
        Optional zero-argument cancellation predicate raising
        :class:`~autoflatten.backend.base.FlattenCancelledError` when true.
    history : list of dict or None, default=None
        Optional list updated in place with per-iteration diagnostic records.
    stage_name : str, default="stage3"
        Stage identifier stored in ``history`` entries.
    t0_wall : float or None, default=None
        ``time.perf_counter()`` reference timestamp for ``elapsed_s`` logging.
    enable_local_step_smoothing : bool, default=False
        If True, attempt translation-invariant local Jacobi velocity smoothing
        when isolated slivers trigger consecutive or severe step capping.
    stats_out : dict or None, default=None
        Optional dictionary cleared and populated in place with run summary
        statistics (``iters_run``, ``step_sum``, ``median_step``,
        ``flip_capped_iters``, ``local_smoothed_iters``, ``converged_tol``,
        ``exit_reason``, ``nonfinite_abort``, ``stalled``).

    Returns
    -------
    uv : ndarray of shape (V, 2), dtype float64
        Final 2D vertex coordinates.
    energy : float
        Final objective value evaluated at ``uv``.

    Raises
    ------
    FlattenCancelledError
        If ``should_cancel()`` returns True before or during execution.
    """
    if should_cancel is not None and should_cancel():
        raise FlattenCancelledError()
    empty_constraints = np.zeros((0, 2), dtype=np.float64)
    area_scale = max(float(orig_area), _MIN_AREA_SCALE)
    eps_area = _BB_CURVATURE_AREA_EPS * area_scale
    alphas_taken: list[float] = []
    flip_capped_iters = 0
    local_smoothed_iters = 0
    converged_tol = False
    # Why the loop ended: "max_iters", "gtol", "ftol", "line_search" or "no_descent".
    exit_reason = "max_iters"
    # Flip-free step bound of the search that failed, when exit_reason is "line_search".
    failed_a_flip = np.inf

    f_val, grad, terms = fg_fn(uv, True)
    if not np.isfinite(f_val):
        if stats_out is not None:
            stats_out.clear()
            stats_out.update(
                _summarize_sobolev_lbfgs_stats(
                    alphas_taken=alphas_taken,
                    flip_capped_iters=flip_capped_iters,
                    local_smoothed_iters=local_smoothed_iters,
                    n_iters=n_iters,
                    converged_tol=converged_tol,
                    exit_reason=exit_reason,
                    failed_raw_flip_step=failed_a_flip,
                    nonfinite_abort=True,
                )
            )
        return uv, float(f_val)

    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rho_list: list[float] = []
    gamma_bb = 1.0
    small_f_streak = 0
    cap_streak = 0
    neighbor_csr: tuple[np.ndarray, np.ndarray] | None = None

    if history is not None:
        grad_rms0 = float(np.sqrt(np.sum(grad * grad) / area_scale))
        history.append(
            {
                "stage": stage_name,
                "iter": 0,
                "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                "energy": float(f_val),
                "e_ring": float(terms[0]),
                "e_arap": float(terms[1]),
                "e_area": float(terms[2]),
                "e_sd": float(terms[3]),
                "grad_rms": grad_rms0,
                "gtp_norm": 0.0,
                "rel_dE": 0.0,
                "alpha": 0.0,
                "alpha_flip": 0.0,
                "gamma_bb": float(gamma_bb),
                "reset_used": False,
                "local_smoothed": False,
                "min_det_j": min_normalized_jacobian_det(uv, faces, tri_areas),
            }
        )

    last_snap_t = _INIT_LAST_SNAP_T
    for it in range(n_iters):
        if should_cancel is not None and should_cancel():
            raise FlattenCancelledError()
        grad_rms = float(np.sqrt(np.sum(grad * grad) / area_scale))
        if gtol > 0.0 and grad_rms < gtol:
            converged_tol = True
            exit_reason = "gtol"
            break

        p, gtp = _compute_lbfgs_direction(
            grad=grad,
            s_hist=s_list,
            y_hist=y_list,
            rho_hist=rho_list,
            gamma_bb=gamma_bb,
            mq_solver=mq_s,
            empty_constraints=empty_constraints,
        )
        reset_used = False
        if gtp >= 0.0:
            reset_used = True
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            gamma_bb = 1.0
            p, gtp = _compute_sobolev_steepest_direction(
                grad=grad,
                mq_solver=mq_s,
                empty_constraints=empty_constraints,
            )
            if gtp >= 0.0:
                exit_reason = "no_descent"
                break

        ls_outcome, neighbor_csr = _flipfree_armijo_search(
            uv=uv,
            grad=grad,
            f_val=f_val,
            terms=terms,
            search_dir=p,
            dir_deriv=gtp,
            fg_fn=fg_fn,
            faces=faces,
            q_prec=q_prec,
            enable_local_step_smoothing=enable_local_step_smoothing,
            cap_streak=cap_streak,
            neighbor_csr=neighbor_csr,
        )
        if not ls_outcome.accepted and (len(s_list) > 0 or gamma_bb != 1.0):
            reset_used = True
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            gamma_bb = 1.0
            p, gtp = _compute_sobolev_steepest_direction(
                grad=grad,
                mq_solver=mq_s,
                empty_constraints=empty_constraints,
            )
            if gtp < 0.0:
                ls_outcome, neighbor_csr = _flipfree_armijo_search(
                    uv=uv,
                    grad=grad,
                    f_val=f_val,
                    terms=terms,
                    search_dir=p,
                    dir_deriv=gtp,
                    fg_fn=fg_fn,
                    faces=faces,
                    q_prec=q_prec,
                    enable_local_step_smoothing=enable_local_step_smoothing,
                    cap_streak=cap_streak,
                    neighbor_csr=neighbor_csr,
                )

        if not ls_outcome.accepted:
            exit_reason = "line_search"
            failed_a_flip = float(ls_outcome.raw_flip_step)
            break

        uv_try = ls_outcome.uv
        f_try = ls_outcome.energy
        alpha = ls_outcome.effective_step
        a_flip = ls_outcome.raw_flip_step
        used_local = ls_outcome.used_local_smoothing

        alphas_taken.append(float(alpha))
        if a_flip < _FLIP_CAPPED_ALPHA_MAX and alpha >= _FLIP_CAPPED_FRAC * a_flip:
            flip_capped_iters += 1
        if used_local:
            local_smoothed_iters += 1
        if (
            not used_local
            and a_flip < _CAP_STREAK_ALPHA_MAX
            and alpha >= _CAP_STREAK_FRAC * a_flip
        ):
            cap_streak += 1
        else:
            cap_streak = 0

        _, grad_new, terms_try = fg_fn(uv_try, True)
        s_vec = uv_try - uv
        y_vec = grad_new - grad
        sy = float(np.sum(s_vec * y_vec))
        s_q_s = float(np.sum(s_vec * q_prec.dot(s_vec)))
        if s_q_s > eps_area and sy > _BB_CURVATURE_TOL * s_q_s:
            gamma_bb = float(np.clip(s_q_s / sy, _BB_GAMMA_MIN, _BB_GAMMA_MAX))
            if lbfgs_mem > 0:
                if len(s_list) >= lbfgs_mem:
                    s_list.pop(0)
                    y_list.pop(0)
                    rho_list.pop(0)
                s_list.append(s_vec)
                y_list.append(y_vec)
                rho_list.append(1.0 / sy)

        rel_f = (f_val - f_try) / max(abs(f_val), area_scale * _REL_ENERGY_FLOOR)
        uv = uv_try
        f_val = f_try
        grad = grad_new
        terms = terms_try

        if history is not None:
            grad_rms_new = float(np.sqrt(np.sum(grad * grad) / area_scale))
            history.append(
                {
                    "stage": stage_name,
                    "iter": it + 1,
                    "elapsed_s": (time.perf_counter() - t0_wall) if t0_wall else 0.0,
                    "energy": float(f_val),
                    "e_ring": float(terms[0]),
                    "e_arap": float(terms[1]),
                    "e_area": float(terms[2]),
                    "e_sd": float(terms[3]),
                    "grad_rms": grad_rms_new,
                    "gtp_norm": float(gtp / area_scale),
                    "rel_dE": float(rel_f),
                    "alpha": float(alpha),
                    "alpha_flip": float(a_flip),
                    "gamma_bb": float(gamma_bb),
                    "reset_used": reset_used,
                    "local_smoothed": bool(used_local),
                    "min_det_j": min_normalized_jacobian_det(uv, faces, tri_areas),
                }
            )

        if ftol > 0.0 and alpha >= _FTOL_MIN_STEP and 0.0 <= rel_f < ftol:
            small_f_streak += 1
        else:
            small_f_streak = 0
        done = small_f_streak >= _CONVERGENCE_STREAK_LIMIT or it == n_iters - 1

        if cb is not None and (it == 0 or (it + 1) % max(1, snap_stride) == 0 or done):
            now_t = time.perf_counter()
            if (
                snapshot_min_interval_s <= 0.0
                or it == 0
                or done
                or (now_t - last_snap_t) >= snapshot_min_interval_s
            ):
                last_snap_t = now_t
                uv_snap = prolong_fn(uv) if prolong_fn is not None else uv
                snap_kwargs: dict[str, Any] = {
                    "iteration": it + 1,
                    "max_iters": int(n_iters),
                    "energy": float(f_val),
                }
                if prolong_fn is None:
                    snap_kwargs["n_flipped"] = 0
                cb = _emit_snapshot(
                    cb,
                    uv_snap,
                    **snap_kwargs,
                )

        if small_f_streak >= _CONVERGENCE_STREAK_LIMIT:
            converged_tol = True
            exit_reason = "ftol"
            break

    if stats_out is not None:
        stats_out.clear()
        stats_out.update(
            _summarize_sobolev_lbfgs_stats(
                alphas_taken=alphas_taken,
                flip_capped_iters=flip_capped_iters,
                local_smoothed_iters=local_smoothed_iters,
                n_iters=n_iters,
                converged_tol=converged_tol,
                exit_reason=exit_reason,
                failed_raw_flip_step=failed_a_flip,
                nonfinite_abort=False,
            )
        )
    return uv, float(f_val)


# Backward-compatible private aliases used during incremental refactoring
_anderson_extrapolate = anderson_extrapolate
_run_smacof_loop = run_smacof_loop
_run_sobolev_lbfgs = run_sobolev_lbfgs

__all__ = [
    "anderson_extrapolate",
    "max_flipfree_step",
    "per_face_flipfree_steps",
    "run_smacof_loop",
    "run_sobolev_lbfgs",
    "sparse_local_velocity_smooth",
]
