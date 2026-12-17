r"""Continuum-mechanics energy and gradient Numba kernels for the RIGA flattener.

This module implements the four Numba-accelerated energy, gradient, and
local-global right-hand-side kernels used across the multiscale RIGA pipeline.
For each oriented triangle :math:`t = (i_0, i_1, i_2)` with 2D coordinates
:math:`u_i \in \mathbb{R}^2` and upper-triangular inverse local rest-frame
matrix :math:`M_t = \begin{bmatrix} m_{00} & m_{01} \\ 0 & m_{11} \end{bmatrix}`,
the 2D deformation gradient (Jacobian) is

.. math::
    J_t = D_{s,t} M_t
        = \begin{bmatrix} u_{i_1} - u_{i_0}, & u_{i_2} - u_{i_0} \end{bmatrix} M_t.

Isotropic First Piola-Kirchhoff Gradient Identity
-------------------------------------------------
Any orientation-preserving isotropic strain-energy density :math:`\psi(J)`
expressed in terms of the two 2D invariants :math:`I_2 = \|J\|_F^2` and
:math:`d = \det(J)` satisfies :math:`\partial I_2 / \partial J = 2 J` and
:math:`\partial d / \partial J = \operatorname{cof}(J) =
\begin{bmatrix} J_{11} & -J_{10} \\ -J_{01} & J_{00} \end{bmatrix}`, yielding
the 2D first Piola-Kirchhoff stress tensor

.. math::
    \frac{\partial \psi}{\partial J} = 2 \psi_s J + \psi_d \operatorname{cof}(J),
    \qquad
    \psi_s := \frac{\partial \psi}{\partial I_2},
    \quad
    \psi_d := \frac{\partial \psi}{\partial d}.

With area weight :math:`a_t`, setting :math:`P_t = a_t (\partial \psi / \partial J_t)`
maps directly to exact vertex gradients via :math:`[g_1, g_2] = P_t M_t^\top` and
:math:`g_0 = -(g_1 + g_2)`.

Energy Functionals
------------------
1. **Stage 1a — Coupled Geodesic SMACOF + ARAP** (:func:`smacof_coarse_rhs`):

   .. math::
       E_{1a}(U) = \frac{1}{2} \sum_{e=(i,j)} w_e (\|u_i - u_j\|_2 - d_e)^2
       + \frac{1}{2} \sum_t (\lambda_{\mathrm{ARAP}} a_t) \|J_t - R_t\|_F^2,

   where :math:`R_t \in \mathrm{SO}(2)` is the closest proper rotation to
   :math:`J_t`. Produces the Guttman majorization + ARAP local-step right-hand side.
2. **Stage 2 — Soft-Tethered Local-Global ARAP** (:func:`compute_arap_rhs_parallel`):

   .. math::
       E_2(U) = \frac{1}{2} \sum_t a_t \|J_t - R_t\|_F^2
       + \frac{1}{2} \sum_v \mu_v \|u_v - u_v^{\mathrm{macro}}\|_2^2,

   relaxing harmonic prolongation pin artifacts around macro anchor positions.
3. **Garanzha Regularized Quasi-Isometric Barrier** (:func:`garanzha_subpatch_fg`):

   .. math::
       E_G(U_{\mathrm{free}}) = \sum_t a_t \left(
           \frac{\|J_t\|_F^2}{2 \chi_\varepsilon(d_t)}
           + \frac{1}{2}\left(\chi_\varepsilon(d_t) + \chi_\varepsilon(d_t)^{-1}\right)
           - 2
       \right),

   using the smooth positive continuation
   :math:`\chi_\varepsilon(d) = \frac{1}{2}(d + \sqrt{d^2 + 4\varepsilon^2})`
   to untangle folded subpatches while holding exterior vertices fixed.
4. **Stage 1b / 3 — Coupled Geodesic + Equiareal + ARAP + Symmetric Dirichlet**
   (:func:`fine_coupled_fg`):

   .. math::
       E_3(U) = E_{\mathrm{ring}}(U) + \sum_t a_t \Big(
           c_{\mathrm{arap}} e_{\mathrm{ARAP}}(J_t)
           + c_{\mathrm{area}} e_{\mathrm{area}}(d_t)
           + c_{\mathrm{sd}} e_{\mathrm{SD}}(J_t)
       \Big),

   combining quartic stretch-stiffened :math:`k`-ring geodesic springs with
   ARAP, equiareal :math:`\frac{1}{2}(\ln d_t)^2`, and 2D Symmetric Dirichlet
   :math:`\frac{1}{4}(\|J_t\|_F^2 (1 + d_t^{-2}) - 4)` under a strict
   orientation-preserving guard (:math:`\det J_t \le 10^{-15} \Rightarrow +\infty`).

References
----------
- Borg, I., & Groenen, P. J. F. (2005). *Modern Multidimensional Scaling:
  Theory and Applications* (2nd ed.). Springer.
- Sorkine, O., & Alexa, M. (2007). As-Rigid-As-Possible Surface Modeling.
  *Eurographics Symposium on Geometry Processing (SGP)*, 109-116.
- Rabinovich, M., Poranne, R., Panozzo, D., & Sorkine-Hornung, O. (2017).
  Scalable Locally Injective Mappings. *ACM Transactions on Graphics (TOG)*,
  36(2), 16:1-16:16.
- Garanzha, V., Kaporin, I., Kudryavtseva, L., Protais, F., Ray, N., &
  Sokolov, D. (2021). Foldover-Free Maps in 50 Lines of Code.
  *ACM Transactions on Graphics (TOG)*, 40(4), 102:1-102:16.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

__all__ = [
    "compute_arap_rhs_parallel",
    "fine_coupled_fg",
    "garanzha_subpatch_fg",
    "smacof_coarse_rhs",
]


_MIN_DET_J = 1e-15
_MIN_TRACE_R_SQ = 1e-24
_MIN_ROT_NORM = 1e-15
_MIN_EDGE_TARGET = 1e-12
_REL_DIST_MIN = 1e-15
_MIN_REF_TARGET = 1e-300


@njit(inline="always")
def _compute_triangle_jacobian(
    uv: np.ndarray,
    i0: int,
    i1: int,
    i2: int,
    m00_t: float,
    m01_t: float,
    m11_t: float,
) -> tuple[float, float, float, float]:
    """Compute the 2x2 deformation gradient ``J = D_s @ M_t`` for one triangle."""
    dx1 = uv[i1, 0] - uv[i0, 0]
    dy1 = uv[i1, 1] - uv[i0, 1]
    dx2 = uv[i2, 0] - uv[i0, 0]
    dy2 = uv[i2, 1] - uv[i0, 1]
    j00 = dx1 * m00_t
    j01 = dx1 * m01_t + dx2 * m11_t
    j10 = dy1 * m00_t
    j11 = dy1 * m01_t + dy2 * m11_t
    return j00, j01, j10, j11


@njit(inline="always")
def _closest_so2_rotation(
    j00: float,
    j01: float,
    j10: float,
    j11: float,
) -> tuple[float, float]:
    """Compute ``(cos, sin)`` of the closest proper rotation ``R in SO(2)``."""
    trace_part = j00 + j11
    skew_part = j10 - j01
    rot_norm = np.sqrt(trace_part * trace_part + skew_part * skew_part)
    if rot_norm > _MIN_ROT_NORM:
        return trace_part / rot_norm, skew_part / rot_norm
    return 1.0, 0.0


@njit(inline="always")
def _piola_stress_to_vertex_grad(
    p00: float,
    p01: float,
    p10: float,
    p11: float,
    m00_t: float,
    m01_t: float,
    m11_t: float,
) -> tuple[float, float, float, float]:
    """Map 2x2 first Piola-Kirchhoff stress ``P`` to vertex gradients ``P @ M_t.T``."""
    grad_v1_x = p00 * m00_t + p01 * m01_t
    grad_v1_y = p10 * m00_t + p11 * m01_t
    grad_v2_x = p01 * m11_t
    grad_v2_y = p11 * m11_t
    return grad_v1_x, grad_v1_y, grad_v2_x, grad_v2_y


@njit(cache=True)
def smacof_coarse_rhs(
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
    lam_arap: float,
) -> tuple[float, float, float, np.ndarray]:
    """Compute Stage 1a coupled multi-hop geodesic SMACOF + ARAP energy and RHS.

    Evaluates the coupled geodesic stress and ARAP energy at ``uv`` together
    with the local-step right-hand side ``rhs`` for the global sparse Cholesky
    solve ``(L_w + lam_arap * L_arap) U_next = rhs``.

    Parameters
    ----------
    uv : ndarray of shape (n_vertices, 2), dtype=float64
        Current 2D vertex coordinates.
    eu : ndarray of shape (n_edges,), dtype=int32
        First endpoint index of each undirected ``k``-ring geodesic edge.
    ev : ndarray of shape (n_edges,), dtype=int32
        Second endpoint index of each undirected ``k``-ring geodesic edge.
    ed : ndarray of shape (n_edges,), dtype=float64
        Target 3D geodesic distances for each edge.
    ew : ndarray of shape (n_edges,), dtype=float64
        Non-negative SMACOF edge weights.
    faces : ndarray of shape (n_faces, 3), dtype=int64
        Triangle vertex indices.
    m00 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 0)`` entry of each triangle's upper-triangular inverse rest frame.
    m01 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    m11 : ndarray of shape (n_faces,), dtype=float64
        ``(1, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    w_areas : ndarray of shape (n_faces,), dtype=float64
        Per-triangle area weights.
    lam_arap : float
        Non-negative weight coupling the ARAP regularizer to geodesic SMACOF.

    Returns
    -------
    e_total : float
        Total coupled energy ``e_geo + e_arap``.
    e_geo : float
        Weighted geodesic stress energy ``0.5 * sum_e w_e * (d_e - ed_e)^2``.
    e_arap : float
        Weighted ARAP energy ``0.5 * sum_t lam_arap * w_areas[t] * ||J_t - R_t||_F^2``.
    rhs : ndarray of shape (n_vertices, 2), dtype=float64
        Combined SMACOF Guttman majorization and ARAP local-step right-hand side.
    """
    n_verts = len(uv)
    rhs = np.zeros((n_verts, 2), dtype=np.float64)
    e_geo = 0.0
    for edge_idx in range(len(eu)):
        vert_i = eu[edge_idx]
        vert_j = ev[edge_idx]
        weight = ew[edge_idx]
        target_dist = ed[edge_idx]
        dx = uv[vert_i, 0] - uv[vert_j, 0]
        dy = uv[vert_i, 1] - uv[vert_j, 1]
        dist_2d = np.sqrt(dx * dx + dy * dy)
        diff = dist_2d - target_dist
        e_geo += 0.5 * weight * diff * diff
        if dist_2d > _REL_DIST_MIN * max(target_dist, _MIN_REF_TARGET):
            factor = weight * (target_dist / dist_2d)
            force_x = factor * dx
            force_y = factor * dy
            rhs[vert_i, 0] += force_x
            rhs[vert_i, 1] += force_y
            rhs[vert_j, 0] -= force_x
            rhs[vert_j, 1] -= force_y

    e_arap = 0.0
    for tri_idx in range(len(faces)):
        weighted_area = lam_arap * w_areas[tri_idx]
        i0, i1, i2 = faces[tri_idx, 0], faces[tri_idx, 1], faces[tri_idx, 2]
        m00_t = m00[tri_idx]
        m01_t = m01[tri_idx]
        m11_t = m11[tri_idx]
        j00, j01, j10, j11 = _compute_triangle_jacobian(
            uv, i0, i1, i2, m00_t, m01_t, m11_t
        )
        cos_theta, sin_theta = _closest_so2_rotation(j00, j01, j10, j11)

        d00 = j00 - cos_theta
        d01 = j01 + sin_theta
        d10 = j10 - sin_theta
        d11 = j11 - cos_theta
        e_arap += 0.5 * weighted_area * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11)

        unit_r1_x, unit_r1_y, unit_r2_x, unit_r2_y = _piola_stress_to_vertex_grad(
            cos_theta, -sin_theta, sin_theta, cos_theta, m00_t, m01_t, m11_t
        )
        rhs_v1_x = weighted_area * unit_r1_x
        rhs_v1_y = weighted_area * unit_r1_y
        rhs_v2_x = weighted_area * unit_r2_x
        rhs_v2_y = weighted_area * unit_r2_y
        rhs[i1, 0] += rhs_v1_x
        rhs[i1, 1] += rhs_v1_y
        rhs[i2, 0] += rhs_v2_x
        rhs[i2, 1] += rhs_v2_y
        rhs[i0, 0] -= rhs_v1_x + rhs_v2_x
        rhs[i0, 1] -= rhs_v1_y + rhs_v2_y

    return e_geo + e_arap, e_geo, e_arap, rhs


@njit(parallel=True, cache=True)
def compute_arap_rhs_parallel(
    uv: np.ndarray,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    w_areas: np.ndarray,
    mu_m: np.ndarray,
    uv_macro: np.ndarray,
    buf_chunks: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Compute Stage 2 soft-tethered local ARAP energy and linear-solve RHS.

    Evaluates the soft-tethered ARAP objective
    ``0.5 * sum_t w_areas[t] * ||J_t - R_t||_F^2
    + 0.5 * sum_v mu_m[v] * ||u_v - uv_macro[v]||^2``
    and assembles the right-hand side ``rhs`` for the global solve
    ``(L_arap + diag(mu_m)) U_next = rhs`` using thread-local scratch chunks.

    Parameters
    ----------
    uv : ndarray of shape (n_vertices, 2), dtype=float64
        Current 2D vertex coordinates.
    faces : ndarray of shape (n_faces, 3), dtype=int64
        Triangle vertex indices.
    m00 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 0)`` entry of each triangle's upper-triangular inverse rest frame.
    m01 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    m11 : ndarray of shape (n_faces,), dtype=float64
        ``(1, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    w_areas : ndarray of shape (n_faces,), dtype=float64
        Per-triangle area weights.
    mu_m : ndarray of shape (n_vertices,), dtype=float64
        Per-vertex mass-lumped tethering weights.
    uv_macro : ndarray of shape (n_vertices, 2), dtype=float64
        Prolonged macro anchor positions for the quadratic soft tether.
    buf_chunks : ndarray of shape (n_chunks, n_vertices, 2), dtype=float64
        Preallocated per-chunk scratch buffer overwritten in place during
        parallel reduction.

    Returns
    -------
    e_total : float
        Sum of the ARAP energy and quadratic anchor tether energy.
    rhs : ndarray of shape (n_vertices, 2), dtype=float64
        Assembled local-step ARAP plus tether right-hand side.
    """
    n_verts = len(uv)
    n_faces = len(faces)
    n_chunks = buf_chunks.shape[0]
    e_arap_chunks = np.zeros(n_chunks, dtype=np.float64)
    face_chunk_size = (n_faces + n_chunks - 1) // n_chunks

    for chunk_id in prange(n_chunks):
        local_rhs = buf_chunks[chunk_id]
        local_rhs[:, :] = 0.0
        tri_start = chunk_id * face_chunk_size
        tri_end = min(n_faces, tri_start + face_chunk_size)
        e_arap_local = 0.0
        for tri_idx in range(tri_start, tri_end):
            weighted_area = w_areas[tri_idx]
            i0, i1, i2 = faces[tri_idx, 0], faces[tri_idx, 1], faces[tri_idx, 2]
            m00_t = m00[tri_idx]
            m01_t = m01[tri_idx]
            m11_t = m11[tri_idx]
            j00, j01, j10, j11 = _compute_triangle_jacobian(
                uv, i0, i1, i2, m00_t, m01_t, m11_t
            )
            cos_theta, sin_theta = _closest_so2_rotation(j00, j01, j10, j11)

            d00 = j00 - cos_theta
            d01 = j01 + sin_theta
            d10 = j10 - sin_theta
            d11 = j11 - cos_theta
            e_arap_local += (
                0.5 * weighted_area * (d00 * d00 + d01 * d01 + d10 * d10 + d11 * d11)
            )

            unit_r1_x, unit_r1_y, unit_r2_x, unit_r2_y = _piola_stress_to_vertex_grad(
                cos_theta, -sin_theta, sin_theta, cos_theta, m00_t, m01_t, m11_t
            )
            rhs_v1_x = weighted_area * unit_r1_x
            rhs_v1_y = weighted_area * unit_r1_y
            rhs_v2_x = weighted_area * unit_r2_x
            rhs_v2_y = weighted_area * unit_r2_y
            local_rhs[i1, 0] += rhs_v1_x
            local_rhs[i1, 1] += rhs_v1_y
            local_rhs[i2, 0] += rhs_v2_x
            local_rhs[i2, 1] += rhs_v2_y
            local_rhs[i0, 0] -= rhs_v1_x + rhs_v2_x
            local_rhs[i0, 1] -= rhs_v1_y + rhs_v2_y
        e_arap_chunks[chunk_id] = e_arap_local

    rhs = np.empty((n_verts, 2), dtype=np.float64)
    e_tether_chunks = np.zeros(n_chunks, dtype=np.float64)
    vert_chunk_size = (n_verts + n_chunks - 1) // n_chunks
    for chunk_id in prange(n_chunks):
        vert_start = chunk_id * vert_chunk_size
        vert_end = min(n_verts, vert_start + vert_chunk_size)
        e_tether_local = 0.0
        for vert_idx in range(vert_start, vert_end):
            tether_weight = mu_m[vert_idx]
            dx = uv[vert_idx, 0] - uv_macro[vert_idx, 0]
            dy = uv[vert_idx, 1] - uv_macro[vert_idx, 1]
            e_tether_local += 0.5 * tether_weight * (dx * dx + dy * dy)
            sum_x = tether_weight * uv_macro[vert_idx, 0]
            sum_y = tether_weight * uv_macro[vert_idx, 1]
            for src_chunk in range(n_chunks):
                sum_x += buf_chunks[src_chunk, vert_idx, 0]
                sum_y += buf_chunks[src_chunk, vert_idx, 1]
            rhs[vert_idx, 0] = sum_x
            rhs[vert_idx, 1] = sum_y
        e_tether_chunks[chunk_id] = e_tether_local

    return np.sum(e_arap_chunks) + np.sum(e_tether_chunks), rhs


@njit(cache=True)
def garanzha_subpatch_fg(
    x_free: np.ndarray,
    free_idx: np.ndarray,
    uv_sub: np.ndarray,
    sf: np.ndarray,
    sm00: np.ndarray,
    sm01: np.ndarray,
    sm11: np.ndarray,
    sareas: np.ndarray,
    eps: float,
) -> tuple[float, np.ndarray]:
    """Compute Garanzha regularized quasi-isometric energy and gradient on a subpatch.

    Evaluates the foldover-tolerant barrier energy of Garanzha et al. (2021)
    over a local triangle subpatch, updating only the free interior vertices
    ``free_idx`` while keeping pinned vertices fixed at their ``uv_sub`` positions.

    Parameters
    ----------
    x_free : ndarray of shape (2 * n_free,), dtype=float64
        Flattened ``(x, y)`` coordinates of the free subpatch vertices.
    free_idx : ndarray of shape (n_free,), dtype=int64
        Indices into ``uv_sub`` of the free subpatch vertices.
    uv_sub : ndarray of shape (n_sub_vertices, 2), dtype=float64
        Template 2D coordinates for all subpatch vertices (providing fixed
        positions for pinned vertices; copied internally and not mutated).
    sf : ndarray of shape (n_sub_faces, 3), dtype=int64
        Subpatch triangle vertex indices into ``uv_sub``.
    sm00 : ndarray of shape (n_sub_faces,), dtype=float64
        ``(0, 0)`` entry of each subpatch triangle's inverse rest frame.
    sm01 : ndarray of shape (n_sub_faces,), dtype=float64
        ``(0, 1)`` entry of each subpatch triangle's inverse rest frame.
    sm11 : ndarray of shape (n_sub_faces,), dtype=float64
        ``(1, 1)`` entry of each subpatch triangle's inverse rest frame.
    sareas : ndarray of shape (n_sub_faces,), dtype=float64
        Regularized area weights for the subpatch triangles.
    eps : float
        Positive continuation parameter controlling determinant regularization
        ``chi_eps(det J) = 0.5 * (det J + sqrt(det J^2 + 4 * eps^2))``.

    Returns
    -------
    e_total : float
        Total Garanzha quasi-isometric barrier energy over the subpatch.
    g_free : ndarray of shape (2 * n_free,), dtype=float64
        Gradient vector with respect to ``x_free``.
    """
    uv_local = uv_sub.copy()
    n_free = len(free_idx)
    for free_pos in range(n_free):
        vert_idx = free_idx[free_pos]
        uv_local[vert_idx, 0] = x_free[2 * free_pos]
        uv_local[vert_idx, 1] = x_free[2 * free_pos + 1]

    grad_local = np.zeros_like(uv_local)
    e_total = 0.0
    eps_sq = eps * eps
    four_eps_sq = 4.0 * eps_sq

    for tri_idx in range(len(sf)):
        area_t = sareas[tri_idx]
        i0, i1, i2 = sf[tri_idx, 0], sf[tri_idx, 1], sf[tri_idx, 2]
        m00_t = sm00[tri_idx]
        m01_t = sm01[tri_idx]
        m11_t = sm11[tri_idx]
        j00, j01, j10, j11 = _compute_triangle_jacobian(
            uv_local, i0, i1, i2, m00_t, m01_t, m11_t
        )

        det_j = j00 * j11 - j01 * j10
        frob_sq = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
        reg_rad = np.sqrt(det_j * det_j + four_eps_sq)
        # Positive smooth continuation for det_j <= 0 (Garanzha et al., SIGGRAPH 2021).
        chi = (
            0.5 * (det_j + reg_rad)
            if det_j >= 0.0
            else 2.0 * eps_sq / (-det_j + reg_rad)
        )
        dchi_ddet = chi / reg_rad
        inv_chi = 1.0 / chi

        e_total += area_t * (0.5 * frob_sq * inv_chi + 0.5 * (chi + inv_chi) - 2.0)

        psi_s = 0.5 * inv_chi
        psi_d = (
            -0.5 * frob_sq * inv_chi * inv_chi + 0.5 * (1.0 - inv_chi * inv_chi)
        ) * dchi_ddet
        coeff_s = 2.0 * area_t * psi_s
        coeff_d = area_t * psi_d

        p00 = coeff_s * j00 + coeff_d * j11
        p01 = coeff_s * j01 - coeff_d * j10
        p10 = coeff_s * j10 - coeff_d * j01
        p11 = coeff_s * j11 + coeff_d * j00

        grad_v1_x, grad_v1_y, grad_v2_x, grad_v2_y = _piola_stress_to_vertex_grad(
            p00, p01, p10, p11, m00_t, m01_t, m11_t
        )

        grad_local[i1, 0] += grad_v1_x
        grad_local[i1, 1] += grad_v1_y
        grad_local[i2, 0] += grad_v2_x
        grad_local[i2, 1] += grad_v2_y
        grad_local[i0, 0] -= grad_v1_x + grad_v2_x
        grad_local[i0, 1] -= grad_v1_y + grad_v2_y

    grad_free = np.empty(2 * n_free, dtype=np.float64)
    for free_pos in range(n_free):
        vert_idx = free_idx[free_pos]
        grad_free[2 * free_pos] = grad_local[vert_idx, 0]
        grad_free[2 * free_pos + 1] = grad_local[vert_idx, 1]
    return e_total, grad_free


@njit(parallel=True, cache=True)
def fine_coupled_fg(
    uv: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ed: np.ndarray,
    ew: np.ndarray,
    beta_stiff: float,
    faces: np.ndarray,
    m00: np.ndarray,
    m01: np.ndarray,
    m11: np.ndarray,
    areas: np.ndarray,
    c_arap: float,
    c_area: float,
    c_sd: float,
    buf_chunks: np.ndarray,
    want_grad: bool,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate coupled multi-hop geodesic + equiareal + ARAP + SymDir energy and grad.

    Used by both Stage 1b (coarse Sobolev polish) and Stage 3 (fine Sobolev
    polish). Enforces strict orientation preservation: if any triangle has
    ``det(J_t) <= 1e-15``, immediately returns ``np.inf`` energy and ``np.inf``
    component terms so Armijo line search rejects degenerate or flipped steps.

    Parameters
    ----------
    uv : ndarray of shape (n_vertices, 2), dtype=float64
        Current 2D vertex coordinates.
    eu : ndarray of shape (n_edges,), dtype=int32
        First endpoint index of each undirected ``k``-ring geodesic edge.
    ev : ndarray of shape (n_edges,), dtype=int32
        Second endpoint index of each undirected ``k``-ring geodesic edge.
    ed : ndarray of shape (n_edges,), dtype=float64
        Target 3D geodesic distances (edges with ``ed <= 1e-12`` are skipped).
    ew : ndarray of shape (n_edges,), dtype=float64
        Non-negative geodesic spring weights.
    beta_stiff : float
        Quartic stretch-stiffening coefficient applied when ``d_2d > ed``.
    faces : ndarray of shape (n_faces, 3), dtype=int64
        Triangle vertex indices.
    m00 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 0)`` entry of each triangle's upper-triangular inverse rest frame.
    m01 : ndarray of shape (n_faces,), dtype=float64
        ``(0, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    m11 : ndarray of shape (n_faces,), dtype=float64
        ``(1, 1)`` entry of each triangle's upper-triangular inverse rest frame.
    areas : ndarray of shape (n_faces,), dtype=float64
        Per-triangle 3D rest areas.
    c_arap : float
        Weight for the ARAP shape regularizer.
    c_area : float
        Weight for the equiareal ``0.5 * (ln det J)^2`` area term.
    c_sd : float
        Weight for the Symmetric Dirichlet injective barrier term.
    buf_chunks : ndarray of shape (n_chunks, n_vertices, 2), dtype=float64
        Preallocated per-chunk scratch buffer overwritten when ``want_grad=True``.
    want_grad : bool
        If True, assemble and return the full ``(n_vertices, 2)`` gradient;
        if False, skip gradient accumulation and return a ``(1, 2)`` placeholder.

    Returns
    -------
    e_total : float
        Total coupled objective energy, or ``np.inf`` if any face has
        ``det(J_t) <= 1e-15``.
    grad : ndarray of shape (n_vertices, 2) or (1, 2), dtype=float64
        Objective gradient with respect to ``uv`` when ``want_grad=True``,
        zero-filled on degenerate guard; ``(1, 2)`` zero array when
        ``want_grad=False``.
    terms : ndarray of shape (4,), dtype=float64
        Energy breakdown ``[e_ring, e_arap, e_area, e_sd]``, or all ``np.inf``
        if the degenerate guard triggers.
    """
    n_verts = len(uv)
    n_edges = len(eu)
    n_faces = len(faces)
    n_chunks = buf_chunks.shape[0]
    e_tri_chunks = np.zeros(n_chunks, dtype=np.float64)
    e_arap_chunks = np.zeros(n_chunks, dtype=np.float64)
    e_area_chunks = np.zeros(n_chunks, dtype=np.float64)
    e_sd_chunks = np.zeros(n_chunks, dtype=np.float64)
    bad_flag = np.zeros(n_chunks, dtype=np.int32)
    face_chunk_size = (n_faces + n_chunks - 1) // n_chunks

    for chunk_id in prange(n_chunks):
        local_grad = buf_chunks[chunk_id]
        if want_grad:
            local_grad[:, :] = 0.0
        tri_start = chunk_id * face_chunk_size
        tri_end = min(n_faces, tri_start + face_chunk_size)
        e_tri_local = 0.0
        e_arap_local = 0.0
        e_area_local = 0.0
        e_sd_local = 0.0
        for tri_idx in range(tri_start, tri_end):
            area_t = areas[tri_idx]
            i0, i1, i2 = faces[tri_idx, 0], faces[tri_idx, 1], faces[tri_idx, 2]
            m00_t = m00[tri_idx]
            m01_t = m01[tri_idx]
            m11_t = m11[tri_idx]
            j00, j01, j10, j11 = _compute_triangle_jacobian(
                uv, i0, i1, i2, m00_t, m01_t, m11_t
            )

            det_j = j00 * j11 - j01 * j10
            if det_j <= _MIN_DET_J:
                bad_flag[chunk_id] = 1
                break

            frob_sq = j00 * j00 + j01 * j01 + j10 * j10 + j11 * j11
            trace_r = np.sqrt(max(frob_sq + 2.0 * det_j, _MIN_TRACE_R_SQ))
            e_arap_t = 0.5 * (frob_sq + 2.0 - 2.0 * trace_r)
            log_det_j = np.log(det_j)
            e_area_t = 0.5 * log_det_j * log_det_j
            inv_det_j_sq = 1.0 / (det_j * det_j)
            e_sd_t = 0.25 * (frob_sq * (1.0 + inv_det_j_sq) - 4.0)
            weighted_arap = area_t * c_arap * e_arap_t
            weighted_area = area_t * c_area * e_area_t
            weighted_sd = area_t * c_sd * e_sd_t
            e_arap_local += weighted_arap
            e_area_local += weighted_area
            e_sd_local += weighted_sd
            e_tri_local += weighted_arap + weighted_area + weighted_sd

            if want_grad:
                psi_s = c_arap * 0.5 * (1.0 - 1.0 / trace_r) + c_sd * 0.25 * (
                    1.0 + inv_det_j_sq
                )
                psi_d = (
                    -c_arap / trace_r
                    + c_area * (log_det_j / det_j)
                    - c_sd * 0.5 * frob_sq * inv_det_j_sq / det_j
                )
                coeff_s = 2.0 * area_t * psi_s
                coeff_d = area_t * psi_d
                p00 = coeff_s * j00 + coeff_d * j11
                p01 = coeff_s * j01 - coeff_d * j10
                p10 = coeff_s * j10 - coeff_d * j01
                p11 = coeff_s * j11 + coeff_d * j00
                grad_v1_x, grad_v1_y, grad_v2_x, grad_v2_y = (
                    _piola_stress_to_vertex_grad(
                        p00, p01, p10, p11, m00_t, m01_t, m11_t
                    )
                )
                local_grad[i1, 0] += grad_v1_x
                local_grad[i1, 1] += grad_v1_y
                local_grad[i2, 0] += grad_v2_x
                local_grad[i2, 1] += grad_v2_y
                local_grad[i0, 0] -= grad_v1_x + grad_v2_x
                local_grad[i0, 1] -= grad_v1_y + grad_v2_y
        e_tri_chunks[chunk_id] = e_tri_local
        e_arap_chunks[chunk_id] = e_arap_local
        e_area_chunks[chunk_id] = e_area_local
        e_sd_chunks[chunk_id] = e_sd_local

    if np.sum(bad_flag) > 0:
        bad_grad = (
            np.zeros((n_verts, 2), dtype=np.float64)
            if want_grad
            else np.zeros((1, 2), dtype=np.float64)
        )
        return np.inf, bad_grad, np.full(4, np.inf, dtype=np.float64)

    e_edge_chunks = np.zeros(n_chunks, dtype=np.float64)
    edge_chunk_size = (n_edges + n_chunks - 1) // n_chunks
    for chunk_id in prange(n_chunks):
        edge_start = chunk_id * edge_chunk_size
        edge_end = min(n_edges, edge_start + edge_chunk_size)
        e_geo_local = 0.0
        local_grad = buf_chunks[chunk_id]
        for edge_idx in range(edge_start, edge_end):
            vert_i = eu[edge_idx]
            vert_j = ev[edge_idx]
            weight = ew[edge_idx]
            target_dist = ed[edge_idx]
            if target_dist <= _MIN_EDGE_TARGET:
                continue
            dx = uv[vert_i, 0] - uv[vert_j, 0]
            dy = uv[vert_i, 1] - uv[vert_j, 1]
            dist_2d = np.sqrt(dx * dx + dy * dy)
            diff = dist_2d - target_dist
            d_min_valid = _REL_DIST_MIN * target_dist
            if diff > 0.0 and beta_stiff > 0.0:
                rel_stretch = diff / target_dist
                e_geo_local += (
                    0.5
                    * weight
                    * diff
                    * diff
                    * (1.0 + beta_stiff * rel_stretch * rel_stretch)
                )
                if want_grad and dist_2d > d_min_valid:
                    grad_factor = (
                        weight
                        * diff
                        * (1.0 + 2.0 * beta_stiff * rel_stretch * rel_stretch)
                        / dist_2d
                    )
                    gx = grad_factor * dx
                    gy = grad_factor * dy
                    local_grad[vert_i, 0] += gx
                    local_grad[vert_i, 1] += gy
                    local_grad[vert_j, 0] -= gx
                    local_grad[vert_j, 1] -= gy
            else:
                e_geo_local += 0.5 * weight * diff * diff
                if want_grad and dist_2d > d_min_valid:
                    grad_factor = weight * diff / dist_2d
                    gx = grad_factor * dx
                    gy = grad_factor * dy
                    local_grad[vert_i, 0] += gx
                    local_grad[vert_i, 1] += gy
                    local_grad[vert_j, 0] -= gx
                    local_grad[vert_j, 1] -= gy
        e_edge_chunks[chunk_id] = e_geo_local

    grad = (
        np.empty((n_verts, 2), dtype=np.float64)
        if want_grad
        else np.zeros((1, 2), dtype=np.float64)
    )
    if want_grad:
        vert_chunk_size = (n_verts + n_chunks - 1) // n_chunks
        for chunk_id in prange(n_chunks):
            vert_start = chunk_id * vert_chunk_size
            vert_end = min(n_verts, vert_start + vert_chunk_size)
            for vert_idx in range(vert_start, vert_end):
                gx = 0.0
                gy = 0.0
                for src_chunk in range(n_chunks):
                    gx += buf_chunks[src_chunk, vert_idx, 0]
                    gy += buf_chunks[src_chunk, vert_idx, 1]
                grad[vert_idx, 0] = gx
                grad[vert_idx, 1] = gy

    e_ring_total = float(np.sum(e_edge_chunks))
    terms = np.empty(4, dtype=np.float64)
    terms[0] = e_ring_total
    terms[1] = float(np.sum(e_arap_chunks))
    terms[2] = float(np.sum(e_area_chunks))
    terms[3] = float(np.sum(e_sd_chunks))
    return float(np.sum(e_tri_chunks)) + e_ring_total, grad, terms
