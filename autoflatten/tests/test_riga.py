"""Unit and integration tests for the RIGA flattening solver."""

import os

import numpy as np
import pytest
from scipy.spatial import Delaunay

from autoflatten.backend import get_backend
from autoflatten.backend.riga.solver import (
    RigaConfig,
    RigaFlattener,
    align_to_freesurfer_orientation_ccw,
    count_flipped_triangles_np,
    max_flipfree_step,
    precompute_arap_frames,
    untangle_garanzha_all,
)
from autoflatten.io import extract_patch_faces, read_patch, write_patch
from autoflatten.viz import parse_log_file


def _make_spherical_cap(
    radius: float = 1.0, n_rings: int = 10, max_theta: float = 1.15
):
    """Build a disk-topology curved spherical cap with CCW outward normals."""
    pts_2d = [(0.0, 0.0)]
    for r_idx in range(1, n_rings + 1):
        frac = r_idx / n_rings
        n_ring_pts = 6 * r_idx
        angles = np.linspace(0.0, 2.0 * np.pi, n_ring_pts, endpoint=False)
        for ang in angles:
            pts_2d.append((frac * np.cos(ang), frac * np.sin(ang)))
    pts_2d = np.asarray(pts_2d, dtype=np.float64)
    tri = Delaunay(pts_2d)
    faces = tri.simplices.astype(np.int64)

    r_disk = np.linalg.norm(pts_2d, axis=1)
    phi = np.arctan2(pts_2d[:, 1], pts_2d[:, 0])
    theta = r_disk * max_theta
    v3d = radius * np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )

    # Ensure triangles have positive CCW orientation on the +Z projection.
    v0, v1, v2 = v3d[faces[:, 0], :2], v3d[faces[:, 1], :2], v3d[faces[:, 2], :2]
    signed = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (
        v1[:, 1] - v0[:, 1]
    )
    flip_mask = signed < 0
    faces[flip_mask] = faces[flip_mask][:, [0, 2, 1]]
    return v3d, faces


def _make_vnotch_obtuse_patch(n_rings: int = 10):
    """Build a curved cortical-like patch with a sharp concave V-notch and obtuse tris."""
    v3d, faces = _make_spherical_cap(radius=50.0, n_rings=n_rings, max_theta=1.05)
    # Remove a narrow angular wedge on +X to create a non-convex cut notch.
    cx = (v3d[faces[:, 0], 0] + v3d[faces[:, 1], 0] + v3d[faces[:, 2], 0]) / 3.0
    cy = (v3d[faces[:, 0], 1] + v3d[faces[:, 1], 1] + v3d[faces[:, 2], 1]) / 3.0
    ang = np.abs(np.arctan2(cy, cx))
    rad = np.hypot(cx, cy)
    keep_f = ~((rad > 16.0) & (ang < 0.28))
    faces_cut = faces[keep_f]
    used = np.unique(faces_cut)
    remap = np.full(len(v3d), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    v_cut = v3d[used].copy()
    f_cut = remap[faces_cut]
    # Add anisotropic stretch along Y + radial warp to create obtuse triangles.
    v_cut[:, 1] *= 1.35
    v_cut[:, 2] += 4.0 * np.sin(0.12 * v_cut[:, 0]) * np.cos(0.10 * v_cut[:, 1])
    return v_cut, f_cut


def _align_procrustes_rms(a: np.ndarray, b: np.ndarray) -> float:
    """Compute rigid Procrustes RMS distance between two centered 2D point clouds."""
    ac = a - a.mean(axis=0, keepdims=True)
    bc = b - b.mean(axis=0, keepdims=True)
    u_m, _, vt_m = np.linalg.svd(ac.T @ bc)
    rot = u_m @ vt_m
    if np.linalg.det(rot) < 0:
        vt_m = vt_m.copy()
        vt_m[-1, :] *= -1.0
        rot = u_m @ vt_m
    return float(np.sqrt(np.mean(np.sum((ac @ rot - bc) ** 2, axis=1))))


class TestRigaSolver:
    """Core mathematical and algorithmic invariants of RIGA."""

    def test_scale_invariance_and_curved_cap(self):
        """R=1 and R=100 caps flatten flip-free with exact dimensionless invariance."""
        v1, f1 = _make_spherical_cap(radius=1.0, n_rings=10, max_theta=1.15)
        v100, f100 = _make_spherical_cap(radius=100.0, n_rings=10, max_theta=1.15)

        cfg = RigaConfig(verbose=False, align_orientation=False)
        fl1 = RigaFlattener(cfg)
        fl1.vertices = v1.copy()
        fl1.fiducial_vertices = v1
        fl1.faces = f1
        uv1 = fl1.run()

        fl100 = RigaFlattener(RigaConfig(verbose=False, align_orientation=False))
        fl100.vertices = v100.copy()
        fl100.fiducial_vertices = v100
        fl100.faces = f100
        uv100 = fl100.run()

        assert count_flipped_triangles_np(uv1, f1) == 0
        assert count_flipped_triangles_np(uv100, f100) == 0
        rms = _align_procrustes_rms(uv1, uv100 / 100.0)
        assert rms < 1e-4

        # Check edge-length geodesic distortion on the curved cap is low
        u_idx, v_idx = f1[:, 0], f1[:, 1]
        d3 = np.linalg.norm(v1[u_idx] - v1[v_idx], axis=1)
        d2 = np.linalg.norm(uv1[u_idx] - uv1[v_idx], axis=1)
        rel_err = float(np.mean(np.abs(d2 - d3) / d3))
        assert rel_err < 0.08

    def test_vnotch_obtuse_patch_no_flips(self):
        """Sharp V-notch concave boundary and obtuse triangles remain 0-flip."""
        v_cut, f_cut = _make_vnotch_obtuse_patch(n_rings=11)
        fl = RigaFlattener(RigaConfig(verbose=False))
        fl.vertices = v_cut.copy()
        fl.fiducial_vertices = v_cut
        fl.faces = f_cut
        uv = fl.run()

        assert count_flipped_triangles_np(uv, f_cut) == 0
        assert np.all(np.isfinite(uv))

    def test_garanzha_untangler_eliminates_folds(self):
        """Garanzha subpatch untangler recovers 0 flips from >10 folded triangles."""
        v3d, faces = _make_spherical_cap(radius=10.0, n_rings=8, max_theta=0.05)
        uv_rest = v3d[:, :2].copy()
        # Flatten z so reference frames match the initial clean 2D layout closely
        v_flat = np.column_stack([uv_rest, np.zeros(len(uv_rest))])
        m00, m01, m11, areas = precompute_arap_frames(v_flat, faces)

        # Deliberately fold two separate interior vertex clusters across neighbors
        uv_folded = uv_rest.copy()
        rng = np.random.default_rng(7)
        interior_rings = np.arange(7, 45)
        for v_idx in interior_rings[:5]:
            uv_folded[v_idx] += np.array([2.8, 2.1]) + 0.3 * rng.standard_normal(2)
        for v_idx in interior_rings[18:22]:
            uv_folded[v_idx] -= np.array([2.5, 2.3])

        n_before = count_flipped_triangles_np(uv_folded, faces)
        assert n_before > 10

        uv_clean = untangle_garanzha_all(uv_folded, faces, m00, m01, m11, areas)
        assert count_flipped_triangles_np(uv_clean, faces) == 0

    def test_max_flipfree_step_exactness(self):
        """Stepping just under alpha_max keeps 0 flips; just over flips >= 1 tri."""
        v3d, faces = _make_spherical_cap(radius=1.0, n_rings=4, max_theta=0.01)
        uv = v3d[:, :2].copy()
        assert count_flipped_triangles_np(uv, faces) == 0

        rng = np.random.default_rng(123)
        step = rng.standard_normal(uv.shape) * 0.25
        alpha_max = max_flipfree_step(uv, step, faces)
        assert 0.0 < alpha_max < 1e10

        assert count_flipped_triangles_np(uv + 0.99 * alpha_max * step, faces) == 0
        assert count_flipped_triangles_np(uv + 1.01 * alpha_max * step, faces) >= 1

    def test_orientation_alignment_preserves_ccw_both_chirality(self):
        """align_to_freesurfer_orientation_ccw never flips triangles on +Z or -Z patches."""
        v3d, faces = _make_spherical_cap(radius=1.0, n_rings=6, max_theta=0.7)
        fl = RigaFlattener(RigaConfig(verbose=False, align_orientation=False))
        fl.vertices = v3d
        fl.fiducial_vertices = v3d
        fl.faces = faces
        uv = fl.run()
        assert count_flipped_triangles_np(uv, faces) == 0

        aligned_pos = align_to_freesurfer_orientation_ccw(uv, v3d, faces)
        assert count_flipped_triangles_np(aligned_pos, faces) == 0

        # Invert Z normal so freesurfer_projection mirrors Y -> unconstrained SVD would flip
        v3d_neg = v3d.copy()
        v3d_neg[:, 2] = -v3d_neg[:, 2]
        aligned_neg = align_to_freesurfer_orientation_ccw(uv, v3d_neg, faces)
        assert count_flipped_triangles_np(aligned_neg, faces) == 0

    def test_determinism_across_reruns(self):
        """Repeated RIGA runs on the same mesh produce bitwise/tightly identical UVs."""
        v3d, faces = _make_spherical_cap(radius=25.0, n_rings=7, max_theta=0.9)
        uvs = []
        for _ in range(2):
            fl = RigaFlattener(RigaConfig(verbose=False))
            fl.vertices = v3d.copy()
            fl.fiducial_vertices = v3d.copy()
            fl.faces = faces.copy()
            uvs.append(fl.run())
        assert np.allclose(uvs[0], uvs[1], atol=1e-10)

    def test_single_triangle_guard(self):
        """Single-triangle patch returns isometric coordinates cleanly."""
        v3d = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [1.0, 4.0, 0.0]])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        fl = RigaFlattener(RigaConfig(verbose=False, align_orientation=False))
        fl.vertices = v3d
        fl.fiducial_vertices = v3d
        fl.faces = faces
        uv = fl.run()
        assert uv.shape == (3, 2)
        assert count_flipped_triangles_np(uv, faces) == 0

    def test_multiscale_coarse_to_fine_path_and_uniform_area(self):
        """Coarse-to-fine RIGA v2 path produces 0 flips and uniform triangle areas."""
        v_cut, f_cut = _make_vnotch_obtuse_patch(n_rings=12)
        cfg = RigaConfig(
            coarse_target_faces=250,
            coarse_smacof_iters=35,
            coarse_polish_iters=12,
            stage3_iters=15,
            verbose=False,
        )
        assert len(f_cut) > int(cfg.coarse_target_faces * 1.5)

        fl = RigaFlattener(cfg)
        fl.vertices = v_cut.copy()
        fl.fiducial_vertices = v_cut
        fl.faces = f_cut
        uv = fl.run()

        assert count_flipped_triangles_np(uv, f_cut) == 0
        assert np.all(np.isfinite(uv))

        from autoflatten.mesh import (
            compute_3d_surface_area_np as compute_3d_surface_area,
        )

        _, _, _, tri_areas_3d = precompute_arap_frames(v_cut, f_cut)
        p0, p1, p2 = uv[f_cut[:, 0]], uv[f_cut[:, 1]], uv[f_cut[:, 2]]
        a2d = np.abs(
            0.5
            * (
                (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
            )
        )
        scale_a = compute_3d_surface_area(v_cut, f_cut) / max(float(np.sum(a2d)), 1e-12)
        area_log = np.abs(np.log2(np.maximum(a2d * scale_a, 1e-12) / tri_areas_3d))
        assert float(np.percentile(area_log, 90)) < 0.35


class TestRigaEndToEnd:
    """End-to-end backend, I/O, log parser, and snapshot collector integration."""

    def test_backend_flatten_roundtrip_and_snapshots(self, tmp_path):
        """get_backend('riga').flatten produces valid .flat.patch.3d, .log, and .npz."""
        nib = pytest.importorskip("nibabel")

        v3d, faces = _make_spherical_cap(radius=50.0, n_rings=9, max_theta=1.0)
        surf_dir = tmp_path / "sub-test" / "surf"
        surf_dir.mkdir(parents=True)
        surf_path = surf_dir / "lh.fiducial"
        patch_path = surf_dir / "lh.autoflatten.patch.3d"
        out_path = surf_dir / "lh.autoflatten.flat.patch.3d"
        snap_path = tmp_path / "snaps.npz"

        nib.freesurfer.write_geometry(str(surf_path), v3d, faces.astype(np.int32))
        orig_idx = np.arange(len(v3d), dtype=np.int32)
        write_patch(str(patch_path), v3d, orig_idx)

        backend = get_backend("riga")
        ret = backend.flatten(
            patch_path=str(patch_path),
            surface_path=str(surf_path),
            output_path=str(out_path),
            preset="fast",
            verbose=True,
            snapshot_path=str(snap_path),
            snapshot_every=2,
        )
        assert os.fspath(ret) == str(out_path)
        assert ret.output_path == str(out_path)
        assert out_path.exists()
        log_path = tmp_path / "sub-test" / "surf" / "lh.autoflatten.flat.patch.3d.log"
        assert log_path.exists()
        assert snap_path.exists()

        flat_verts, flat_idx, _ = read_patch(str(out_path))
        flat_faces = extract_patch_faces(faces, flat_idx)
        assert np.allclose(flat_verts[:, 2], 0.0)
        assert count_flipped_triangles_np(flat_verts[:, :2], flat_faces) == 0

        parsed = parse_log_file(str(log_path))
        assert parsed.get("flipped") == 0
        assert "distance_error" in parsed and parsed["distance_error"] < 15.0
        assert parsed.get("subject") == "sub-test"
        assert parsed.get("hemisphere") == "lh"

        snaps = np.load(str(snap_path), allow_pickle=True)
        assert len(snaps["snapshots"]) >= 4


class TestRigaAdversarialFixes:
    """Adversarial regression tests for numerical, topological, and integration fixes."""

    def test_max_flipfree_step_cancellation_small_roots_and_scales(self):
        """Citardauq solver handles float64 cancellation, tiny roots, c0<=0, and extreme scales."""
        faces = np.array([[0, 1, 2]], dtype=np.int64)

        # Case 1: c0=1.0, c1=-2.0, c2=1e-17 -> true root 0.5 (old formula gave 2e17)
        uv1 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        step1 = np.array([[0.0, 0.0], [-2.0, 0.0], [0.0, -5e-18]], dtype=np.float64)
        a1 = max_flipfree_step(uv1, step1, faces)
        assert abs(a1 - 0.5) < 1e-12

        # Case 2: Sliver c0=1e-6, c1=-1.0, c2=-1e-12 -> true root ~1e-6 (old gave 1e30)
        uv2 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1e-6]], dtype=np.float64)
        step2 = np.array([[0.0, 0.0], [1e-12, 0.0], [0.0, -1.0]], dtype=np.float64)
        a2 = max_flipfree_step(uv2, step2, faces)
        assert abs(a2 - 1e-6) < 1e-15

        # Case 3: Small positive root 0 < r1 <= 1e-14 must NOT be skipped
        uv3 = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1e-16]], dtype=np.float64)
        step3 = np.array([[0.0, 0.0], [-0.5, 0.0], [0.0, -1.0]], dtype=np.float64)
        a3 = max_flipfree_step(uv3, step3, faces)
        assert 0.0 < a3 <= 2e-16

        # Case 4: Already inverted or degenerate triangle -> 0.0
        uv4 = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
        assert max_flipfree_step(uv4, step1, faces) == 0.0

        # Case 5: Extreme scale R=1e-5 and R=1e5 give identical alpha
        for scale in (1e-5, 1e5):
            a_scaled = max_flipfree_step(uv1 * scale, step1 * scale, faces)
            assert abs(a_scaled - 0.5) < 1e-12

    def test_fine_coupled_fg_and_sobolev_lbfgs_degenerate_guard(self):
        """fine_coupled_fg returns full (n_v, 2) grad on det_j<=1e-15 and L-BFGS exits cleanly."""
        import igl
        import scipy.sparse as sp

        from autoflatten.backend.riga.solver import (
            _build_positive_cot_laplacian,
            _degree_balanced_weights,
            _run_sobolev_lbfgs,
            build_exact_jacobian_laplacian_coo,
            fine_coupled_fg,
        )

        v3d, faces = _make_spherical_cap(radius=10.0, n_rings=4, max_theta=0.2)
        n_v = len(v3d)
        m00, m01, m11, areas = precompute_arap_frames(v3d, faces)
        r, c, v = build_exact_jacobian_laplacian_coo(faces, m00, m01, m11, areas)
        l_arap = sp.csc_matrix((v, (r, c)), shape=(n_v, n_v))
        l_pos = _build_positive_cot_laplacian(l_arap, n_v, 0.05)
        q_prec = (l_pos + sp.diags(np.ones(n_v) * 1e-3, format="csc")).tocsc()
        mq_s = igl.min_quad_with_fixed_data()
        igl.min_quad_with_fixed_precompute(
            q_prec, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq_s
        )

        uv_bad = v3d[:, :2].copy()
        uv_bad[faces[0, 1]] = uv_bad[faces[0, 0]]  # zero-area triangle (det_j == 0)
        eu = faces[:, 0].astype(np.int32)
        ev = faces[:, 1].astype(np.int32)
        ed = np.linalg.norm(v3d[eu] - v3d[ev], axis=1)
        ew = _degree_balanced_weights(eu, ev, ed, n_v, float(np.sum(areas)))
        buf = np.zeros((1, n_v, 2), dtype=np.float64)

        e_val, grad, terms = fine_coupled_fg(
            uv_bad,
            eu,
            ev,
            ed,
            ew,
            2.5,
            faces,
            m00,
            m01,
            m11,
            areas,
            0.08,
            0.22,
            0.04,
            buf,
            True,
        )
        assert np.isinf(e_val)
        assert grad.shape == (n_v, 2)
        assert terms.shape == (4,)

        uv_out, f_out = _run_sobolev_lbfgs(
            uv_bad,
            mq_s,
            q_prec,
            lambda u, wg: fine_coupled_fg(
                u,
                eu,
                ev,
                ed,
                ew,
                2.5,
                faces,
                m00,
                m01,
                m11,
                areas,
                0.08,
                0.22,
                0.04,
                buf,
                wg,
            ),
            faces,
            areas,
            float(np.sum(areas)),
            5,
            8,
        )
        assert uv_out.shape == (n_v, 2)
        assert np.isinf(f_out)

    def test_garanzha_deep_sliver_inversion_and_scale_invariance(self):
        """Garanzha untangler recovers 0 flips from d_min < -20 and is scale-invariant."""
        from autoflatten.backend.riga.solver import _min_normalized_det

        v3d, faces = _make_spherical_cap(radius=1.0, n_rings=6, max_theta=0.02)
        uv_rest = v3d[:, :2].copy()
        # Deliberately create a deep multi-ring foldover (d_min < -20)
        uv_folded_1 = uv_rest.copy()
        uv_folded_1[0] += np.array([0.15, 0.12])

        results = []
        for scale in (1e-4, 1e4):
            v_flat = np.column_stack([uv_rest * scale, np.zeros(len(uv_rest))])
            m00, m01, m11, areas = precompute_arap_frames(v_flat, faces)
            uv_f = uv_folded_1 * scale
            assert _min_normalized_det(uv_f, faces, areas) < -20.0
            assert count_flipped_triangles_np(uv_f, faces) > 0
            uv_u = untangle_garanzha_all(uv_f, faces, m00, m01, m11, areas)
            assert count_flipped_triangles_np(uv_u, faces) == 0
            results.append(uv_u / scale)

        assert _align_procrustes_rms(results[0], results[1]) < 1e-4

    def test_multiscale_scale_invariance(self):
        """Multiscale coarse-to-fine RIGA path is covariant across R=1e-3 and R=1e3."""
        v_base, f_base = _make_vnotch_obtuse_patch(n_rings=12)
        uvs = []
        for scale in (1e-3 / 50.0, 1e3 / 50.0):
            cfg = RigaConfig(
                coarse_target_faces=250,
                coarse_smacof_iters=35,
                coarse_polish_iters=12,
                stage3_iters=15,
                align_orientation=False,
                verbose=False,
            )
            fl = RigaFlattener(cfg)
            fl.vertices = (v_base * scale).copy()
            fl.fiducial_vertices = v_base * scale
            fl.faces = f_base
            uv = fl.run()
            assert count_flipped_triangles_np(uv, f_base) == 0
            uvs.append(uv / scale)
        assert _align_procrustes_rms(uvs[0], uvs[1]) < 1e-3

    def test_boundary_only_quad_collinear_tri_and_zero_edge_scale(self):
        """Handles outerplanar quad, collinear 3D triangle, and zero-length 3D edge cleanly."""
        # 1. 2-triangle quad (len(bnd) == n_v)
        v_quad = np.array(
            [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 1.5, 0.0], [0.0, 1.5, 0.0]],
            dtype=np.float64,
        )
        f_quad = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        fl = RigaFlattener(RigaConfig(verbose=False))
        fl.vertices = v_quad
        fl.fiducial_vertices = v_quad
        fl.faces = f_quad
        uv_q = fl.run()
        assert count_flipped_triangles_np(uv_q, f_quad) == 0
        assert np.all(np.isfinite(uv_q))

        # 2. Collinear 3D sliver inside a cap: no NaN/Inf stiffness blowup
        v_cap, f_cap = _make_spherical_cap(radius=10.0, n_rings=4, max_theta=0.4)
        v_sliv = v_cap.copy()
        v_sliv[0] = 0.5 * (v_sliv[1] + v_sliv[2])
        m00, m01, m11, _areas = precompute_arap_frames(v_sliv, f_cap)
        assert (
            np.all(np.isfinite(m00))
            and np.all(np.isfinite(m01))
            and np.all(np.isfinite(m11))
        )
        assert np.max(np.abs(m01)) <= 1e6

        # 3. _optimal_scale_grid ignores zero-length targets instead of returning 0.85
        from autoflatten.distance import _optimal_scale_grid

        d2 = np.array([1.0, 2.0, 3.0, 0.5])
        dg = np.array([1.0, 2.0, 3.0, 0.0])
        assert abs(_optimal_scale_grid(d2, dg) - 1.0) < 1e-9

    def test_decimate_pinched_fallback_and_load_data_errors(self, tmp_path):
        """Pinched decimation falls back cleanly; load_data & lifecycle enforce errors."""
        from unittest import mock

        from autoflatten.mesh import TopologyError

        fl_uninit = RigaFlattener(RigaConfig(verbose=False))
        with pytest.raises(RuntimeError, match="load_data"):
            fl_uninit.run()
        with pytest.raises(RuntimeError, match="load_data"):
            fl_uninit.save_result(np.zeros((3, 2)), str(tmp_path / "out.flat.patch.3d"))

        # Simulate pinched multi-component decimation returning 2 disconnected triangles
        v_base, f_base = _make_vnotch_obtuse_patch(n_rings=10)
        u_bad = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [10.0, 0.0, 0.0],
                [11.0, 0.0, 0.0],
                [10.0, 1.0, 0.0],
            ]
        )
        g_bad = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        idx_bad = np.arange(6, dtype=np.int32)
        with mock.patch("igl.decimate", return_value=(u_bad, g_bad, None, idx_bad)):
            res = RigaFlattener._decimate_coarse_disk(
                v_base, f_base, RigaConfig(verbose=False)
            )
            assert res is None  # clean fallback without raising TopologyError

        # Multi-loop topology raises TopologyError when strict_topology=True
        nib = pytest.importorskip("nibabel")
        v_cap, f_cap = _make_spherical_cap(radius=10.0, n_rings=5, max_theta=0.8)
        f_hole = f_cap[np.all(f_cap != 0, axis=1)]
        surf_p = tmp_path / "lh.fiducial"
        patch_p = tmp_path / "lh.patch.3d"
        nib.freesurfer.write_geometry(str(surf_p), v_cap, f_hole.astype(np.int32))
        write_patch(str(patch_p), v_cap, np.arange(len(v_cap), dtype=np.int32))
        fl_hole = RigaFlattener(RigaConfig(strict_topology=True, verbose=False))
        with pytest.raises(TopologyError):
            fl_hole.load_data(str(patch_p), str(surf_p))

    def test_n_jobs_threading_and_jax_free_execution(self, tmp_path):
        """RigaConfig.n_jobs works, configure_threading recovers, and RIGA runs without JAX."""
        import subprocess
        import sys

        from autoflatten.backend._threading import configure_threading

        configure_threading(1)
        configure_threading(-1)
        import numba

        assert numba.get_num_threads() >= 1

        v3d, faces = _make_spherical_cap(radius=10.0, n_rings=5, max_theta=0.6)
        fl = RigaFlattener(RigaConfig(n_jobs=1, verbose=False, record_history=True))
        fl.vertices = v3d
        fl.fiducial_vertices = v3d
        fl.faces = faces
        uv = fl.run()
        assert count_flipped_triangles_np(uv, faces) == 0
        assert len(fl.history) > 0

        # Subprocess test blocking jax completely
        code = (
            "import sys; sys.modules['jax'] = None; sys.modules['jaxlib'] = None; "
            "from autoflatten.backend import get_backend; "
            "be = get_backend('riga'); assert be.is_available(); "
            "import numpy as np; from autoflatten.backend.riga import RigaFlattener, RigaConfig; "
            "fl = RigaFlattener(RigaConfig(verbose=False)); "
            "v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]); "
            "f = np.array([[0,1,2]], dtype=np.int64); "
            "fl.vertices = v; fl.fiducial_vertices = v; fl.faces = f; "
            "uv = fl.run(); assert uv.shape == (3, 2)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, proc.stderr

    def test_multiscale_snapshots_render_and_plot_flatmap(self, tmp_path):
        """Multiscale RIGA emits initial-to-final aligned snapshots, renders frames, and plots."""
        import matplotlib

        matplotlib.use("Agg")
        nib = pytest.importorskip("nibabel")
        from autoflatten.animation import render_snapshot_frames
        from autoflatten.viz import plot_flatmap

        v_cut, f_cut = _make_vnotch_obtuse_patch(n_rings=12)
        surf_dir = tmp_path / "sub-ms" / "surf"
        surf_dir.mkdir(parents=True)
        surf_path = surf_dir / "lh.fiducial"
        patch_path = surf_dir / "lh.autoflatten.patch.3d"
        out_path = surf_dir / "lh.autoflatten.flat.patch.3d"
        snap_path = tmp_path / "ms_snaps.npz"

        nib.freesurfer.write_geometry(str(surf_path), v_cut, f_cut.astype(np.int32))
        write_patch(str(patch_path), v_cut, np.arange(len(v_cut), dtype=np.int32))

        backend = get_backend("riga")
        backend.flatten(
            patch_path=str(patch_path),
            surface_path=str(surf_path),
            output_path=str(out_path),
            verbose=True,
            snapshot_path=str(snap_path),
            snapshot_every=1,
            overrides={
                "coarse_target_faces": 250,
                "coarse_smacof_iters": 25,
                "coarse_polish_iters": 8,
                "stage3_iters": 10,
            },
        )
        snaps = np.load(str(snap_path), allow_pickle=True)
        import json

        meta = json.loads(str(snaps["metadata_json"]))
        phases = [m.get("phase") for m in meta]
        assert "initial" in phases
        assert "stage1a_coarse" in phases
        assert "stage3_polish" in phases
        assert phases[-1] == "final"

        # Verify initial-to-final alignment has no wild 180-deg spin at the end
        uv_arr = snaps["snapshots"]
        assert len(uv_arr) >= 10
        assert _align_procrustes_rms(uv_arr[-2], uv_arr[-1]) < 0.25 * float(
            np.std(uv_arr[-1])
        )

        # Render both curvature and distortion modes
        frames_curv = render_snapshot_frames(
            str(snap_path),
            output_dir=str(tmp_path / "frames_curv"),
            n_frames=8,
            hold_start=0.0,
            hold_phase_transition=0.0,
            hold_end=0.0,
            color_mode="curvature",
        )
        frames_dist = render_snapshot_frames(
            str(snap_path),
            output_dir=str(tmp_path / "frames_dist"),
            n_frames=8,
            hold_start=0.0,
            hold_phase_transition=0.0,
            hold_end=0.0,
            color_mode="distortion",
        )
        assert len(frames_curv) >= 6
        assert len(frames_dist) >= 6

        # Plot flatmap + parse log
        fig_path = tmp_path / "flatmap.png"
        plot_flatmap(
            flat_patch_path=str(out_path),
            base_surface_path=str(surf_path),
            output_path=str(fig_path),
            distance_method="fast",
        )
        assert fig_path.exists()

    def test_warm_start_load_arrays_and_cancellation(self):
        """Verify load_arrays, flip-free warm-start, fallback, and cancellation."""
        from autoflatten.backend.riga import RigaCancelledError

        v, f = _make_spherical_cap(radius=25.0, n_rings=10, max_theta=1.1)
        cfg = RigaConfig(
            coarse_target_faces=5000,
            coarse_smacof_iters=30,
            stage3_iters=12,
            fine_k_ring=3,
            verbose=False,
        )
        rf = RigaFlattener(cfg)
        rf.load_arrays(v, f)
        uv_cold = rf.run()
        assert count_flipped_triangles_np(uv_cold, f) == 0
        assert rf.used_warm_start is False
        assert rf.last_kring is not None

        # Warm-start from valid 0-flip UV bypasses Tutte/SMACOF and stays 0-flip
        rf_warm = RigaFlattener(cfg)
        rf_warm.load_arrays(v, f)
        uv_warm = rf_warm.run(uv_init=uv_cold)
        assert rf_warm.used_warm_start is True
        assert count_flipped_triangles_np(uv_warm, f) == 0

        # Warm-start with NaN / invalid UV cleanly falls back to cold start
        bad_init = np.full_like(uv_cold, np.nan)
        rf_fb = RigaFlattener(cfg)
        rf_fb.load_arrays(v, f)
        uv_fb = rf_fb.run(uv_init=bad_init)
        assert rf_fb.used_warm_start is False
        assert count_flipped_triangles_np(uv_fb, f) == 0

        # Immediate cancellation raises RigaCancelledError
        rf_cancel = RigaFlattener(cfg)
        rf_cancel.load_arrays(v, f)
        with pytest.raises(RigaCancelledError):
            rf_cancel.run(should_cancel=lambda: True)

        # Mid-run cancellation after first snapshot raises RigaCancelledError
        seen = []

        def _snap(uv, metadata=None):
            seen.append(metadata)

        rf_mid = RigaFlattener(cfg)
        rf_mid.load_arrays(v, f)
        with pytest.raises(RigaCancelledError):
            rf_mid.run(
                snapshot_callback=_snap,
                should_cancel=lambda: len(seen) >= 2,
            )
        assert len(seen) >= 2

    def test_lbfgs_memory_zero_validation_and_coincident_vertex(self):
        """lbfgs_memory=0 runs cleanly, fine_k_ring<1 raises ValueError, zero-len target safe."""
        with pytest.raises(ValueError, match="fine_k_ring"):
            RigaConfig(fine_k_ring=0)
        with pytest.raises(ValueError, match="lbfgs_memory"):
            RigaConfig(lbfgs_memory=-1)

        v, f = _make_spherical_cap(radius=10.0, n_rings=4, max_theta=0.5)
        rf = RigaFlattener(RigaConfig(lbfgs_memory=0, stage3_iters=4, verbose=False))
        rf.load_arrays(v, f)
        uv = rf.run()
        assert np.all(np.isfinite(uv))
        assert count_flipped_triangles_np(uv, f) == 0

        # Coincident vertices sharing edge still produce finite energy in stage 3
        v_dup = v.copy()
        v_dup[1] = v_dup[0]
        rf_dup = RigaFlattener(
            RigaConfig(coarse_target_faces=100, stage3_iters=3, verbose=False)
        )
        rf_dup.load_arrays(v_dup, f)
        uv_dup = rf_dup.run()
        assert np.all(np.isfinite(uv_dup))


class TestRigaIssue90StallFixes:
    """Regression tests for Issue #90 Stage 2 untangling and Stage 3 step-capping fixes."""

    def test_untangle_shallow_deadzone_micro_triangles_and_positive_margin(self):
        """Untangler clears shallow (-5e-4 < det < 0) micro-triangle inversions and lifts slivers."""
        from autoflatten.backend.riga.solver import _min_normalized_det

        v3d, faces = _make_spherical_cap(radius=10.0, n_rings=9, max_theta=0.02)
        uv_rest = v3d[:, :2].copy()
        # Create a 1e-3-edge micro-triangle pocket around vertex 0 (3D area ~1e-6 of mean)
        ring1 = np.unique(faces[np.any(faces == 0, axis=1)])
        nbr = int(ring1[ring1 != 0][0])
        uv_rest[0] = uv_rest[nbr] + np.array([1e-3, 0.0])
        v_flat = np.column_stack([uv_rest, np.zeros(len(uv_rest))])
        m00, m01, m11, areas = precompute_arap_frames(v_flat, faces)

        uv_bad = uv_rest.copy()
        # Flip micro-vertex shallowly across the opposite edge of an incident face
        inc_0 = np.flatnonzero(np.any(faces == 0, axis=1))
        f_micro = faces[inc_0[0]]
        others = [int(v) for v in f_micro if int(v) != 0]
        mid = 0.5 * (uv_rest[others[0]] + uv_rest[others[1]])
        # Push slightly past midpoint so det_J is shallowly negative (-1e-3 .. -1e-4)
        uv_bad[0] = mid + 1.0005 * (mid - uv_rest[0])
        if count_flipped_triangles_np(uv_bad, faces) == 0:
            uv_bad[0] = mid - 1.0005 * (uv_rest[0] - mid)

        # Also create a separate non-flipped sliver (0 < det_J ~ 4e-4) at a distant interior vertex
        far_v = 65
        inc_far = np.flatnonzero(np.any(faces == far_v, axis=1))
        f_far = faces[inc_far[0]]
        far_others = [int(v) for v in f_far if int(v) != far_v]
        far_mid = 0.5 * (uv_rest[far_others[0]] + uv_rest[far_others[1]])
        uv_bad[far_v] = far_mid + 0.0005 * (uv_rest[far_v] - far_mid)

        assert count_flipped_triangles_np(uv_bad, faces) >= 1
        assert _min_normalized_det(uv_bad, faces, areas) < 0.0

        uv_clean = untangle_garanzha_all(
            uv_bad, faces, m00, m01, m11, areas, min_det_margin=0.03
        )
        assert count_flipped_triangles_np(uv_clean, faces) == 0
        assert _min_normalized_det(uv_clean, faces, areas) >= 0.02

    def test_local_velocity_smoothing_unfreezes_sliver_with_bulk_translation(self):
        """Local Jacobi velocity smoothing is translation-invariant and escapes sliver step-capping."""
        import igl
        import scipy.sparse as sp

        from autoflatten.backend.riga.solver import (
            _build_positive_cot_laplacian,
            _run_sobolev_lbfgs,
            build_exact_jacobian_laplacian_coo,
            sparse_local_velocity_smooth,
        )

        v3d, faces = _make_spherical_cap(radius=20.0, n_rings=10, max_theta=0.6)
        n_v = len(v3d)
        m00, m01, m11, areas = precompute_arap_frames(v3d, faces)
        orig_area = float(np.sum(areas))
        m_v = np.bincount(
            faces.ravel(), weights=np.repeat(areas / 3.0, 3), minlength=n_v
        )
        r, c, v = build_exact_jacobian_laplacian_coo(faces, m00, m01, m11, areas)
        l_arap = sp.csc_matrix((v, (r, c)), shape=(n_v, n_v))
        l_pos = _build_positive_cot_laplacian(l_arap, n_v, 0.05)
        q_prec = (l_pos + sp.diags((0.4 / orig_area) * m_v, format="csc")).tocsc()
        mq_s = igl.min_quad_with_fixed_data()
        igl.min_quad_with_fixed_precompute(
            q_prec, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq_s
        )

        # 1. Exact translation invariance of sparse_local_velocity_smooth
        q_csr = q_prec.tocsr()
        q_nodiag = (q_csr - sp.diags(q_csr.diagonal())).tocsr()
        q_nodiag.eliminate_zeros()
        indptr = q_nodiag.indptr.astype(np.int32)
        indices = q_nodiag.indices.astype(np.int32)

        uv_flat = v3d[:, :2].copy()
        rng = np.random.default_rng(42)
        vel = 0.02 * rng.standard_normal(uv_flat.shape)
        vel[faces[0, 0]] += np.array([3.5, -2.5])
        shift = np.array([50.0, -30.0])
        vel_shifted = vel + shift
        seed = np.array([0], dtype=np.int32)
        sparse_local_velocity_smooth(uv_flat, vel, faces, seed, indptr, indices)
        sparse_local_velocity_smooth(uv_flat, vel_shifted, faces, seed, indptr, indices)
        assert np.allclose(vel_shifted, vel + shift, atol=1e-12)

        # 2. Unfreezing a sliver-capped Sobolev L-BFGS solve blocked by one hinge triangle
        uv_rest = v3d[:, :2].copy()
        uv_init = uv_rest * 0.6
        f0 = faces[0]
        a, b, c_v = int(f0[0]), int(f0[1]), int(f0[2])
        mid_init = 0.5 * (uv_init[a] + uv_init[b])
        uv_init[c_v] = mid_init + 1e-4 * (uv_init[c_v] - mid_init)
        assert count_flipped_triangles_np(uv_init, faces) == 0

        uv_tgt = uv_rest.copy()
        mid_tgt = 0.5 * (uv_tgt[a] + uv_tgt[b])
        uv_tgt[c_v] = mid_tgt - 0.25 * (uv_rest[c_v] - mid_tgt)

        def _quad_fg(u, wg):
            if count_flipped_triangles_np(u, faces) > 0:
                return np.inf, np.zeros_like(u), np.full(4, np.inf)
            diff = u - uv_tgt
            qd = q_prec.dot(diff)
            val = 0.5 * float(np.sum(diff * qd))
            grad = qd if wg else np.zeros((1, 2))
            return val, grad, np.array([val, 0.0, 0.0, 0.0])

        stats_off: dict = {}
        uv_off, f_off = _run_sobolev_lbfgs(
            uv_init.copy(),
            mq_s,
            q_prec,
            _quad_fg,
            faces,
            areas,
            orig_area,
            n_iters=15,
            lbfgs_mem=8,
            enable_local_step_smoothing=False,
            stats_out=stats_off,
        )
        stats_on: dict = {}
        uv_on, f_on = _run_sobolev_lbfgs(
            uv_init.copy(),
            mq_s,
            q_prec,
            _quad_fg,
            faces,
            areas,
            orig_area,
            n_iters=15,
            lbfgs_mem=8,
            enable_local_step_smoothing=True,
            stats_out=stats_on,
        )
        assert count_flipped_triangles_np(uv_off, faces) == 0
        assert count_flipped_triangles_np(uv_on, faces) == 0
        assert stats_off["stalled"] is True
        assert stats_on["stalled"] is False
        assert stats_on["local_smoothed_iters"] >= 1
        assert stats_on["step_sum"] > 100.0 * stats_off["step_sum"]
        assert f_on < 0.01 * f_off

    def test_stage3_stall_warning_and_solver_metrics(self, tmp_path):
        """Stalled Stage 3 emits RuntimeWarning and healthy runs populate solver_metrics."""
        from unittest import mock

        nib = pytest.importorskip("nibabel")
        v3d, faces = _make_spherical_cap(radius=20.0, n_rings=6, max_theta=0.7)

        def _fake_stalled(uv, *args, stats_out=None, **kwargs):
            if stats_out is not None:
                stats_out.update(
                    {
                        "iters_run": 30,
                        "step_sum": 1e-4,
                        "median_step": 1e-5,
                        "flip_capped_iters": 30,
                        "local_smoothed_iters": 0,
                        "converged_tol": False,
                        "nonfinite_abort": False,
                        "stalled": True,
                    }
                )
            return uv, 100.0

        fl = RigaFlattener(RigaConfig(verbose=False))
        fl.load_arrays(v3d, faces)
        with (
            mock.patch(
                "autoflatten.backend.riga.solver._run_sobolev_lbfgs",
                side_effect=_fake_stalled,
            ),
            pytest.warns(RuntimeWarning, match="Stage 3"),
        ):
            fl.run()
        assert fl.last_stage3_stalled is True
        assert fl.last_stage3_stats["flip_capped_iters"] == 30

        surf_dir = tmp_path / "sub-s3" / "surf"
        surf_dir.mkdir(parents=True)
        surf_path = surf_dir / "lh.fiducial"
        patch_path = surf_dir / "lh.autoflatten.patch.3d"
        out_path = surf_dir / "lh.autoflatten.flat.patch.3d"
        nib.freesurfer.write_geometry(str(surf_path), v3d, faces.astype(np.int32))
        write_patch(str(patch_path), v3d, np.arange(len(v3d), dtype=np.int32))

        ret = get_backend("riga").flatten(
            patch_path=str(patch_path),
            surface_path=str(surf_path),
            output_path=str(out_path),
            preset="fast",
            verbose=False,
        )
        assert ret.metrics["stage3_stalled"] is False
        assert ret.metrics["stage3_step_sum"] > 0.0

    def test_riga_config_issue90_options(self):
        """RigaConfig validates untangle_min_det_margin and supports string overrides."""
        with pytest.raises(ValueError, match="untangle_min_det_margin"):
            RigaConfig(untangle_min_det_margin=-0.01)

        cfg = RigaConfig().with_overrides(
            ["untangle_min_det_margin=0.05", "stage3_local_step_smoothing=false"]
        )
        assert cfg.untangle_min_det_margin == pytest.approx(0.05)
        assert cfg.stage3_local_step_smoothing is False

    def test_local_velocity_smoothing_keeps_updates_inside_roi(self):
        """Local smoothing only changes ROI vertices, even with a rough velocity field."""
        import scipy.sparse as sp

        from autoflatten.backend.riga.solver import sparse_local_velocity_smooth

        v3d, faces = _make_spherical_cap(radius=20.0, n_rings=12, max_theta=0.6)
        uv = v3d[:, :2].copy()
        n_v = len(uv)
        rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
        cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
        adj = sp.coo_matrix(
            (np.ones(len(rows)), (rows, cols)), shape=(n_v, n_v)
        ).tocsr()
        adj = ((adj + adj.T) > 0).astype(np.int8).tocsr()
        indptr = adj.indptr.astype(np.int32)
        indices = adj.indices.astype(np.int32)

        expand_rings = 1
        seed = np.array([0], dtype=np.int32)
        roi = np.zeros(n_v, dtype=bool)
        roi[faces[0]] = True
        for _ in range(expand_rings):
            roi = roi | (adj.dot(roi.astype(np.int32)) > 0)

        vel = np.random.default_rng(0).standard_normal(uv.shape)
        vel_before = vel.copy()
        sparse_local_velocity_smooth(
            uv, vel, faces, seed, indptr, indices, expand_rings=expand_rings
        )
        assert np.any(vel[roi] != vel_before[roi])
        np.testing.assert_array_equal(vel[~roi], vel_before[~roi])

    def test_stage3_failed_line_search_with_loose_flip_bound_is_not_stall(self):
        """A line search that fails far from the flip bound is convergence, not a stall."""
        import igl
        import scipy.sparse as sp

        from autoflatten.backend.riga.solver import _run_sobolev_lbfgs

        v3d, faces = _make_spherical_cap(radius=20.0, n_rings=6, max_theta=0.6)
        n_v = len(v3d)
        _, _, _, areas = precompute_arap_frames(v3d, faces)
        orig_area = float(np.sum(areas))
        q_prec = sp.identity(n_v, format="csc")
        mq_s = igl.min_quad_with_fixed_data()
        igl.min_quad_with_fixed_precompute(
            q_prec, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq_s
        )
        grad_noise = 1e-3 * np.random.default_rng(1).standard_normal((n_v, 2))
        grad_noise -= grad_noise.mean(axis=0, keepdims=True)

        def _flat_fg(u, wg):
            # Energy at a numerical minimum: f cannot decrease, the gradient is noise.
            return 1.0, (grad_noise if wg else np.zeros((1, 2))), np.zeros(4)

        stats: dict = {}
        uv0 = v3d[:, :2].copy()
        uv_out, _ = _run_sobolev_lbfgs(
            uv0.copy(),
            mq_s,
            q_prec,
            _flat_fg,
            faces,
            areas,
            orig_area,
            n_iters=20,
            lbfgs_mem=8,
            stats_out=stats,
        )
        np.testing.assert_array_equal(uv_out, uv0)
        assert stats["iters_run"] == 0
        assert stats["stalled"] is False
        assert stats["exit_reason"] == "line_search"


class TestRigaModularStructure:
    """Tests for RIGA submodules, exports, docstrings, and core primitives."""

    def test_submodule_direct_imports_and_all_exports(self):
        """Submodules expose expected APIs, __all__ exports, and solver re-exports."""
        from autoflatten.backend.riga import (
            _energies,
            _geodesic,
            _geometry,
            _optimizers,
            _untangle,
            solver,
        )

        expected_exports = {
            _geodesic: {
                "KRingSprings",
                "build_edge_graph_csr",
                "build_kring_fast",
                "compute_degree_balanced_weights",
                "exact_fine_dijkstra_for_coarse_pairs",
            },
            _geometry: {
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
            },
            _energies: {
                "compute_arap_rhs_parallel",
                "fine_coupled_fg",
                "garanzha_subpatch_fg",
                "smacof_coarse_rhs",
            },
            _untangle: {"untangle_garanzha_all"},
            _optimizers: {
                "anderson_extrapolate",
                "max_flipfree_step",
                "per_face_flipfree_steps",
                "run_smacof_loop",
                "run_sobolev_lbfgs",
                "sparse_local_velocity_smooth",
            },
        }
        for mod, expected in expected_exports.items():
            exported = set(mod.__all__)
            assert expected <= exported
            for sym in exported:
                assert hasattr(mod, sym)

        for sym in (
            "RigaCancelledError",
            "RigaConfig",
            "RigaFlattener",
            "warmup_riga_numba",
            "align_to_freesurfer_orientation_ccw",
            "count_flipped_triangles_np",
            "build_kring_fast",
            "exact_fine_dijkstra_for_coarse_pairs",
            "precompute_arap_frames",
            "build_exact_jacobian_laplacian_coo",
            "smacof_coarse_rhs",
            "compute_arap_rhs_parallel",
            "garanzha_subpatch_fg",
            "per_face_flipfree_steps",
            "max_flipfree_step",
            "sparse_local_velocity_smooth",
            "fine_coupled_fg",
            "untangle_garanzha_all",
            "_min_normalized_det",
            "_anderson_extrapolate",
            "_build_positive_cot_laplacian",
            "_build_edge_graph_csr",
            "_degree_balanced_weights",
            "_map_boundary_to_circle",
            "_tutte_init_positive_cot",
            "_run_smacof_loop",
            "_run_sobolev_lbfgs",
            "_trivial_single_triangle_uv",
        ):
            assert hasattr(solver, sym)

    def test_numpy_docstrings_present(self):
        """Public classes and core functions include NumPy-style docstrings."""
        import inspect

        from autoflatten.backend.riga import (
            RigaBackend,
            RigaConfig,
            RigaFlattener,
            _energies,
            _geodesic,
            _geometry,
            _optimizers,
            _untangle,
        )

        class_targets = [
            (RigaConfig, ("Parameters",)),
            (RigaBackend, ("Attributes",)),
            (RigaFlattener, ("Parameters", "Attributes")),
            (_geodesic.KRingSprings, ("Attributes",)),
            (_geometry.TriangleRestFrames, ("Attributes",)),
        ]
        for obj, sections in class_targets:
            doc = inspect.getdoc(obj) or ""
            for sec in sections:
                assert sec in doc, f"Missing {sec!r} in docstring of {obj}"

        func_targets = [
            (RigaBackend.flatten_mesh, ("Parameters", "Returns")),
            (RigaFlattener.load_arrays, ("Parameters",)),
            (RigaFlattener.load_data, ("Parameters",)),
            (RigaFlattener.run, ("Parameters", "Returns")),
            (RigaFlattener.save_result, ("Parameters",)),
            (_geodesic.build_kring_fast, ("Parameters", "Returns")),
            (
                _geodesic.exact_fine_dijkstra_for_coarse_pairs,
                ("Parameters", "Returns"),
            ),
            (_geodesic.build_edge_graph_csr, ("Parameters", "Returns")),
            (_geodesic.compute_degree_balanced_weights, ("Parameters", "Returns")),
            (_geometry.precompute_arap_frames, ("Parameters", "Returns")),
            (_geometry.compute_rest_frames, ("Parameters", "Returns")),
            (_geometry.build_exact_jacobian_laplacian_coo, ("Parameters", "Returns")),
            (_geometry.assemble_arap_laplacian, ("Parameters", "Returns")),
            (_geometry.build_positive_cot_laplacian, ("Parameters", "Returns")),
            (_geometry.signed_triangle_areas_2d, ("Parameters", "Returns")),
            (_geometry.min_normalized_jacobian_det, ("Parameters", "Returns")),
            (_geometry.map_boundary_to_unit_circle, ("Parameters", "Returns")),
            (_geometry.compute_tutte_embedding, ("Parameters", "Returns")),
            (_geometry.trivial_single_triangle_uv, ("Parameters", "Returns")),
            (_energies.smacof_coarse_rhs, ("Parameters", "Returns")),
            (_energies.compute_arap_rhs_parallel, ("Parameters", "Returns")),
            (_energies.garanzha_subpatch_fg, ("Parameters", "Returns")),
            (_energies.fine_coupled_fg, ("Parameters", "Returns")),
            (_untangle.untangle_garanzha_all, ("Parameters", "Returns")),
            (_optimizers.per_face_flipfree_steps, ("Parameters", "Returns")),
            (_optimizers.max_flipfree_step, ("Parameters", "Returns")),
            (_optimizers.sparse_local_velocity_smooth, ("Parameters",)),
            (_optimizers.anderson_extrapolate, ("Parameters", "Returns")),
            (_optimizers.run_smacof_loop, ("Parameters", "Returns")),
            (_optimizers.run_sobolev_lbfgs, ("Parameters", "Returns")),
        ]
        for obj, sections in func_targets:
            doc = inspect.getdoc(obj) or ""
            for sec in sections:
                assert sec in doc, f"Missing {sec!r} in docstring of {obj}"

    def test_kring_springs_and_geodesic_graph(self):
        """KRingSprings stores immutable degree-balanced area-scaled k-ring pairs."""
        from dataclasses import FrozenInstanceError

        from autoflatten.backend.riga._geodesic import (
            KRingSprings,
            build_edge_graph_csr,
            build_kring_fast,
            compute_degree_balanced_weights,
        )
        from autoflatten.mesh import compute_3d_surface_area_np

        v3d, faces = _make_spherical_cap(radius=10.0, n_rings=4, max_theta=0.6)
        orig_area = compute_3d_surface_area_np(v3d, faces)
        graph = build_edge_graph_csr(v3d, faces)
        src, dst, dists = build_kring_fast(
            graph.indptr.astype(np.int32),
            graph.indices.astype(np.int32),
            graph.data,
            k_hops=3,
            distance_correction=1.078,
            n_threads=1,
        )
        weights = compute_degree_balanced_weights(
            src, dst, dists, len(v3d), orig_area, scale_mult=2.5
        )
        springs = KRingSprings(src=src, dst=dst, target_dist=dists, weights=weights)

        assert len(springs.src) > 0
        assert np.all(springs.src < springs.dst)
        assert np.all(springs.target_dist > 0.0)
        assert float(np.sum(springs.weights * springs.target_dist**2)) == pytest.approx(
            2.5 * orig_area
        )
        with pytest.raises(FrozenInstanceError):
            springs.weights = weights  # type: ignore[misc]

    def test_triangle_rest_frames_and_signed_areas(self):
        """compute_rest_frames and signed_triangle_areas_2d satisfy exact identities."""
        from dataclasses import FrozenInstanceError

        from autoflatten.backend.riga._geometry import (
            TriangleRestFrames,
            compute_rest_frames,
            signed_triangle_areas_2d,
        )

        # 3D rotated right triangle with legs 3 and 4 -> area = 6.0
        v3d = np.array(
            [
                [1.0, 2.0, -1.0],
                [4.0, 2.0, -1.0],
                [1.0, 2.0 + 4.0 * 0.6, -1.0 + 4.0 * 0.8],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        frames = compute_rest_frames(v3d, faces)
        assert isinstance(frames, TriangleRestFrames)
        assert frames.areas[0] == pytest.approx(6.0)
        assert frames.m00[0] == pytest.approx(1.0 / 3.0)
        assert frames.m01[0] == pytest.approx(0.0, abs=1e-12)
        assert frames.m11[0] == pytest.approx(1.0 / 4.0)
        assert frames.m00[0] * frames.m11[0] == pytest.approx(
            1.0 / (2.0 * frames.areas[0])
        )
        with pytest.raises(FrozenInstanceError):
            frames.areas = frames.areas  # type: ignore[misc]

        # signed_triangle_areas_2d: CCW (+), CW (-), collinear (0), and empty faces
        uv = np.array(
            [[0.0, 0.0], [3.0, 0.0], [0.0, 4.0], [6.0, 0.0]], dtype=np.float64
        )
        test_faces = np.array([[0, 1, 2], [0, 2, 1], [0, 1, 3]], dtype=np.int64)
        signed = signed_triangle_areas_2d(uv, test_faces)
        np.testing.assert_allclose(signed, [6.0, -6.0, 0.0], atol=1e-14)
        assert len(signed_triangle_areas_2d(uv, np.empty((0, 3), dtype=np.int64))) == 0

    def test_anderson_extrapolate_linear_fixed_point(self):
        """anderson_extrapolate solves linear fixed points and guards edge cases."""
        from autoflatten.backend.riga._optimizers import anderson_extrapolate

        # Insufficient or zero-residual histories return None cleanly
        g0 = np.array([1.0, 2.0, 3.0, 4.0])
        f0 = np.array([0.1, -0.2, 0.3, -0.4])
        assert anderson_extrapolate([g0], [f0], 2) is None
        assert anderson_extrapolate([g0, g0], [np.zeros(4), np.zeros(4)], 2) is None

        # Linear contraction G(u) = 0.5 * u + b_vec -> fixed point u* = 2 * b_vec
        b_vec = np.array([[1.5, -0.5], [2.5, 3.5]], dtype=np.float64)
        u_star = 2.0 * b_vec
        u0 = np.array([[0.0, 0.0], [1.0, -1.0]], dtype=np.float64)
        u1 = 0.5 * u0 + b_vec
        u2 = 0.5 * u1 + b_vec
        g_hist = [u1.ravel(), u2.ravel()]
        f_hist = [(u1 - u0).ravel(), (u2 - u1).ravel()]

        acc = anderson_extrapolate(g_hist, f_hist, 2, center=False)
        assert acc is not None
        np.testing.assert_allclose(acc, u_star, atol=1e-9)

        acc_centered = anderson_extrapolate(g_hist, f_hist, 2, center=True)
        assert acc_centered is not None
        np.testing.assert_allclose(acc_centered.mean(axis=0), [0.0, 0.0], atol=1e-12)

    def test_lazy_fine_context_without_load_arrays(self):
        """Direct attribute assignment lazily populates orig_area and boundary_loop."""
        v3d, faces = _make_spherical_cap(radius=5.0, n_rings=4, max_theta=0.5)
        fl = RigaFlattener(RigaConfig(verbose=False))
        fl.vertices = v3d.copy()
        fl.fiducial_vertices = v3d
        fl.faces = faces

        fine = fl._build_fine_mesh_context()
        assert fine.orig_area > 0.0
        assert len(fine.boundary_loop) >= 3
        assert fine.n_vertices == len(v3d)
