"""Unit and integration tests for the RIGA flattening solver."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from autoflatten.backends import get_backend
from autoflatten.flatten.riga import (
    RigaConfig,
    RigaFlattener,
    align_to_freesurfer_orientation_ccw,
    count_flipped_triangles_np,
    max_flipfree_step,
    precompute_arap_frames,
    untangle_garanzha_all,
)
from autoflatten.freesurfer import extract_patch_faces, read_patch, write_patch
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

        from autoflatten.flatten.energy import compute_3d_surface_area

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
            verbose=True,
            fast=True,
            snapshot_path=str(snap_path),
            snapshot_every=2,
        )
        assert ret == str(out_path)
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
