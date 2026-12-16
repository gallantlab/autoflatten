"""Tests for autoflatten.report interactive HTML QC report generation."""

from __future__ import annotations

import base64
import json
import os
import re
import struct
import zlib
from unittest.mock import patch

import nibabel.freesurfer.io as fsio
import numpy as np
import pytest

from autoflatten.io import write_patch
from autoflatten.report import (
    _compute_boundary_self_intersections,
    _compute_jacobian_and_angle_metrics,
    align_uv_to_lateral_view,
    build_hemisphere_report_data,
    compute_surface_curvature,
    create_report,
    evaluate_qc_checks,
    find_flatten_log,
    generate_html_report,
    load_or_compute_curvature,
    parse_flatten_log,
    parse_projection_log,
)


def _make_grid_mesh(nx: int = 12, ny: int = 12, scale: float = 10.0):
    """Create a regular planar triangular grid mesh with CCW faces."""
    xs = np.linspace(0.0, scale, nx)
    ys = np.linspace(0.0, scale, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    verts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(nx * ny)])
    faces = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v00 = i * ny + j
            v10 = (i + 1) * ny + j
            v01 = i * ny + (j + 1)
            v11 = (i + 1) * ny + (j + 1)
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])
    return verts.astype(np.float64), np.asarray(faces, dtype=np.int32)


def _make_hemisphere_sphere(n_lat: int = 24, n_lon: int = 48, radius: float = 70.0):
    """Create a closed UV-sphere mesh resembling an inflated cortical hemisphere."""
    verts = [[0.0, 0.0, radius]]
    for i in range(1, n_lat):
        phi = np.pi * i / n_lat
        for j in range(n_lon):
            theta = 2.0 * np.pi * j / n_lon
            verts.append(
                [
                    radius * np.sin(phi) * np.cos(theta),
                    radius * np.sin(phi) * np.sin(theta),
                    radius * np.cos(phi),
                ]
            )
    verts.append([0.0, 0.0, -radius])
    verts = np.asarray(verts, dtype=np.float64)

    faces = []
    # North pole cap
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + jn])
    # Middle bands
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            faces.append([r0 + j, r1 + j, r1 + jn])
            faces.append([r0 + j, r1 + jn, r0 + jn])
    # South pole cap
    south = len(verts) - 1
    r_last = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        faces.append([south, r_last + jn, r_last + j])

    return verts, np.asarray(faces, dtype=np.int32)


def _write_curv(path, values):
    """Write a FreeSurfer binary curvature file."""
    vals = np.asarray(values, dtype=np.float32)
    with open(path, "wb") as f:
        f.write(b"\xff\xff\xff")
        f.write(struct.pack(">iii", len(vals), 0, 1))
        for v in vals:
            f.write(struct.pack(">f", float(v)))


def _create_mock_subject(tmp_path, hemis=("lh",), backend="pyflatten", add_flips=False):
    """Create a realistic mock FreeSurfer subject with surfaces, patches, flatmaps, and logs."""
    subject_dir = tmp_path / "sub-01"
    surf_dir = subject_dir / "surf"
    surf_dir.mkdir(parents=True, exist_ok=True)

    verts, faces = _make_hemisphere_sphere(n_lat=20, n_lon=36, radius=60.0)
    # Remove a polar cap + slit to form a topological disk patch
    keep_mask = verts[:, 0] < 35.0
    orig_indices = np.flatnonzero(keep_mask).astype(np.int32)
    # Keep only vertices participating in at least one kept face
    kept_face_mask = np.all(keep_mask[faces], axis=1)
    kept_faces_full = faces[kept_face_mask]
    orig_indices = np.unique(kept_faces_full).astype(np.int32)

    # Smooth stereographic-like 2D projection from +X pole (flip-free on sphere cap)
    v_patch = verts[orig_indices]
    denom = np.maximum(15.0, 90.0 - v_patch[:, 0])
    uv = np.column_stack(
        [
            85.0 * v_patch[:, 1] / denom,
            85.0 * v_patch[:, 2] / denom,
        ]
    )
    # Ensure positive orientation for the bulk of triangles
    inv_map = np.full(len(verts), -1, dtype=np.int64)
    inv_map[orig_indices] = np.arange(len(orig_indices))
    pf = inv_map[kept_faces_full]
    v0, v1, v2 = uv[pf[:, 0]], uv[pf[:, 1]], uv[pf[:, 2]]
    areas = 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )
    if np.sum(areas < 0) > np.sum(areas > 0):
        uv[:, 0] = -uv[:, 0]

    if add_flips and len(pf) > 5:
        # Perturb one interior vertex far across an adjacent edge to induce flips
        interior_v = int(pf[len(pf) // 2, 0])
        uv[interior_v] += np.array([25.0, 25.0])

    curv = np.sin(verts[:, 1] * 0.15) * np.cos(verts[:, 2] * 0.15)
    flat_3d = np.column_stack([uv, np.zeros(len(uv))])

    paths = {}
    for hemi in hemis:
        fsio.write_geometry(str(surf_dir / f"{hemi}.inflated"), verts, faces)
        fsio.write_geometry(str(surf_dir / f"{hemi}.fiducial"), verts, faces)
        _write_curv(surf_dir / f"{hemi}.curv", curv)

        patch_path = surf_dir / f"{hemi}.autoflatten.patch.3d"
        flat_path = surf_dir / f"{hemi}.autoflatten.flat.patch.3d"
        write_patch(str(patch_path), v_patch, orig_indices)
        write_patch(str(flat_path), flat_3d, orig_indices)

        # Write matching log file
        if backend == "pyflatten":
            log_text = (
                "Running pyflatten backend\n"
                f"  Input patch: {patch_path}\n"
                f"  Base surface: {surf_dir / f'{hemi}.fiducial'}\n"
                f"  Output: {flat_path}\n"
                "  K-ring: 7, neighbors/ring: 12\n"
                "  Init method: tutte\n"
                "      1   64 1000.0 10.0 1.0e-01 1.0e+00      4   24.5%\n"
                "     50   16  400.0  2.0 2.0e-02 5.0e-01      0   13.2%\n"
                "    100    4  250.0  0.5 5.0e-03 2.0e-01      0   10.8%\n"
                "Distance-optimal output scale: x1.0120\n"
                "FINAL RESULT\n"
                "Flipped triangles: 0 -> 0\n"
                "Mean % distance error: 10.80%\n"
                "Total elapsed time: 1m 24.5s\n"
            )
            (surf_dir / f"{hemi}.autoflatten.flat.patch.3d.log").write_text(log_text)
        elif backend == "riga":
            log_text = (
                "Running riga backend\n"
                f"  Input patch: {patch_path}\n"
                f"  Base surface: {surf_dir / f'{hemi}.fiducial'}\n"
                f"  Output: {flat_path}\n"
                "  Preset: default (coarse_faces=3500, fine_k_ring=4, stage3_iters=30)\n"
                "FINAL RESULT\n"
                "Flipped triangles: 0 -> 0\n"
                "Mean % distance error: 9.45%\n"
                "Total elapsed time: 28.40s\n"
            )
            (surf_dir / f"{hemi}.autoflatten.flat.patch.3d.log").write_text(log_text)
        elif backend == "freesurfer":
            log_text = (
                "mris_flatten -seed 0 -distances 15 80 lh.autoflatten.patch.3d\n"
                "reading patch lh.autoflatten.patch.3d...\n"
            )
            (surf_dir / f"{hemi}.autoflatten.flat.patch.log").write_text(log_text)

        proj_log = (
            "Autoflatten Projection Log\n"
            "Template file: /pkg/fsaverage_cuts_template.json\n"
            "Continuity Fixing\n"
            "-----------------\n"
            "  mwall: 8120 vertices (no changes)\n"
            "  calcarine: 310 -> 318 vertices (added 8)\n"
            "  temporal: 205 vertices (no changes)\n"
            "Geodesic Refinement\n"
            "-------------------\n"
            "Skipped (continuity-only is the default; use --refine-geodesic to enable)\n"
            "Hole Filling\n"
            "------------\n"
            "Filled 4 hole boundary vertices\n"
            "Patch Creation\n"
            "Total time: 3.45 seconds\n"
        )
        (surf_dir / f"{hemi}.autoflatten.projection.log").write_text(proj_log)

        paths[hemi] = {
            "patch": str(patch_path),
            "flat": str(flat_path),
            "fiducial": str(surf_dir / f"{hemi}.fiducial"),
        }

    return subject_dir, paths


class TestLogParsing:
    """Tests for multi-backend flatten and projection log parsing."""

    def test_parse_pyflatten_log(self, tmp_path):
        log_file = tmp_path / "lh.autoflatten.flat.patch.3d.log"
        log_file.write_text(
            "Running pyflatten backend\n"
            "  Input patch: /data/sub-01/surf/lh.autoflatten.patch.3d\n"
            "  Base surface: /data/sub-01/surf/lh.fiducial\n"
            "  K-ring: 7, neighbors/ring: 12\n"
            "  Init method: tutte\n"
            "      1   64 500.0 1.0 0.0e+00 1.0e+00    10   21.5%\n"
            "     20   16 200.0 0.1 1.0e-02 5.0e-01     0   11.2%\n"
            "Distance-optimal output scale: x1.0310\n"
            "FINAL RESULT\n"
            "Flipped triangles: 10 -> 0\n"
            "Mean % distance error: 11.20%\n"
            "Total elapsed time: 2m 10.3s\n"
        )
        info = parse_flatten_log(str(log_file))
        assert info["backend"] == "pyflatten"
        assert info["flipped_init"] == 10
        assert info["flipped_final"] == 0
        assert info["distance_error"] == pytest.approx(11.20)
        assert info["elapsed_time"] == "2m 10.3s"
        assert info["params"]["k_ring"] == "7"
        assert info["params"]["init_method"] == "tutte"
        assert len(info["convergence_trace"]) == 2

    def test_parse_riga_log(self, tmp_path):
        log_file = tmp_path / "rh.autoflatten.flat.patch.3d.log"
        log_file.write_text(
            "Running riga backend\n"
            "  Input patch: /data/sub-02/surf/rh.autoflatten.patch.3d\n"
            "  Preset: fast (coarse_faces=2500, fine_k_ring=3, stage3_iters=15)\n"
            "FINAL RESULT\n"
            "Flipped triangles: 0 -> 0\n"
            "Mean % distance error: 9.85%\n"
            "Total elapsed time: 18.20s\n"
        )
        info = parse_flatten_log(str(log_file))
        assert info["backend"] == "riga"
        assert info["hemisphere"] == "rh"
        assert info["subject"] == "sub-02"
        assert "fast" in info["params"]["preset"]
        assert info["distance_error"] == pytest.approx(9.85)

    def test_find_and_parse_freesurfer_log(self, tmp_path):
        flat_path = tmp_path / "lh.autoflatten.flat.patch.3d"
        flat_path.touch()
        fs_log = tmp_path / "lh.autoflatten.flat.patch.log"
        fs_log.write_text("mris_flatten -seed 42 lh.patch.3d lh.flat.patch.3d\n")

        found = find_flatten_log(str(flat_path))
        assert found == str(fs_log)
        info = parse_flatten_log(found)
        assert info["backend"] == "freesurfer"

    def test_parse_pyflatten_c2f_log(self, tmp_path):
        log_file = tmp_path / "lh.autoflatten.flat.patch.3d.log"
        log_file.write_text(
            "Running pyflatten_c2f backend\n"
            "  Preset: fast\n"
            "  Input patch: /data/sub-03/surf/lh.autoflatten.patch.3d\n"
            "FINAL RESULT\n"
            "Flipped triangles: 0 -> 0\n"
            "Mean % distance error: 10.45%\n"
        )
        info = parse_flatten_log(str(log_file))
        assert info["backend"] == "pyflatten_c2f"
        assert info["params"]["preset"] == "fast"
        assert info["distance_error"] == pytest.approx(10.45)

    def test_parse_projection_log(self, tmp_path):
        log_file = tmp_path / "lh.autoflatten.projection.log"
        log_file.write_text(
            "Template file: /a/b/fsaverage_cuts_template.json\n"
            "Continuity Fixing\n"
            "-----------------\n"
            "  mwall: 5000 vertices (no changes)\n"
            "  calcarine: 200 -> 215 vertices (added 15)\n"
            "Geodesic Refinement\n"
            "Skipped (continuity-only)\n"
            "Hole Filling\n"
            "Filled 3 hole boundary vertices\n"
            "Total time: 2.50 seconds\n"
        )
        info = parse_projection_log(str(log_file))
        assert info["template_file"] == "fsaverage_cuts_template.json"
        assert info["refine_geodesic"] is False
        assert info["cuts"]["mwall"] == 5000
        assert info["cuts"]["calcarine"] == 215
        assert info["cuts"]["_hole_fill"] == 3
        assert info["elapsed_seconds"] == pytest.approx(2.5)


class TestQCMetrics:
    """Tests for exact geometric QC metrics."""

    def test_isometric_planar_mesh_zero_distortion(self):
        verts, faces = _make_grid_mesh(8, 8, scale=10.0)
        xy = verts[:, :2].copy()
        e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
        e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
        areas_3d = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        areas_2d = areas_3d.copy()

        jac = _compute_jacobian_and_angle_metrics(verts, xy, faces, areas_3d, areas_2d)
        assert jac["median_conformal_ratio"] == pytest.approx(1.0, abs=1e-6)
        assert jac["mean_symmetric_dirichlet"] == pytest.approx(2.0, abs=1e-6)
        assert jac["mean_angle_error_deg"] == pytest.approx(0.0, abs=1e-6)

    def test_anisotropic_stretch_conformal_ratio(self):
        verts, faces = _make_grid_mesh(6, 6, scale=10.0)
        xy = verts[:, :2].copy()
        xy[:, 0] *= 2.0  # 2x stretch along X => sigma1=2, sigma2=1, ratio=2.0
        e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
        e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
        areas_3d = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        areas_2d = 2.0 * areas_3d

        jac = _compute_jacobian_and_angle_metrics(verts, xy, faces, areas_3d, areas_2d)
        assert jac["median_conformal_ratio"] == pytest.approx(2.0, abs=1e-5)
        # Sym Dirichlet = 0.5 * (4 + 1 + 0.25 + 1) = 3.125
        assert jac["mean_symmetric_dirichlet"] == pytest.approx(3.125, abs=1e-5)
        assert jac["mean_angle_error_deg"] > 5.0

    def test_boundary_self_intersection_detection(self):
        # Clean square loop => 0 crossings
        sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        n_clean, pts_clean = _compute_boundary_self_intersections(
            sq, [np.array([0, 1, 2, 3])]
        )
        assert n_clean == 0
        assert len(pts_clean) == 0

        # Bow-tie loop => 1 crossing at (0.5, 0.5)
        bowtie = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        n_hit, pts_hit = _compute_boundary_self_intersections(
            bowtie, [np.array([0, 1, 2, 3])]
        )
        assert n_hit == 1
        assert np.allclose(pts_hit[0], [0.5, 0.5], atol=1e-6)

    def test_evaluate_qc_checks_pass_warn_fail(self):
        good = {
            "euler_characteristic": 1,
            "n_boundary_loops": 1,
            "n_components": 1,
            "n_flipped": 0,
            "flipped_pct": 0.0,
            "n_boundary_self_intersections": 0,
            "log_distance_error": 10.5,
            "median_abs_log2_area_ratio": 0.25,
        }
        status, checks = evaluate_qc_checks(good, has_flatmap=True)
        assert status == "pass"
        assert all(c["status"] == "pass" for c in checks)
        assert all(c.get("what") and c.get("thresholds") for c in checks)

        bad_flips = dict(good, n_flipped=500, flipped_pct=2.5)
        status_bad, _ = evaluate_qc_checks(bad_flips, has_flatmap=True)
        assert status_bad == "fail"

        warn_dist = dict(good, log_distance_error=21.0)
        status_warn, _ = evaluate_qc_checks(warn_dist, has_flatmap=True)
        assert status_warn == "warn"

    def test_compute_surface_curvature_and_fallback_on_mismatched_curv(self, tmp_path):
        """Mismatched, corrupt, or constant .curv should fall back to 3D mesh curvature."""
        # Create a wavy 3D surface (sulci = troughs z<0, gyri = crests z>0)
        verts, faces = _make_grid_mesh(16, 16, scale=20.0)
        verts[:, 2] = 2.0 * np.sin(verts[:, 0] * 0.6) * np.cos(verts[:, 1] * 0.6)

        curv = compute_surface_curvature(verts, faces, smooth_iters=2)
        assert curv is not None
        assert len(curv) == len(verts)
        assert np.std(curv) > 0
        # Crests (high z, convex outward) should have negative curvature (gyri),
        # troughs (low z, concave) should have positive curvature (sulci)
        interior = (
            (verts[:, 0] > 3.0)
            & (verts[:, 0] < 17.0)
            & (verts[:, 1] > 3.0)
            & (verts[:, 1] < 17.0)
        )
        assert np.corrcoef(verts[interior, 2], curv[interior])[0, 1] < -0.7

        # Flat planar mesh returns None (no curvature variation)
        flat_v, flat_f = _make_grid_mesh(6, 6, scale=10.0)
        assert compute_surface_curvature(flat_v, flat_f) is None

        # Simulate mismatched rh.curv (wrong vertex count) like sub-001
        surf_dir = tmp_path / "surf"
        surf_dir.mkdir()
        fsio.write_geometry(str(surf_dir / "rh.smoothwm"), verts, faces)
        _write_curv(surf_dir / "rh.curv", np.ones(len(verts) + 50, dtype=np.float32))

        c_out, c_path, c_src = load_or_compute_curvature(
            str(surf_dir), "rh", verts, faces
        )
        assert c_out is not None
        assert len(c_out) == len(verts)
        assert c_path is None
        assert "computed from rh.smoothwm" in c_src
        assert "vertices !=" in c_src

        # Corrupt .curv file also falls back cleanly
        (surf_dir / "rh.curv").write_bytes(b"not a valid curv file")
        c_out2, _, c_src2 = load_or_compute_curvature(str(surf_dir), "rh", verts, faces)
        assert c_out2 is not None
        assert "computed from rh.smoothwm" in c_src2

        # Constant zero .curv file also falls back cleanly
        _write_curv(surf_dir / "rh.curv", np.zeros(len(verts), dtype=np.float32))
        c_out3, _, c_src3 = load_or_compute_curvature(str(surf_dir), "rh", verts, faces)
        assert c_out3 is not None
        assert "constant/zero" in c_src3

    def test_align_uv_to_lateral_view_lh_and_rh(self):
        """Canonical alignment rotates lh anterior->left, rh anterior->right without reflection."""
        verts, faces = _make_hemisphere_sphere(n_lat=14, n_lon=24, radius=60.0)
        orig_idx = np.arange(len(verts), dtype=np.int64)

        # Start from a 90-degree mis-rotated lateral projection for LH and RH
        uv_lh_in = np.column_stack([verts[:, 2], verts[:, 1]])  # rotated +90 deg
        uv_lh_out = align_uv_to_lateral_view(uv_lh_in, verts, faces, orig_idx, "lh")
        # For LH: anterior (+Y) should correlate negatively with u (pointing left),
        # dorsal (+Z) should correlate positively with v (pointing up)
        assert np.corrcoef(verts[:, 1], uv_lh_out[:, 0])[0, 1] < -0.95
        assert np.corrcoef(verts[:, 2], uv_lh_out[:, 1])[0, 1] > 0.95
        # Pure SO(2) isometry: pairwise distances preserved exactly
        assert np.allclose(
            np.linalg.norm(uv_lh_out[10] - uv_lh_out[25]),
            np.linalg.norm(uv_lh_in[10] - uv_lh_in[25]),
            atol=1e-6,
        )

        uv_rh_in = np.column_stack([-verts[:, 2], verts[:, 1]])
        uv_rh_out = align_uv_to_lateral_view(uv_rh_in, verts, faces, orig_idx, "rh")
        # For RH: anterior (+Y) should correlate positively with u (pointing right),
        # dorsal (+Z) should correlate positively with v (pointing up)
        assert np.corrcoef(verts[:, 1], uv_rh_out[:, 0])[0, 1] > 0.95
        assert np.corrcoef(verts[:, 2], uv_rh_out[:, 1])[0, 1] > 0.95


class TestHTMLReportGeneration:
    """End-to-end tests for HTML report building, compression, and content."""

    def test_single_hemisphere_full_report(self, tmp_path):
        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh",), backend="riga"
        )
        out_html = tmp_path / "lh.autoflatten.report.html"

        report_path = create_report(
            output_path=str(out_html),
            subject="sub-01",
            subject_dir=str(subject_dir),
            patch_path=paths["lh"]["patch"],
            flat_patch_path=paths["lh"]["flat"],
            base_surface_path=paths["lh"]["fiducial"],
            hemi="lh",
            backend="riga",
        )
        assert report_path == str(out_html)
        assert out_html.is_file()

        content = out_html.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in content
        assert "sub-01" in content
        assert "RIGA (Multiscale Geodesic-ARAP)" in content
        assert "Signed Metric Distortion" in content
        assert "Local Area Distortion" in content
        assert "Angular Distortion" in content
        assert "Full-Resolution Flatmaps" in content
        assert "data:image/" in content
        assert "data-tip-title=" in content
        assert "af-lightbox" in content
        assert "mwall" in content  # Parsed from projection log
        # Colormap consistency: no mismatched inferno palette; unified RdBu_r + Viridis + Studio curv
        assert "cmapInferno" not in content
        assert "#053061" in content
        assert "#440154" in content
        assert "#c7cdd6" in content

        # Verify embedded JSON payload and zlib-compressed binary meshes round-trip cleanly
        m = re.search(
            r'<script id="af-payload" type="application/json">(.*?)</script>',
            content,
            re.DOTALL,
        )
        assert m is not None
        payload = json.loads(m.group(1))
        assert len(payload) == 1
        h0 = payload[0]
        assert h0["hemi"] == "lh"
        assert h0["has_flatmap"] is True
        raw_3d = zlib.decompress(base64.b64decode(h0["mesh_3d"]["blob"]))
        raw_2d = zlib.decompress(base64.b64decode(h0["mesh_2d"]["blob"]))
        assert len(raw_3d) > 0
        assert len(raw_2d) > 0

    def test_both_hemispheres_combined_report_low_size(self, tmp_path):
        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh", "rh"), backend="pyflatten"
        )
        out_html = tmp_path / "autoflatten_report.html"

        create_report(
            output_path=str(out_html),
            subject="sub-01",
            subject_dir=str(subject_dir),
            hemispheres=[
                {
                    "hemi": "lh",
                    "patch_path": paths["lh"]["patch"],
                    "flat_patch_path": paths["lh"]["flat"],
                    "base_surface_path": paths["lh"]["fiducial"],
                },
                {
                    "hemi": "rh",
                    "patch_path": paths["rh"]["patch"],
                    "flat_patch_path": paths["rh"]["flat"],
                    "base_surface_path": paths["rh"]["fiducial"],
                },
            ],
        )

        content = out_html.read_text(encoding="utf-8")
        assert "Hemisphere Comparison" in content
        assert "Left Hemisphere (lh)" in content
        assert "Right Hemisphere (rh)" in content
        assert "PyFlatten (JAX)" in content
        assert "Optimization Convergence" in content
        # Must stay lightweight (even with 6 full-res WebP flatmap figures + 4 WebGL meshes)
        size_kb = os.path.getsize(out_html) / 1024.0
        assert size_kb < 900.0

    def test_projection_only_report(self, tmp_path):
        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh",), backend="pyflatten"
        )
        out_html = tmp_path / "lh.projection.report.html"

        create_report(
            output_path=str(out_html),
            subject="sub-01",
            subject_dir=str(subject_dir),
            patch_path=paths["lh"]["patch"],
            flat_patch_path=None,
            hemi="lh",
            backend="projection",
        )
        content = out_html.read_text(encoding="utf-8")
        assert "Projection only" in content
        assert "Input 3D Surface" in content
        assert "Output 2D Flatmap" not in content

    def test_flipped_triangles_recorded_in_payload(self, tmp_path):
        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh",), backend="freesurfer", add_flips=True
        )
        hd = build_hemisphere_report_data(
            hemi="lh",
            patch_path=paths["lh"]["patch"],
            flat_patch_path=paths["lh"]["flat"],
            base_surface_path=paths["lh"]["fiducial"],
            subject_dir=str(subject_dir),
        )
        assert hd["backend"] == "freesurfer"
        assert hd["metrics"]["n_flipped"] > 0
        assert hd["mesh_2d"]["n_flipped_total"] == hd["metrics"]["n_flipped"]
        assert len(hd["mesh_2d"]["flip_centroids"]) == hd["metrics"]["n_flipped"]
        assert len(hd["mesh_2d"]["flip_tris"]) == hd["metrics"]["n_flipped"]

        out_html = tmp_path / "flipped.report.html"
        generate_html_report([hd], str(out_html), subject="sub-01")
        content = out_html.read_text(encoding="utf-8")
        assert "FreeSurfer (mris_flatten)" in content
        assert "Focus Flip" in content

    def test_decimation_keeps_large_mesh_compact(self, tmp_path):
        """A larger mesh (>20k faces) should decimate cleanly and keep HTML small."""
        subject_dir = tmp_path / "sub-large"
        surf_dir = subject_dir / "surf"
        surf_dir.mkdir(parents=True)

        # ~14,400 faces on sphere; decimate down to 2,000 faces
        verts, faces = _make_hemisphere_sphere(n_lat=60, n_lon=120, radius=75.0)
        keep_mask = verts[:, 0] < 45.0
        kept_faces_full = faces[np.all(keep_mask[faces], axis=1)]
        orig_indices = np.unique(kept_faces_full).astype(np.int32)
        v_patch = verts[orig_indices]
        denom = np.maximum(15.0, 105.0 - v_patch[:, 0])
        uv = np.column_stack(
            [-95.0 * v_patch[:, 1] / denom, 95.0 * v_patch[:, 2] / denom]
        )

        fsio.write_geometry(str(surf_dir / "lh.inflated"), verts, faces)
        fsio.write_geometry(str(surf_dir / "lh.fiducial"), verts, faces)
        patch_path = surf_dir / "lh.autoflatten.patch.3d"
        flat_path = surf_dir / "lh.autoflatten.flat.patch.3d"
        write_patch(str(patch_path), v_patch, orig_indices)
        write_patch(
            str(flat_path), np.column_stack([uv, np.zeros(len(uv))]), orig_indices
        )

        out_html = tmp_path / "large.report.html"
        create_report(
            output_path=str(out_html),
            subject="sub-large",
            subject_dir=str(subject_dir),
            patch_path=str(patch_path),
            flat_patch_path=str(flat_path),
            base_surface_path=str(surf_dir / "lh.fiducial"),
            hemi="lh",
            backend="pyflatten",
            target_faces=2000,
        )
        size_kb = os.path.getsize(out_html) / 1024.0
        assert size_kb < 250.0


class TestCLIReportIntegration:
    """Tests for CLI report subcommand and pipeline HTML report generation."""

    def test_cli_report_subcommand_on_subject_dir(self, tmp_path):
        import sys
        from autoflatten.cli import main

        subject_dir, _ = _create_mock_subject(
            tmp_path, hemis=("lh", "rh"), backend="riga"
        )
        out_html = tmp_path / "custom_report.html"

        with patch.object(
            sys,
            "argv",
            ["autoflatten", "report", str(subject_dir), "-o", str(out_html)],
        ):
            rc = main()
        assert rc == 0
        assert out_html.is_file()
        text = out_html.read_text(encoding="utf-8")
        assert "RIGA (Multiscale Geodesic-ARAP)" in text
        assert "Left Hemisphere (lh)" in text
        assert "Right Hemisphere (rh)" in text

    def test_cli_report_subcommand_on_single_flat_patch(self, tmp_path):
        import sys
        from autoflatten.cli import main

        _, paths = _create_mock_subject(tmp_path, hemis=("lh",), backend="pyflatten")
        with patch.object(sys, "argv", ["autoflatten", "report", paths["lh"]["flat"]]):
            rc = main()
        assert rc == 0
        expected = paths["lh"]["flat"].replace(".3d", ".report.html")
        assert os.path.isfile(expected)

    def test_cmd_flatten_generates_html_report_not_png(self, tmp_path):
        import argparse
        from autoflatten.backend.base import FlattenResult
        from autoflatten.backend.riga import RigaBackend, RigaConfig
        from autoflatten.cli import cmd_flatten

        _, paths = _create_mock_subject(tmp_path, hemis=("lh",), backend="riga")
        out_flat = tmp_path / "out.flat.patch.3d"

        def _fake_flatten(patch_path, surface_path, output_path, **kwargs):
            import shutil

            shutil.copy2(paths["lh"]["flat"], output_path)
            return FlattenResult(
                output_path=str(output_path),
                backend="riga",
                preset=kwargs.get("preset", "default"),
                config=RigaConfig(),
                elapsed_seconds=1.5,
            )

        args = argparse.Namespace(
            patch_file=paths["lh"]["patch"],
            base_surface=paths["lh"]["fiducial"],
            output=str(out_flat),
            backend="riga",
            preset="default",
            backend_config=None,
            backend_overrides=[],
            subject=None,
            no_report=False,
            no_metrics=False,
            n_cores=-1,
            snapshot_path=None,
            snapshot_every=None,
        )
        with (
            patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            patch.object(RigaBackend, "flatten", side_effect=_fake_flatten),
        ):
            rc = cmd_flatten(args)
        assert rc == 0
        report_html = tmp_path / "out.flat.patch.report.html"
        assert report_html.is_file()
        assert not (tmp_path / "out.flat.patch.png").exists()
        assert "RIGA (Multiscale Geodesic-ARAP)" in report_html.read_text(
            encoding="utf-8"
        )

    def test_cmd_flatten_respects_no_report(self, tmp_path):
        import argparse
        from autoflatten.backend.base import FlattenResult
        from autoflatten.backend.riga import RigaBackend, RigaConfig
        from autoflatten.cli import cmd_flatten

        _, paths = _create_mock_subject(tmp_path, hemis=("lh",), backend="riga")
        out_flat = tmp_path / "norep.flat.patch.3d"

        def _fake_flatten(patch_path, surface_path, output_path, **kwargs):
            import shutil

            shutil.copy2(paths["lh"]["flat"], output_path)
            return FlattenResult(
                output_path=str(output_path),
                backend="riga",
                preset="default",
                config=RigaConfig(),
                elapsed_seconds=1.0,
            )

        args = argparse.Namespace(
            patch_file=paths["lh"]["patch"],
            base_surface=paths["lh"]["fiducial"],
            output=str(out_flat),
            backend="riga",
            preset="default",
            backend_config=None,
            backend_overrides=[],
            subject=None,
            no_report=True,
            no_metrics=False,
            n_cores=-1,
            snapshot_path=None,
            snapshot_every=None,
        )
        with (
            patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            patch.object(RigaBackend, "flatten", side_effect=_fake_flatten),
        ):
            rc = cmd_flatten(args)
        assert rc == 0
        assert not (tmp_path / "norep.flat.patch.report.html").exists()

    def test_cmd_run_full_pipeline_generates_combined_html_no_png(self, tmp_path):
        import argparse
        from autoflatten.backend.riga import RigaBackend
        from autoflatten.cli import cmd_run_full_pipeline

        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh", "rh"), backend="riga"
        )
        out_dir = tmp_path / "outputs"

        def _fake_process(subj_dir, hemi, output_dir, **kw):
            return {
                "hemi": hemi,
                "patch_path": paths[hemi]["patch"],
                "flat_path": paths[hemi]["flat"],
                "base_surface_path": paths[hemi]["fiducial"],
                "backend": "riga",
                "backend_params": {"preset": "fast"},
                "elapsed_time": 12.3,
            }

        args = argparse.Namespace(
            subject_dir=str(subject_dir),
            output_dir=str(out_dir),
            hemispheres="both",
            parallel=False,
            overwrite=True,
            template_file=None,
            refine_geodesic=False,
            backend="riga",
            preset="fast",
            backend_config=None,
            backend_overrides=[],
            no_report=False,
            no_metrics=False,
            n_cores=-1,
            snapshot_path=None,
            snapshot_every=None,
        )
        with (
            patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            patch("autoflatten.cli.process_hemisphere", side_effect=_fake_process),
        ):
            rc = cmd_run_full_pipeline(args)
        assert rc == 0
        report_html = out_dir / "autoflatten_report.html"
        assert report_html.is_file()
        assert list(out_dir.glob("*.png")) == []
        text = report_html.read_text(encoding="utf-8")
        assert "Hemisphere Comparison" in text
        assert "RIGA (Multiscale Geodesic-ARAP)" in text

    def test_cmd_project_generates_projection_html_report_no_png(self, tmp_path):
        import argparse
        from autoflatten.cli import cmd_project
        from autoflatten.project import ProjectionResult

        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh",), backend="pyflatten"
        )
        out_dir = tmp_path / "proj_out"

        args = argparse.Namespace(
            subject_dir=str(subject_dir),
            output_dir=str(out_dir),
            hemispheres="lh",
            overwrite=True,
            template_file=None,
            refine_geodesic=False,
            no_report=False,
        )
        with patch(
            "autoflatten.cli.project_hemisphere",
            return_value=ProjectionResult(
                patch_path=paths["lh"]["patch"],
                subject="sub-01",
                hemi="lh",
                elapsed_seconds=0.4,
            ),
        ):
            rc = cmd_project(args)
        assert rc == 0
        report_html = out_dir / "lh.autoflatten.projection.report.html"
        assert report_html.is_file()
        assert list(out_dir.glob("*.png")) == []
        assert "Projection only" in report_html.read_text(encoding="utf-8")

    def test_sidecar_metadata_used_when_log_absent_and_debranched_template(
        self, tmp_path
    ):
        from pathlib import Path

        from autoflatten import _report_template
        from autoflatten.metrics import write_metrics_sidecars

        # Template contains zero hardcoded backend names
        tmpl_src = Path(_report_template.__file__).read_text(encoding="utf-8").lower()
        for bname in ("pyflatten", "riga", "freesurfer"):
            assert (
                bname not in tmpl_src
            ), f"Hardcoded backend name {bname!r} in template"

        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("lh",), backend="pyflatten_c2f"
        )
        # Remove log file so metadata must come from .metrics.json sidecar
        log_path = Path(paths["lh"]["flat"] + ".log")
        if log_path.exists():
            log_path.unlink()

        write_metrics_sidecars(
            paths["lh"]["flat"],
            metrics={"n_flipped": 0, "solver_distance_error": 7.5},
            qc_status="pass",
            qc_checks=[],
            backend="pyflatten_c2f",
            backend_label="PyFlatten Coarse-to-Fine (JAX)",
            preset="fast",
            config_dict={"coarse": {"target_faces": 16000}},
            subject="sub-01",
            hemi="lh",
            elapsed_seconds=4.5,
        )
        out_html = tmp_path / "sidecar_report.html"
        create_report(
            output_path=str(out_html),
            subject="sub-01",
            subject_dir=str(subject_dir),
            patch_path=paths["lh"]["patch"],
            flat_patch_path=paths["lh"]["flat"],
            base_surface_path=paths["lh"]["fiducial"],
            hemi="lh",
        )
        html_text = out_html.read_text(encoding="utf-8")
        assert "badge-violet" in html_text
        assert "PyFlatten Coarse-to-Fine (JAX)" in html_text

    def test_pr91_log_regex_detect_hemi_surface_priority_and_freshness(self, tmp_path):
        from pathlib import Path

        from autoflatten.metrics import write_metrics_sidecars
        from autoflatten.report import _detect_hemi, parse_flatten_log

        # 5-column epoch row regex captures main epoch convergence rows
        log_f = tmp_path / "pyflatten.log"
        log_f.write_text(
            "Running pyflatten backend\n"
            "    1     64   123.4500    100.1200    23.3300   1.20e-03   5.00e-01       12   14.2%\n"
            "    2     16    98.1000     80.0000    18.1000   2.05e-01   2.50e-01        0    9.8%\n"
        )
        info = parse_flatten_log(str(log_f))
        assert len(info["convergence_trace"]) == 2
        assert info["convergence_trace"][1]["flipped"] == 0
        assert info["convergence_trace"][1]["pct_err"] == pytest.approx(9.8)

        # _detect_hemi checks all paths and raises ValueError if ambiguous
        assert _detect_hemi("out/custom.flat.patch.3d", "surf/rh.patch.3d") == "rh"
        assert _detect_hemi("out/custom.flat.patch.3d", sidecar={"hemi": "rh"}) == "rh"
        with pytest.raises(ValueError, match="Could not determine hemisphere"):
            _detect_hemi("out/custom.flat.patch.3d")

        # Sidecar surface_path prioritized over fiducial; stale sidecar ignored
        subject_dir, paths = _create_mock_subject(
            tmp_path, hemis=("rh",), backend="riga"
        )
        custom_surf = Path(subject_dir) / "surf" / "rh.smoothwm"
        custom_surf.write_bytes(Path(paths["rh"]["fiducial"]).read_bytes())

        write_metrics_sidecars(
            paths["rh"]["flat"],
            metrics={"n_flipped": 0, "solver_distance_error": 6.1},
            qc_status="pass",
            qc_checks=[],
            backend="riga",
            backend_label="RIGA",
            files={"surface_path": str(custom_surf)},
        )
        data = build_hemisphere_report_data(
            hemi="rh",
            patch_path=paths["rh"]["patch"],
            flat_patch_path=paths["rh"]["flat"],
            subject_dir=str(subject_dir),
        )
        assert Path(data["files"]["base_surface_path"]) == custom_surf
        assert data["metrics"]["solver_distance_error"] == pytest.approx(6.1)

        # Make sidecar older than flat patch + log -> stale sidecar must be ignored
        _, json_sc = __import__(
            "autoflatten.metrics", fromlist=["metrics_sidecar_paths"]
        ).metrics_sidecar_paths(paths["rh"]["flat"])
        old_t = os.stat(paths["rh"]["flat"]).st_mtime - 60.0
        os.utime(json_sc, (old_t, old_t))
        Path(paths["rh"]["flat"] + ".log").write_text(
            "Running pyflatten backend\n"
            "FINAL RESULT\n"
            "Flipped triangles: 0 -> 0\n"
            "Mean % distance error: 11.4%\n"
        )
        data_stale = build_hemisphere_report_data(
            hemi="rh",
            patch_path=paths["rh"]["patch"],
            flat_patch_path=paths["rh"]["flat"],
            subject_dir=str(subject_dir),
        )
        assert data_stale["backend"] == "pyflatten"
        assert data_stale["metrics"]["solver_distance_error"] == pytest.approx(11.4)
