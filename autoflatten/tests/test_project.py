"""Tests for autoflatten.project standalone projection API."""

from __future__ import annotations

import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from autoflatten.io import read_patch
from autoflatten.project import ProjectionConfig, ProjectionResult, project_hemisphere


def _build_minimal_projection_subject(tmp_path: Path):
    """Build synthetic subject and fsaverage sphere/surface geometry."""
    # Simple geodesic icosphere-like sphere via subdividing octahedron
    phi = np.linspace(0.2, np.pi - 0.2, 10)
    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    coords = []
    for p in phi:
        for t in theta:
            coords.append([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)])
    pts = np.asarray(coords, dtype=np.float64)
    faces = []
    n_t = len(theta)
    for i in range(len(phi) - 1):
        for j in range(n_t):
            jn = (j + 1) % n_t
            a = i * n_t + j
            b = i * n_t + jn
            c = (i + 1) * n_t + j
            d = (i + 1) * n_t + jn
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces_arr = np.asarray(faces, dtype=np.int32)

    sub_dir = tmp_path / "subjects" / "sub-proj"
    fsavg_dir = tmp_path / "subjects" / "fsaverage"
    for d in (sub_dir / "surf", fsavg_dir / "surf"):
        d.mkdir(parents=True, exist_ok=True)
        nib.freesurfer.write_geometry(str(d / "lh.inflated"), pts * 20.0, faces_arr)
        nib.freesurfer.write_geometry(str(d / "lh.fiducial"), pts * 20.0, faces_arr)
        nib.freesurfer.write_geometry(str(d / "lh.sphere.reg"), pts, faces_arr)

    # Custom template removing first ring (mwall) plus a short cut line
    tpl_path = tmp_path / "tpl.json"
    tpl_data = {
        "lh_mwall": list(range(0, n_t)),
        "lh_calcarine": [n_t, 2 * n_t, 3 * n_t],
    }
    tpl_path.write_text(json.dumps(tpl_data), encoding="utf-8")
    return sub_dir, tpl_path


def test_project_hemisphere_result_and_skip(tmp_path):
    sub_dir, tpl_path = _build_minimal_projection_subject(tmp_path)
    out_dir = tmp_path / "out_proj"

    cfg = ProjectionConfig(template_file=tpl_path, overwrite=True, verbose=False)
    res = project_hemisphere(sub_dir, "lh", output_dir=out_dir, config=cfg)

    assert isinstance(res, ProjectionResult)
    assert isinstance(res, os.PathLike)
    expected_patch = out_dir / "lh.autoflatten.patch.3d"
    assert os.fspath(res) == str(expected_patch)
    assert Path(res).is_file()
    assert res.skipped is False
    assert res.subject == "sub-proj"
    assert res.hemi == "lh"
    assert res.n_patch_vertices > 0

    _, orig_idx, is_border = read_patch(res.patch_path)
    assert len(orig_idx) == res.n_patch_vertices
    assert np.any(is_border)

    # overwrite=False returns skipped=True
    res2 = project_hemisphere(
        sub_dir,
        "lh",
        output_dir=out_dir,
        config=ProjectionConfig(template_file=tpl_path, overwrite=False, verbose=False),
    )
    assert res2.skipped is True
    assert res2.patch_path == str(expected_patch)


def test_project_hemisphere_invalid_hemi(tmp_path):
    with pytest.raises(ValueError, match="hemi"):
        project_hemisphere(tmp_path, "both")
