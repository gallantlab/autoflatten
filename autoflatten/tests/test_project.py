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


def test_template_library_config_and_resolution(tmp_path, monkeypatch):
    from autoflatten.project import (
        find_fsaverage_dir,
        get_config_dir,
        get_parcellations_dir,
        get_templates_dir,
        list_templates,
        patch_output_stem,
        resolve_template_path,
        sanitize_patch_name,
        sanitize_template_name,
        save_template_json,
    )

    cfg_root = tmp_path / "custom_cfg"
    monkeypatch.setenv("AUTOFLATTEN_CONFIG_DIR", str(cfg_root))
    monkeypatch.delenv("AUTOFLATTEN_TEMPLATES_DIR", raising=False)
    monkeypatch.delenv("AUTOFLATTEN_PARCELLATIONS_DIR", raising=False)

    # Resolving paths must not create anything on disk
    assert get_config_dir() == cfg_root.resolve()
    assert get_templates_dir() == (cfg_root / "templates").resolve()
    assert get_parcellations_dir() == (cfg_root / "parcellations").resolve()
    assert not cfg_root.exists()

    # Dedicated env var overrides work
    alt_tpl_dir = tmp_path / "alt_templates"
    monkeypatch.setenv("AUTOFLATTEN_TEMPLATES_DIR", str(alt_tpl_dir))
    assert get_templates_dir() == alt_tpl_dir.resolve()
    assert (
        get_templates_dir(tmp_path / "explicit_dir")
        == (tmp_path / "explicit_dir").resolve()
    )

    # Name validation & FreeSurfer-style stems
    assert sanitize_template_name("atl.json") == "atl"
    assert sanitize_patch_name("autoflatten.atl") == "atl"
    assert sanitize_patch_name("autoflatten") is None
    assert sanitize_patch_name("") is None
    assert patch_output_stem("lh") == "lh.autoflatten"
    assert patch_output_stem("lh", "atl") == "lh.autoflatten.atl"
    with pytest.raises(ValueError):
        sanitize_template_name("../escape")
    with pytest.raises(ValueError):
        sanitize_template_name("has space")

    # Save a template to the library and resolve by short name
    tpl_file = save_template_json(
        {"patch_name": "atl", "source_subject": "fsaverage", "lh_excluded": [0, 1, 2]},
        alt_tpl_dir / "atl.json",
    )
    assert tpl_file.is_file()
    with pytest.raises(FileExistsError):
        save_template_json({"lh_excluded": [0]}, tpl_file, overwrite=False)

    assert resolve_template_path("atl") == tpl_file.resolve()
    assert resolve_template_path("atl.json") == tpl_file.resolve()
    assert resolve_template_path(str(tpl_file)) == tpl_file.resolve()
    assert resolve_template_path("fsaverage_cuts_template").is_file()

    listed = list_templates()
    user_entries = [e for e in listed if e["source"] == "user"]
    assert len(user_entries) == 1
    assert user_entries[0]["name"] == "atl"
    assert user_entries[0]["kind"] == "subpatch"
    assert user_entries[0]["patch_name"] == "atl"
    assert user_entries[0]["hemis"] == ["lh"]

    with pytest.raises(FileNotFoundError, match="does_not_exist"):
        resolve_template_path("does_not_exist")

    # find_fsaverage_dir locates fsaverage
    sub_dir, _ = _build_minimal_projection_subject(tmp_path)
    assert (
        find_fsaverage_dir(sub_dir.parent) == (sub_dir.parent / "fsaverage").resolve()
    )


def test_project_hemisphere_regional_template_and_patch_name(tmp_path):
    from autoflatten.project import save_template_json

    sub_dir, _ = _build_minimal_projection_subject(tmp_path)
    tpl_dir = tmp_path / "tpl_lib"

    # Keep a simply-connected regional disk (rows 2..6, cols 0..9) plus a small
    # disconnected 2-face island to confirm disconnected fragments get trimmed cleanly
    n_t = 16
    keep_disk = {r * n_t + c for r in range(2, 7) for c in range(0, 10)}
    all_verts = set(range(10 * n_t))
    island = {8 * n_t + 12, 8 * n_t + 13, 9 * n_t + 12, 9 * n_t + 13}
    excluded = sorted(all_verts - keep_disk - island)

    save_template_json(
        {
            "patch_name": "atl",
            "source_subject": "fsaverage",
            "lh_excluded": excluded,
        },
        tpl_dir / "atl.json",
    )

    out_dir = tmp_path / "out_atl"
    res = project_hemisphere(
        sub_dir,
        "lh",
        output_dir=out_dir,
        config=ProjectionConfig(
            template_file="atl",
            templates_dir=tpl_dir,
            overwrite=True,
            verbose=False,
        ),
    )
    assert res.patch_name == "atl"
    assert Path(res.patch_path).name == "lh.autoflatten.atl.patch.3d"
    assert Path(res.patch_path).is_file()
    _, orig_idx, _ = read_patch(res.patch_path)
    assert len(orig_idx) > 0
    # Island vertices should have been trimmed
    assert not any(int(v) in island for v in orig_idx)

    # Explicit patch_name override takes precedence over template metadata
    res_override = project_hemisphere(
        sub_dir,
        "lh",
        output_dir=out_dir,
        config=ProjectionConfig(
            template_file="atl",
            templates_dir=tpl_dir,
            patch_name="atl_v2",
            overwrite=True,
            verbose=False,
        ),
    )
    assert res_override.patch_name == "atl_v2"
    assert Path(res_override.patch_path).name == "lh.autoflatten.atl_v2.patch.3d"
