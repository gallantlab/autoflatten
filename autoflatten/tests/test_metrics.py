"""Tests for autoflatten.metrics flatmap QC metrics and TSV/JSON sidecars."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.spatial import Delaunay

from autoflatten.io import write_patch
from autoflatten.metrics import (
    METRICS_TSV_COLUMNS,
    compute_flatmap_metrics,
    metrics_sidecar_paths,
    read_metrics_sidecar,
    write_metrics_sidecars,
)


def _make_flat_patch_fixture(root: Path, subject: str, hemi: str):
    """Create a 3D spherical-cap surface and aligned 2D flat patch."""
    pts = [(0.0, 0.0)]
    radius = 20.0
    for r in range(1, 6):
        rad = radius * (r / 5.0)
        n_ang = 6 * r
        for a in np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False):
            pts.append((rad * np.cos(a), rad * np.sin(a)))
    xy = np.asarray(pts, dtype=np.float64)
    faces = Delaunay(xy).simplices.astype(np.int32)
    z = np.sqrt(np.maximum(0.0, (radius * 1.4) ** 2 - (xy[:, 0] ** 2 + xy[:, 1] ** 2)))
    verts_3d = np.column_stack([xy, z]).astype(np.float64)
    verts_2d = np.column_stack([xy, np.zeros(len(xy))]).astype(np.float64)

    surf_dir = root / subject / "surf"
    surf_dir.mkdir(parents=True, exist_ok=True)
    surf_path = surf_dir / f"{hemi}.fiducial"
    flat_path = surf_dir / f"{hemi}.autoflatten.flat.patch.3d"
    nib.freesurfer.write_geometry(str(surf_path), verts_3d, faces)
    write_patch(str(flat_path), verts_2d, np.arange(len(verts_2d), dtype=np.int32))
    return flat_path, surf_path


def test_metrics_sidecar_paths_naming():
    tsv, jsn = metrics_sidecar_paths("/tmp/lh.autoflatten.flat.patch.3d")
    assert tsv.name == "lh.autoflatten.flat.metrics.tsv"
    assert jsn.name == "lh.autoflatten.flat.metrics.json"

    tsv2, jsn2 = metrics_sidecar_paths("/tmp/custom.3d")
    assert tsv2.name == "custom.metrics.tsv"
    assert jsn2.name == "custom.metrics.json"


def test_compute_metrics_and_combine_subject_tsvs(tmp_path):
    rows = []
    for subj, hemi, backend, preset in [
        ("sub-01", "lh", "pyflatten", "default"),
        ("sub-01", "rh", "riga", "fast"),
        ("sub-02", "lh", "pyflatten_c2f", "default"),
    ]:
        flat_path, surf_path = _make_flat_patch_fixture(tmp_path, subj, hemi)
        res = compute_flatmap_metrics(
            flat_path,
            surf_path,
            solver_metrics={"solver_distance_error": 4.2},
            return_arrays=True,
        )
        assert res["metrics"]["euler_characteristic"] == 1
        assert res["metrics"]["n_flipped"] == 0
        assert res["qc_status"] == "pass"
        assert "arrays" in res and "xy" in res["arrays"]

        tsv_p, json_p = write_metrics_sidecars(
            flat_path,
            metrics=res["metrics"],
            qc_status=res["qc_status"],
            qc_checks=res["qc_checks"],
            backend=backend,
            backend_label=f"Label-{backend}",
            preset=preset,
            config_dict={"n_jobs": -1},
            subject=subj,
            hemi=hemi,
            elapsed_seconds=1.25,
        )
        loaded_json = read_metrics_sidecar(flat_path)
        assert loaded_json is not None
        assert loaded_json["backend"] == backend
        assert loaded_json["preset"] == preset
        assert loaded_json["metrics"]["n_flipped"] == 0

        with open(tsv_p, "r", encoding="utf-8") as f:
            reader = list(csv.DictReader(f, delimiter="\t"))
        assert len(reader) == 1
        assert tuple(reader[0].keys()) == METRICS_TSV_COLUMNS
        rows.append(reader[0])

        # Verify valid JSON
        json.loads(Path(json_p).read_text(encoding="utf-8"))

    # Combining TSV rows across subjects & backends produces a uniform group table
    combined_path = tmp_path / "group_metrics.tsv"
    with open(combined_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=METRICS_TSV_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    with open(combined_path, "r", encoding="utf-8") as f:
        combined = list(csv.DictReader(f, delimiter="\t"))
    assert len(combined) == 3
    assert [r["subject"] for r in combined] == ["sub-01", "sub-01", "sub-02"]
    assert [r["backend"] for r in combined] == ["pyflatten", "riga", "pyflatten_c2f"]


def test_isometric_planar_kring_distortion_unbiased_and_symlink_safe(tmp_path):
    """Exact 2D isometry has low 2-ring distortion and symlinks are refused on write."""
    import pytest
    from autoflatten.metrics import compute_kring_distortion

    pts = []
    for x in range(8):
        for y in range(8):
            pts.append((float(x * 5), float(y * 5)))
    xy = np.asarray(pts, dtype=np.float64)
    faces = Delaunay(xy).simplices.astype(np.int32)
    verts_3d = np.column_stack([xy, np.zeros(len(xy))]).astype(np.float64)

    _, _, mean_abs = compute_kring_distortion(xy, verts_3d, faces, k=2)
    assert mean_abs < 8.0

    # Refuses symlink sidecar targets
    surf_dir = tmp_path / "sub-sym" / "surf"
    surf_dir.mkdir(parents=True)
    flat_p = surf_dir / "lh.autoflatten.flat.patch.3d"
    write_patch(
        str(flat_p),
        np.column_stack([xy, np.zeros(len(xy))]),
        np.arange(len(xy), dtype=np.int32),
    )
    target = tmp_path / "outside.txt"
    target.write_text("keep")
    (surf_dir / "lh.autoflatten.flat.metrics.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        write_metrics_sidecars(
            flat_p,
            metrics={"n_flipped": 0},
            qc_status="pass",
            qc_checks=[],
            backend="riga",
            backend_label="RIGA",
        )
    assert target.read_text() == "keep"
