"""Tests for autoflatten.backend registry, configs, decoupling, and unified API."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np
import pytest

import autoflatten
from autoflatten.backend import (
    BackendConfig,
    FlattenBackend,
    FlattenCancelledError,
    FlattenResult,
    FreeSurferBackend,
    FreeSurferConfig,
    MeshFlattenResult,
    PyflattenBackend,
    PyflattenC2FBackend,
    PyflattenC2FConfig,
    PyflattenConfig,
    RigaBackend,
    RigaConfig,
    available_backends,
    freesurfer,
    get_backend,
    get_backend_class,
    get_backend_metadata,
    get_default_backend,
    normalize_backend_name,
    pyflatten,
    pyflatten_c2f,
    registered_backends,
    riga,
    set_backend,
)
from autoflatten.io import write_patch


def _make_disk_patch(n_rings: int = 6, radius: float = 20.0):
    """Create a small flip-free spherical cap mesh with disk topology."""
    pts = [(0.0, 0.0)]
    for r in range(1, n_rings + 1):
        rad = radius * (r / n_rings)
        n_ang = 6 * r
        ang = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False)
        for a in ang:
            pts.append((rad * np.cos(a), rad * np.sin(a)))
    xy = np.asarray(pts, dtype=np.float64)
    from scipy.spatial import Delaunay

    tri = Delaunay(xy)
    faces = tri.simplices.astype(np.int32)
    r2 = xy[:, 0] ** 2 + xy[:, 1] ** 2
    z = np.sqrt(np.maximum(0.0, (radius * 1.4) ** 2 - r2))
    verts = np.column_stack([xy, z]).astype(np.float64)
    return verts, faces


def _write_disk_subject_files(root: Path, hemi: str = "lh"):
    """Write minimal synthetic surface and patch files into root/sub-test/surf."""
    verts, faces = _make_disk_patch()
    surf_dir = root / "sub-test" / "surf"
    surf_dir.mkdir(parents=True, exist_ok=True)
    surf_path = surf_dir / f"{hemi}.fiducial"
    patch_path = surf_dir / f"{hemi}.autoflatten.patch.3d"
    out_path = surf_dir / f"{hemi}.autoflatten.flat.patch.3d"
    nib.freesurfer.write_geometry(str(surf_path), verts, faces)
    write_patch(str(patch_path), verts, np.arange(len(verts), dtype=np.int32))
    return surf_path, patch_path, out_path, verts, faces


class TestHimalayaImportsAndDecoupling:
    """Verify singular backend imports, lazy JAX loading, and unit separation."""

    def test_submodule_imports(self):
        assert hasattr(pyflatten, "PyflattenBackend")
        assert hasattr(pyflatten_c2f, "PyflattenC2FBackend")
        assert hasattr(riga, "RigaBackend")
        assert hasattr(freesurfer, "FreeSurferBackend")

    def test_lazy_jax_import_in_subprocess(self):
        code = (
            "import sys, autoflatten; "
            "from autoflatten.backend import freesurfer, pyflatten, pyflatten_c2f, riga; "
            "assert 'jax' not in sys.modules, f'jax loaded eagerly: {list(sys.modules)}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

    def test_two_unit_decoupling_static_imports(self):
        pkg_root = Path(autoflatten.__file__).resolve().parent

        for py_file in (pkg_root / "project").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("autoflatten.backend")
                        assert not alias.name.startswith("jax")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "backend" not in mod.split("."), f"{py_file}: {mod}"
                    assert not mod.startswith("jax"), f"{py_file}: {mod}"

        for py_file in (pkg_root / "backend").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("autoflatten.project")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "project" not in mod.split("."), f"{py_file}: {mod}"


class TestBackendRegistry:
    """Tests for backend registration, lookup, default management, and metadata."""

    def test_registered_backends(self):
        assert registered_backends() == [
            "pyflatten",
            "pyflatten_c2f",
            "riga",
            "freesurfer",
        ]

    def test_normalize_and_class_lookup(self):
        assert normalize_backend_name("PyFlatten-C2F") == "pyflatten_c2f"
        assert get_backend_class("pyflatten-c2f") is PyflattenC2FBackend
        assert get_backend_class("pyflatten") is PyflattenBackend
        assert get_backend_class("riga") is RigaBackend
        assert get_backend_class("freesurfer") is FreeSurferBackend

        with pytest.raises(ValueError, match="Unknown backend"):
            get_backend_class("nonexistent")

    def test_get_and_set_backend(self):
        orig = get_default_backend().name
        try:
            be = set_backend("riga")
            assert isinstance(be, RigaBackend)
            assert get_backend().name == "riga"

            be_c2f = get_backend("pyflatten-c2f")
            assert isinstance(be_c2f, PyflattenC2FBackend)
        finally:
            set_backend(orig)

    def test_available_backends_respects_is_available(self):
        avail = available_backends()
        assert "riga" in avail
        with mock.patch.object(RigaBackend, "is_available", return_value=False):
            assert "riga" not in available_backends()

    def test_get_backend_metadata(self):
        assert get_backend_metadata("pyflatten")["badge_tone"] == "indigo"
        assert get_backend_metadata("pyflatten_c2f")["badge_tone"] == "violet"
        assert get_backend_metadata("riga")["badge_tone"] == "emerald"
        assert get_backend_metadata("freesurfer")["badge_tone"] == "amber"
        assert get_backend_metadata("projection")["badge_tone"] == "sky"
        assert get_backend_metadata(None)["badge_tone"] == "neutral"
        assert get_backend_metadata("custom_unknown")["badge_tone"] == "neutral"

    def test_flatten_backend_is_abstract(self):
        with pytest.raises(TypeError):
            FlattenBackend()  # type: ignore[abstract]


class TestUnifiedBackendConfig:
    """Tests for presets, JSON serialization, and strict overrides across all configs."""

    @pytest.mark.parametrize(
        "cfg_cls,expected_presets",
        [
            (PyflattenConfig, ("default", "fast", "legacy_freesurfer", "interactive")),
            (PyflattenC2FConfig, ("default", "fast", "interactive")),
            (RigaConfig, ("default", "fast", "interactive")),
            (FreeSurferConfig, ("default", "fast")),
        ],
    )
    def test_presets_and_roundtrip(self, cfg_cls, expected_presets, tmp_path):
        assert cfg_cls.available_presets() == expected_presets
        for pname in expected_presets:
            cfg = cfg_cls.from_preset(pname)
            assert isinstance(cfg, BackendConfig)

        with pytest.raises(ValueError, match="Unknown preset"):
            cfg_cls.from_preset("nonexistent_preset")

        cfg = cfg_cls.from_preset("fast")
        json_path = tmp_path / f"{cfg_cls.__name__}.json"
        cfg.to_json_file(json_path)
        reloaded = cfg_cls.from_json_file(json_path)
        assert reloaded.to_dict() == cfg.to_dict()

    def test_with_overrides_nested_dotted_and_strict(self):
        cfg = PyflattenConfig.from_preset("fast")
        updated = cfg.with_overrides(
            ["kring.k_ring=5", "verbose=false", "n_jobs=2", "print_every=25"]
        )
        assert updated.kring.k_ring == 5
        assert updated.verbose is False
        assert updated.n_jobs == 2
        assert updated.print_every == 25
        # Original config stays unmodified
        assert cfg.kring.k_ring == 7

        with pytest.raises(ValueError, match="Unknown"):
            cfg.with_overrides(["nonexistent_key=123"], strict=True)

        with pytest.raises(ValueError, match="KEY=VALUE"):
            cfg.with_overrides(["malformed_override"])

        # FreeSurfer tuple coercion via string override
        fs_cfg = FreeSurferConfig().with_overrides(["distances=12,50", "tol=0.01"])
        assert fs_cfg.distances == (12, 50)
        assert fs_cfg.tol == pytest.approx(0.01)

    def test_build_config_validation(self):
        be = get_backend("riga")
        with pytest.raises(TypeError):
            be.build_config(PyflattenConfig())
        with pytest.raises(ValueError, match="not both"):
            be.build_config(RigaConfig(), preset="fast")


class TestUnifiedFlattenContract:
    """End-to-end tests for backend.flatten(), backend.flatten_mesh(), and autoflatten.flatten()."""

    def test_flatten_result_sidecars_skip_and_no_metrics(self, tmp_path):
        surf_path, patch_path, out_path, _, _ = _write_disk_subject_files(tmp_path)

        result = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="riga",
            preset="fast",
            verbose=False,
        )
        assert isinstance(result, FlattenResult)
        assert isinstance(result, os.PathLike)
        assert os.fspath(result) == str(out_path)
        assert Path(result) == out_path
        assert result.backend == "riga"
        assert result.preset == "fast"
        assert result.skipped is False
        assert result.metrics["n_flipped"] == 0
        assert (
            result.metrics_tsv_path is not None
            and Path(result.metrics_tsv_path).is_file()
        )
        assert (
            result.metrics_json_path is not None
            and Path(result.metrics_json_path).is_file()
        )

        payload = json.loads(Path(result.metrics_json_path).read_text(encoding="utf-8"))
        assert payload["backend"] == "riga"
        assert payload["preset"] == "fast"
        assert payload["subject"] == "sub-test"
        assert payload["hemi"] == "lh"

        # overwrite=False returns skipped=True without re-running solver
        skipped = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="riga",
            overwrite=False,
            verbose=False,
        )
        assert skipped.skipped is True

        # save_metrics=False skips sidecar files
        out_no_metrics = tmp_path / "sub-test" / "surf" / "lh.nom.flat.patch.3d"
        res_nom = autoflatten.flatten(
            patch_path,
            surf_path,
            out_no_metrics,
            backend="riga",
            preset="fast",
            verbose=False,
            save_metrics=False,
        )
        assert res_nom.metrics_tsv_path is None
        assert res_nom.metrics_json_path is None

    def test_flatten_mesh_contract(self):
        verts, faces = _make_disk_patch()
        res = autoflatten.flatten_mesh(
            verts,
            faces,
            backend="riga",
            preset="interactive",
            verbose=False,
        )
        assert isinstance(res, MeshFlattenResult)
        assert res.backend == "riga"
        assert res.uv.shape == (len(verts), 2)
        assert res.n_flipped == 0
        assert res.vertex_distortion_pct.shape == (len(verts),)

        # freesurfer backend raises NotImplementedError for in-memory mesh flattening
        fs_be = FreeSurferBackend()
        with pytest.raises(NotImplementedError):
            fs_be.flatten_mesh(verts, faces)

    def test_flatten_cancelled_error_alias(self):
        assert riga.RigaCancelledError is FlattenCancelledError
