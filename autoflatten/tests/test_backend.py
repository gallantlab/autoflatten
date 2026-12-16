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


class TestPR91ReviewRegressions:
    """Regression tests covering PR #91 review fixes."""

    def test_callable_flatten_submodule_and_mock_patch(self):
        import types
        import autoflatten.flatten as flatten_mod

        assert isinstance(flatten_mod, types.ModuleType)
        assert callable(autoflatten.flatten)
        with mock.patch("autoflatten.flatten.get_backend") as mock_gb:
            assert mock_gb is not None

    def test_strict_json_and_indexed_overrides(self):
        cfg = PyflattenConfig()
        # Dotted list indexing by index and by phase name
        u1 = cfg.with_overrides(
            ["phases.0.enabled=false", "phases.epoch_3.iters_per_level=9"]
        )
        assert u1.phases[0].enabled is False
        assert u1.phases[2].iters_per_level == 9

        # JSON string for nested dataclass and phases list
        u2 = cfg.with_overrides(
            [
                'kring={"k_ring": 5}',
                'phases=[{"name": "p1", "l_nlarea": 2.0, "l_dist": 0.5}]',
            ]
        )
        assert u2.kring.k_ring == 5
        assert len(u2.phases) == 1 and u2.phases[0].name == "p1"
        assert u2.phases[0].l_nlarea == pytest.approx(2.0)

        # Invalid scalar for dataclass or unknown key inside PhaseConfig raises ValueError
        with pytest.raises(ValueError, match="nested config"):
            cfg.with_overrides(["kring=5"], strict=True)
        with pytest.raises(ValueError, match="Unknown PhaseConfig"):
            cfg.with_overrides(
                ['phases=[{"name": "p1", "unknown_field": 1}]'], strict=True
            )

    def test_skip_preserves_sidecars_and_no_metrics_cleans_stale_sidecars(
        self, tmp_path
    ):
        from autoflatten.metrics import read_metrics_sidecar

        surf_path, patch_path, out_path, _, _ = _write_disk_subject_files(tmp_path)
        res1 = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="riga",
            preset="fast",
            verbose=False,
        )
        assert res1.metrics_json_path is not None
        orig_sidecar = Path(res1.metrics_json_path).read_text(encoding="utf-8")
        orig_mtime = Path(res1.metrics_json_path).stat().st_mtime

        # Skipping via another backend must NOT overwrite sidecars or return missing snapshot
        skipped = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="pyflatten",
            overwrite=False,
            snapshot_path=str(tmp_path / "does_not_exist"),
            verbose=False,
        )
        assert skipped.skipped is True
        assert skipped.backend == "riga"
        assert skipped.snapshot_path is None
        assert Path(res1.metrics_json_path).read_text(encoding="utf-8") == orig_sidecar
        assert Path(res1.metrics_json_path).stat().st_mtime == orig_mtime

        # Re-running with save_metrics=False removes stale sidecars
        res2 = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="riga",
            preset="fast",
            overwrite=True,
            save_metrics=False,
            verbose=False,
        )
        assert res2.skipped is False
        assert read_metrics_sidecar(out_path) is None
        assert not Path(res1.metrics_tsv_path).exists()

    def test_snapshot_normalization_makedirs_and_isolated_callback(self, tmp_path):
        surf_path, patch_path, out_path, _, _ = _write_disk_subject_files(tmp_path)
        snap_base = tmp_path / "nested" / "dir" / "lh.snaps"
        seen: list[tuple[tuple[int, ...], str]] = []

        def _failing_positional_cb(uv, meta):
            seen.append((uv.shape, str(meta.get("phase"))))
            raise RuntimeError("boom in user callback")

        res = autoflatten.flatten(
            patch_path,
            surf_path,
            out_path,
            backend="riga",
            preset="interactive",
            verbose=False,
            snapshot_path=str(snap_base),
            snapshot_every=1,
            snapshot_callback=_failing_positional_cb,
        )
        assert res.snapshot_path == f"{snap_base}.npz"
        assert Path(res.snapshot_path).is_file()
        assert len(seen) >= 1
        data = np.load(res.snapshot_path, allow_pickle=True)
        assert len(data["snapshots"]) >= 2

    def test_flipfree_tutte_obtuse_mesh_zero_flips(self):
        from autoflatten.backend.pyflatten.init import flipfree_init
        from autoflatten.mesh import count_flipped_triangles_np

        # Obtuse interior triangle where cotangent weight goes negative if unclamped
        verts = np.array(
            [
                [-10.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [0.0, 0.2, 5.0],
                [0.0, 4.0, 0.0],
                [0.0, -4.0, 0.0],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 1, 2],
                [1, 3, 2],
                [3, 0, 2],
                [1, 0, 4],
            ],
            dtype=np.int64,
        )
        uv = flipfree_init(verts, faces, method="tutte")
        assert count_flipped_triangles_np(uv, faces) == 0

    def test_pyflatten_snapshot_throttling(self):
        from autoflatten.backend.base import _throttle_snapshot_callback

        calls = []
        throttled = _throttle_snapshot_callback(
            lambda uv, meta: calls.append(meta.get("iteration")), min_interval_s=10.0
        )
        uv = np.zeros((3, 2))
        throttled(uv, {"phase": "epoch_1", "iteration": 1})
        throttled(uv, {"phase": "epoch_1", "iteration": 2})
        throttled(uv, {"phase": "epoch_1", "iteration": 3})
        throttled(uv, {"phase": "epoch_2", "iteration": 1})
        assert len(calls) == 2
