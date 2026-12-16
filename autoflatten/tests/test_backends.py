"""
Tests for the backends module.
"""

import json
import os
import tempfile
from unittest import mock

import pytest

from autoflatten.backends import (
    get_backend,
    get_default_backend,
    available_backends,
    find_base_surface,
    DEFAULT_BACKEND,
)
from autoflatten.backends.base import FlattenBackend
from autoflatten.backends.pyflatten import PyflattenBackend
from autoflatten.backends.riga import RigaBackend
from autoflatten.backends.freesurfer import FreeSurferBackend


class TestBackendRegistry:
    """Tests for backend registry functions."""

    def test_default_backend_is_pyflatten(self):
        """Test that the default backend is pyflatten."""
        assert DEFAULT_BACKEND == "pyflatten"

    def test_available_backends_returns_list(self):
        """Test that available_backends returns a list."""
        backends = available_backends()
        assert isinstance(backends, list)
        # At minimum, pyflatten and riga should be available (installed dependencies)
        assert "pyflatten" in backends
        assert "riga" in backends

    def test_get_backend_pyflatten(self):
        """Test getting the pyflatten backend."""
        backend = get_backend("pyflatten")
        assert isinstance(backend, PyflattenBackend)
        assert backend.name == "pyflatten"

    def test_get_backend_freesurfer(self):
        """Test getting the freesurfer backend."""
        # FreeSurfer may not be available, so check first
        fs_backend = FreeSurferBackend()
        if not fs_backend.is_available():
            pytest.skip("FreeSurfer not available")
        backend = get_backend("freesurfer")
        assert isinstance(backend, FreeSurferBackend)
        assert backend.name == "freesurfer"

    def test_get_backend_none_returns_default(self):
        """Test that get_backend(None) returns the default backend."""
        backend = get_backend(None)
        assert backend.name == DEFAULT_BACKEND

    def test_get_backend_invalid_raises_error(self):
        """Test that get_backend raises ValueError for invalid backend."""
        with pytest.raises(ValueError, match="Unknown backend"):
            get_backend("invalid_backend")

    def test_get_default_backend(self):
        """Test get_default_backend returns a FlattenBackend."""
        backend = get_default_backend()
        assert isinstance(backend, FlattenBackend)
        # Should be pyflatten since it's always installed
        assert backend.name == "pyflatten"


class TestPyflattenBackend:
    """Tests for the PyflattenBackend class."""

    def test_name(self):
        """Test backend name is 'pyflatten'."""
        backend = PyflattenBackend()
        assert backend.name == "pyflatten"

    def test_is_available(self):
        """Test that pyflatten is available (deps are core now)."""
        backend = PyflattenBackend()
        assert backend.is_available() is True

    def test_get_install_instructions(self):
        """Test install instructions are returned."""
        backend = PyflattenBackend()
        instructions = backend.get_install_instructions()
        assert isinstance(instructions, str)
        assert "pip install" in instructions.lower() or "jax" in instructions.lower()


class TestPyflattenBackendConfigResolution:
    """How ``flatten()`` reconciles a config JSON with explicit keyword overrides."""

    def _capture_config(self, tmpdir, **kwargs):
        """Run ``flatten()`` with a mocked flattener; return the config it was built with."""
        patch_path = os.path.join(tmpdir, "lh.patch.3d")
        surface_path = os.path.join(tmpdir, "lh.fiducial")
        output_path = os.path.join(tmpdir, "lh.flat.patch.3d")
        for path in (patch_path, surface_path):
            with open(path, "wb") as f:
                f.write(b"\x00" * 10)

        with mock.patch("autoflatten.flatten.SurfaceFlattener") as flattener_cls:
            PyflattenBackend().flatten(
                patch_path, surface_path, output_path, verbose=False, **kwargs
            )
        return flattener_cls.call_args[0][0]

    def _config_file(self, tmpdir, **fields):
        from autoflatten.flatten import FlattenConfig

        data = FlattenConfig().to_dict()
        data.update(fields)
        path = os.path.join(tmpdir, "config.json")
        with open(path, "w") as f:
            json.dump(data, f)
        return path

    def test_init_method_defaults_to_tutte(self):
        """With no config file and no override, the package default is used."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config = self._capture_config(tmpdir)
            assert config.init_method == "tutte"
            assert config.negative_area_removal.enabled is False

    def test_config_file_init_method_is_preserved(self):
        """A config JSON's init_method survives when --init was not passed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._config_file(tmpdir, init_method="freesurfer")
            config = self._capture_config(tmpdir, config_path=config_path)
            assert config.init_method == "freesurfer"

    def test_explicit_init_method_overrides_config_file(self):
        """An explicit init_method still wins over the config JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = self._config_file(tmpdir, init_method="freesurfer")
            config = self._capture_config(
                tmpdir, config_path=config_path, init_method="lscm"
            )
            assert config.init_method == "lscm"

    def test_neg_area_opt_in_and_skip_precedence(self):
        """``neg_area`` re-enables initial NAR; ``skip_neg_area`` wins over it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            enabled = self._capture_config(tmpdir, neg_area=True)
            assert enabled.negative_area_removal.enabled is True

            both = self._capture_config(tmpdir, neg_area=True, skip_neg_area=True)
            assert both.negative_area_removal.enabled is False

    def test_n_coarse_steps_override(self):
        """``n_coarse_steps`` is applied when given and left alone when None."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assert self._capture_config(tmpdir).line_search.n_coarse_steps == 15
            fast = self._capture_config(tmpdir, n_coarse_steps=7)
            assert fast.line_search.n_coarse_steps == 7

    def test_print_every_defaults_and_config_preservation(self):
        """``print_every`` defaults to FlattenConfig (100) and respects config JSON."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assert self._capture_config(tmpdir).print_every == 100
            config_path = self._config_file(tmpdir, print_every=25)
            assert (
                self._capture_config(tmpdir, config_path=config_path).print_every == 25
            )
            assert (
                self._capture_config(
                    tmpdir, config_path=config_path, print_every=1
                ).print_every
                == 1
            )


class TestFreeSurferBackend:
    """Tests for the FreeSurferBackend class."""

    def test_name(self):
        """Test backend name is 'freesurfer'."""
        backend = FreeSurferBackend()
        assert backend.name == "freesurfer"

    def test_is_available_returns_bool(self):
        """Test that is_available returns a boolean."""
        backend = FreeSurferBackend()
        result = backend.is_available()
        assert isinstance(result, bool)

    def test_get_install_instructions(self):
        """Test install instructions are returned."""
        backend = FreeSurferBackend()
        instructions = backend.get_install_instructions()
        assert isinstance(instructions, str)
        assert "freesurfer" in instructions.lower()


class TestFindBaseSurface:
    """Tests for the find_base_surface utility function."""

    def test_find_base_surface_with_fiducial(self):
        """Test finding base surface when fiducial exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mock FreeSurfer structure
            surf_dir = os.path.join(tmpdir, "sub-01", "surf")
            os.makedirs(surf_dir)

            # Create mock patch file
            patch_path = os.path.join(surf_dir, "lh.autoflatten.patch.3d")
            with open(patch_path, "wb") as f:
                f.write(b"\x00" * 10)

            # Create mock fiducial surface
            fiducial_path = os.path.join(surf_dir, "lh.fiducial")
            with open(fiducial_path, "wb") as f:
                f.write(b"\x00" * 10)

            result = find_base_surface(patch_path)
            assert result == fiducial_path

    def test_find_base_surface_with_smoothwm_fallback(self):
        """Test finding base surface falling back to smoothwm."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mock FreeSurfer structure
            surf_dir = os.path.join(tmpdir, "sub-01", "surf")
            os.makedirs(surf_dir)

            # Create mock patch file
            patch_path = os.path.join(surf_dir, "lh.autoflatten.patch.3d")
            with open(patch_path, "wb") as f:
                f.write(b"\x00" * 10)

            # Create only smoothwm surface (no fiducial)
            smoothwm_path = os.path.join(surf_dir, "lh.smoothwm")
            with open(smoothwm_path, "wb") as f:
                f.write(b"\x00" * 10)

            result = find_base_surface(patch_path)
            assert result == smoothwm_path

    def test_find_base_surface_rh_hemisphere(self):
        """Test finding base surface for right hemisphere."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mock FreeSurfer structure
            surf_dir = os.path.join(tmpdir, "sub-01", "surf")
            os.makedirs(surf_dir)

            # Create mock patch file
            patch_path = os.path.join(surf_dir, "rh.autoflatten.patch.3d")
            with open(patch_path, "wb") as f:
                f.write(b"\x00" * 10)

            # Create mock fiducial surface
            fiducial_path = os.path.join(surf_dir, "rh.fiducial")
            with open(fiducial_path, "wb") as f:
                f.write(b"\x00" * 10)

            result = find_base_surface(patch_path)
            assert result == fiducial_path

    def test_find_base_surface_not_found(self):
        """Test find_base_surface returns None when no surface found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create mock patch file in non-FreeSurfer directory
            patch_path = os.path.join(tmpdir, "lh.patch.3d")
            with open(patch_path, "wb") as f:
                f.write(b"\x00" * 10)

            result = find_base_surface(patch_path)
            assert result is None


# =============================================================================
# Tier 2: Additional Backend Tests
# =============================================================================


class TestCheckPyflattenAvailable:
    """Tests for _check_pyflatten_available function."""

    def test_returns_true_when_deps_available(self):
        """Test that function returns True when all deps are installed."""
        from autoflatten.backends.pyflatten import _check_pyflatten_available

        # These are core dependencies now, should always be available
        result = _check_pyflatten_available()
        assert result is True

    def test_check_requires_jax_igl_numba(self):
        """Test that the function checks for jax, igl, and numba.

        Note: This test cannot reliably verify import failure detection because
        Python's import system caches modules. Once jax/igl/numba are imported,
        they remain cached for the entire test session.
        """
        pytest.skip(
            "Cannot test import failure detection due to Python import caching. "
            "The _check_pyflatten_available function is validated by the "
            "test_returns_true_when_deps_available test when deps are present."
        )


class TestHemisphereDetection:
    """Tests for hemisphere detection from patch file paths."""

    def test_find_base_surface_extracts_correct_hemisphere(self):
        """Test that find_base_surface uses correct hemisphere prefix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            surf_dir = os.path.join(tmpdir, "sub-01", "surf")
            os.makedirs(surf_dir)

            # Create lh and rh fiducial files
            lh_fiducial = os.path.join(surf_dir, "lh.fiducial")
            rh_fiducial = os.path.join(surf_dir, "rh.fiducial")
            for f in [lh_fiducial, rh_fiducial]:
                with open(f, "wb") as fh:
                    fh.write(b"\x00" * 10)

            # Create lh patch
            lh_patch = os.path.join(surf_dir, "lh.patch.3d")
            with open(lh_patch, "wb") as f:
                f.write(b"\x00" * 10)

            # Should find lh.fiducial, not rh.fiducial
            result = find_base_surface(lh_patch)
            assert result == lh_fiducial


class TestBackendBaseClass:
    """Tests for the FlattenBackend abstract base class."""

    def test_backend_is_abstract(self):
        """Test that FlattenBackend cannot be instantiated directly."""
        # FlattenBackend has abstract methods, so direct instantiation should fail
        with pytest.raises(
            TypeError, match=r"Can't instantiate abstract class.*FlattenBackend"
        ):
            FlattenBackend()

    def test_pyflatten_inherits_from_base(self):
        """Test that PyflattenBackend inherits from FlattenBackend."""
        assert issubclass(PyflattenBackend, FlattenBackend)

    def test_freesurfer_inherits_from_base(self):
        """Test that FreeSurferBackend inherits from FlattenBackend."""
        assert issubclass(FreeSurferBackend, FlattenBackend)


class TestCoarseToFineBackend:
    """Tests for coarse_to_fine resolution in PyflattenBackend."""

    def test_coarse_to_fine_selects_presets(self):
        helper = TestPyflattenBackendConfigResolution()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_def = helper._capture_config(tmpdir, coarse_to_fine=True)
            assert cfg_def.coarse_to_fine.enabled is True
            assert cfg_def.kring.n_neighbors_per_ring == 12
            assert cfg_def.line_search.n_coarse_steps == 15
            assert [p.name for p in cfg_def.phases] == ["epoch_2", "epoch_3"]

            cfg_fast = helper._capture_config(
                tmpdir,
                coarse_to_fine=True,
                fast=True,
                n_neighbors_per_ring=8,
            )
            assert cfg_fast.coarse_to_fine.enabled is True
            assert cfg_fast.kring.n_neighbors_per_ring == 8
            assert cfg_fast.line_search.n_coarse_steps == 7
            assert cfg_fast.distance_optimal_scale.n_sources == 80
            assert [p.name for p in cfg_fast.phases] == ["epoch_3"]

            with pytest.warns(UserWarning, match="init_method='freesurfer'"):
                helper._capture_config(
                    tmpdir, coarse_to_fine=True, init_method="freesurfer"
                )

            cfg_json = helper._config_file(tmpdir)
            with pytest.warns(UserWarning, match="config_path"):
                helper._capture_config(
                    tmpdir, config_path=cfg_json, coarse_to_fine=True
                )


class TestRigaBackend:
    """Tests for the RigaBackend class and config/preset resolution."""

    def test_registry_and_metadata(self):
        """RIGA backend is registered, inherits FlattenBackend, and keeps DEFAULT_BACKEND."""
        assert DEFAULT_BACKEND == "pyflatten"
        assert issubclass(RigaBackend, FlattenBackend)
        backend = get_backend("riga")
        assert isinstance(backend, RigaBackend)
        assert backend.name == "riga"
        assert backend.is_available() is True
        assert "pip install" in backend.get_install_instructions().lower()

    def test_config_json_and_fast_preset(self):
        """RigaBackend resolves config JSON, --fast preset, and overrides cleanly."""
        from autoflatten.flatten import RigaConfig

        with tempfile.TemporaryDirectory() as tmpdir:
            patch_path = os.path.join(tmpdir, "lh.patch.3d")
            surface_path = os.path.join(tmpdir, "lh.fiducial")
            output_path = os.path.join(tmpdir, "lh.flat.patch.3d")
            for p in (patch_path, surface_path):
                with open(p, "wb") as f:
                    f.write(b"\x00" * 10)

            with mock.patch("autoflatten.flatten.RigaFlattener") as cls_def:
                RigaBackend().flatten(
                    patch_path, surface_path, output_path, verbose=False
                )
            cfg_def = cls_def.call_args[0][0]
            assert isinstance(cfg_def, RigaConfig)
            assert cfg_def.coarse_target_faces == 6500
            assert cfg_def.fine_k_ring == 5
            assert cfg_def.stage3_iters == 30

            with mock.patch("autoflatten.flatten.RigaFlattener") as cls_fast:
                RigaBackend().flatten(
                    patch_path, surface_path, output_path, verbose=False, fast=True
                )
            cfg_fast = cls_fast.call_args[0][0]
            assert cfg_fast.coarse_target_faces == 4500
            assert cfg_fast.fine_k_ring == 4
            assert cfg_fast.stage3_iters == 18

            cfg_path = os.path.join(tmpdir, "riga.json")
            RigaConfig(
                coarse_smacof_iters=100, stage3_area_weight=0.25, n_jobs=2
            ).to_json_file(cfg_path)
            with (
                mock.patch("autoflatten.flatten.RigaFlattener") as cls_json,
                mock.patch(
                    "autoflatten.backends.riga.configure_threading"
                ) as mock_thread,
            ):
                RigaBackend().flatten(
                    patch_path,
                    surface_path,
                    output_path,
                    verbose=False,
                    config_path=cfg_path,
                    stage3_iters=12,
                )
            cfg_json = cls_json.call_args[0][0]
            assert cfg_json.coarse_smacof_iters == 100
            assert cfg_json.stage3_area_weight == 0.25
            assert cfg_json.stage3_iters == 12
            assert cfg_json.n_jobs == 2
            mock_thread.assert_called_once_with(2)

            for explicit_jobs in (4, -1):
                with (
                    mock.patch("autoflatten.flatten.RigaFlattener") as cls_ov,
                    mock.patch(
                        "autoflatten.backends.riga.configure_threading"
                    ) as mock_thread_ov,
                ):
                    RigaBackend().flatten(
                        patch_path,
                        surface_path,
                        output_path,
                        verbose=False,
                        config_path=cfg_path,
                        n_jobs=explicit_jobs,
                    )
                assert cls_ov.call_args[0][0].n_jobs == explicit_jobs
                mock_thread_ov.assert_called_once_with(explicit_jobs)

            cfg_compat = RigaConfig.from_dict(
                {"legacy_unknown_key": 99, "stage3_iters": 15}
            )
            assert cfg_compat.stage3_iters == 15
