"""Tests for the modularized ``autoflatten.backend.freesurfer`` package."""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

import autoflatten.backend.freesurfer as fs_pkg
import autoflatten.backend.freesurfer._environment as fs_env
import autoflatten.backend.freesurfer.solver as fs_solver
from autoflatten.backend.freesurfer import (
    FreeSurferBackend,
    FreeSurferConfig,
    _infer_hemisphere_from_patch,
    _resolve_subject_id,
    _resolve_thread_count,
    check_freesurfer_environment,
    is_freesurfer_available,
    setup_freesurfer,
)
from autoflatten.backend.freesurfer.solver import (
    _build_mris_flatten_cmd,
    _format_default_output_name,
    _resolve_subject_dir,
)

_FREESURFER_DIR = Path(fs_pkg.__file__).resolve().parent
_EXPECTED_MODULES = ("__init__.py", "config.py", "_environment.py", "solver.py")


def _parse_module_ast(filename: str) -> ast.Module:
    """Parse a Python source file inside ``autoflatten.backend.freesurfer``.

    Parameters
    ----------
    filename : str
        File name relative to the ``freesurfer`` backend package directory.

    Returns
    -------
    ast.Module
        Parsed AST for the requested source module.
    """
    source = (_FREESURFER_DIR / filename).read_text(encoding="utf-8")
    return ast.parse(source, filename=str(_FREESURFER_DIR / filename))


def _has_numpy_section(docstring: str | None, *headers: str) -> bool:
    """Check whether a docstring contains any underlined NumPy section header.

    Parameters
    ----------
    docstring : str or None
        Docstring text extracted from a module, class, method, or function.
    *headers : str
        Section names such as ``"Parameters"``, ``"Attributes"``, or
        ``"Returns"``.

    Returns
    -------
    bool
        ``True`` if ``docstring`` is non-empty and includes at least one of the
        requested headers with its matching hyphen underline.
    """
    if not docstring:
        return False
    return any(f"{header}\n{'-' * len(header)}" in docstring for header in headers)


class TestFreeSurferModularStructure:
    """Verify modular structure, exports, decoupling, and docstrings."""

    def test_submodules_and_reexports(self):
        """Verify all submodules exist, expose ``__all__``, and share identities."""
        for filename in _EXPECTED_MODULES:
            assert (_FREESURFER_DIR / filename).is_file(), f"Missing {filename}"

        pkg = importlib.import_module("autoflatten.backend.freesurfer")
        cfg_mod = importlib.import_module("autoflatten.backend.freesurfer.config")
        env_mod = importlib.import_module("autoflatten.backend.freesurfer._environment")
        solver_mod = importlib.import_module("autoflatten.backend.freesurfer.solver")

        expected_exports = {
            pkg: [
                "FreeSurferBackend",
                "FreeSurferConfig",
                "check_freesurfer_environment",
                "is_freesurfer_available",
                "run_mris_flatten",
                "setup_freesurfer",
            ],
            cfg_mod: ["FreeSurferConfig"],
            env_mod: [
                "check_freesurfer_environment",
                "is_freesurfer_available",
                "setup_freesurfer",
            ],
            solver_mod: [
                "check_freesurfer_environment",
                "is_freesurfer_available",
                "run_mris_flatten",
                "setup_freesurfer",
            ],
        }
        for mod, expected_all in expected_exports.items():
            assert hasattr(mod, "__all__")
            assert mod.__all__ == expected_all
            for symbol in expected_all:
                assert hasattr(mod, symbol), f"{mod.__name__} missing {symbol}"

        for fn_name in (
            "check_freesurfer_environment",
            "is_freesurfer_available",
            "setup_freesurfer",
        ):
            env_fn = getattr(env_mod, fn_name)
            assert getattr(pkg, fn_name) is env_fn
            assert getattr(solver_mod, fn_name) is env_fn

        assert pkg.run_mris_flatten is solver_mod.run_mris_flatten
        assert pkg.FreeSurferConfig is cfg_mod.FreeSurferConfig

    def test_jax_free_and_project_decoupled(self):
        """Confirm zero JAX or ``autoflatten.project`` imports and no closures."""
        normal_code = (
            "import sys; "
            "import autoflatten.backend.freesurfer; "
            "import autoflatten.backend.freesurfer._environment; "
            "import autoflatten.backend.freesurfer.config; "
            "import autoflatten.backend.freesurfer.solver; "
            "assert 'jax' not in sys.modules; "
            "assert not any(m == 'jax' or m.startswith('jax.') for m in sys.modules)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", normal_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

        # Top-level autoflatten/__init__.py eagerly imports .project, so stub
        # package namespaces to verify freesurfer never imports autoflatten.project
        # or jax at runtime.
        isolated_code = (
            "import sys, types; "
            "from pathlib import Path; "
            f"root = Path({str(_FREESURFER_DIR.parent.parent)!r}); "
            "af = types.ModuleType('autoflatten'); "
            "af.__path__ = [str(root)]; "
            "af.__version__ = '0.0.0'; "
            "be = types.ModuleType('autoflatten.backend'); "
            "be.__path__ = [str(root / 'backend')]; "
            "sys.modules['autoflatten'] = af; "
            "sys.modules['autoflatten.backend'] = be; "
            "import autoflatten.backend.freesurfer; "
            "import autoflatten.backend.freesurfer._environment; "
            "import autoflatten.backend.freesurfer.config; "
            "import autoflatten.backend.freesurfer.solver; "
            "assert 'jax' not in sys.modules; "
            "assert not any(m == 'jax' or m.startswith('jax.') for m in sys.modules); "
            "assert 'autoflatten.project' not in sys.modules; "
            "assert not any("
            "m == 'autoflatten.project' or m.startswith('autoflatten.project.') "
            "for m in sys.modules)"
        )
        isolated_proc = subprocess.run(
            [sys.executable, "-c", isolated_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert isolated_proc.returncode == 0, (
            isolated_proc.stderr + isolated_proc.stdout
        )

        for py_file in sorted(_FREESURFER_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        name = alias.name
                        assert name != "jax" and not name.startswith("jax.")
                        assert name != "autoflatten.project"
                        assert not name.startswith("autoflatten.project.")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    parts = mod.split(".")
                    assert "jax" not in parts, f"{py_file.name}: {mod}"
                    assert "project" not in parts, f"{py_file.name}: {mod}"
                    if mod in ("", "autoflatten"):
                        imported = {alias.name for alias in node.names}
                        assert "jax" not in imported, f"{py_file.name}: jax"
                        assert "project" not in imported, f"{py_file.name}: project"
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for child in ast.iter_child_nodes(node):
                        for inner in ast.walk(child):
                            assert not isinstance(
                                inner, (ast.FunctionDef, ast.AsyncFunctionDef)
                            ), (
                                f"Nested closure {getattr(inner, 'name', '')} "
                                f"in {py_file.name}:{node.name}"
                            )

    def test_numpy_style_docstrings(self):
        """Verify module docstrings and NumPy section headers across all modules."""
        for filename in _EXPECTED_MODULES:
            tree = _parse_module_ast(filename)
            mod_doc = ast.get_docstring(tree)
            assert mod_doc and mod_doc.strip(), f"Missing module docstring: {filename}"

        assert _has_numpy_section(inspect.getdoc(FreeSurferConfig), "Attributes")
        assert _has_numpy_section(inspect.getdoc(FreeSurferConfig._presets), "Returns")

        assert _has_numpy_section(inspect.getdoc(FreeSurferBackend), "Attributes")
        assert _has_numpy_section(
            inspect.getdoc(FreeSurferBackend.is_available), "Returns"
        )
        assert _has_numpy_section(
            inspect.getdoc(FreeSurferBackend.get_install_instructions), "Returns"
        )
        assert _has_numpy_section(
            inspect.getdoc(FreeSurferBackend.validate_environment),
            "Parameters",
            "Attributes",
            "Returns",
            "Raises",
        )
        assert _has_numpy_section(
            inspect.getdoc(FreeSurferBackend._flatten_file), "Parameters"
        )
        assert _has_numpy_section(
            inspect.getdoc(FreeSurferBackend._flatten_file), "Returns"
        )

        for helper in (
            _infer_hemisphere_from_patch,
            _resolve_subject_id,
            _resolve_thread_count,
        ):
            doc = inspect.getdoc(helper)
            assert _has_numpy_section(doc, "Parameters"), helper.__name__
            assert _has_numpy_section(doc, "Returns"), helper.__name__

        env_tree = _parse_module_ast("_environment.py")
        env_funcs = [
            node.name for node in env_tree.body if isinstance(node, ast.FunctionDef)
        ]
        assert set(env_funcs) >= {
            "is_freesurfer_available",
            "_parse_freesurfer_version",
            "check_freesurfer_environment",
            "_discover_freesurfer_home",
            "_source_setup_script",
            "setup_freesurfer",
        }
        for fn_name in env_funcs:
            fn_obj = getattr(fs_env, fn_name)
            doc = inspect.getdoc(fn_obj)
            assert _has_numpy_section(doc, "Parameters", "Returns"), fn_name
            sig = inspect.signature(fn_obj)
            if sig.parameters:
                assert _has_numpy_section(doc, "Parameters"), fn_name
            if fn_name != "_source_setup_script":
                assert _has_numpy_section(doc, "Returns"), fn_name

        solver_tree = _parse_module_ast("solver.py")
        solver_funcs = [
            node.name for node in solver_tree.body if isinstance(node, ast.FunctionDef)
        ]
        assert set(solver_funcs) >= {
            "_build_mris_flatten_cmd",
            "_resolve_subject_dir",
            "_create_temp_surf_directory",
            "_run_command",
            "_format_default_output_name",
            "_remove_existing_outputs",
            "_cleanup_temp_directory",
            "run_mris_flatten",
        }
        for fn_name in solver_funcs:
            fn_obj = getattr(fs_solver, fn_name)
            doc = inspect.getdoc(fn_obj)
            assert _has_numpy_section(doc, "Parameters"), fn_name
            if fn_name not in ("_remove_existing_outputs", "_cleanup_temp_directory"):
                assert _has_numpy_section(doc, "Returns"), fn_name


class TestFreeSurferEnvironmentAndWrapper:
    """Test config, environment probing/setup, helpers, and backend wrapper."""

    def test_freesurfer_config_presets_json_and_overrides(self, tmp_path):
        """Test ``FreeSurferConfig`` presets, JSON roundtrip, and overrides."""
        assert FreeSurferConfig.available_presets() == ("default", "fast")

        default_cfg = FreeSurferConfig.from_preset("default")
        assert default_cfg.subject is None
        assert default_cfg.seed == 0
        assert default_cfg.distances == (15, 80)
        assert default_cfg.n_iterations == 200
        assert default_cfg.dilate == 1
        assert default_cfg.passes == 1
        assert default_cfg.tol == pytest.approx(0.005)
        assert default_cfg.debug is False

        fast_cfg = FreeSurferConfig.from_preset("fast")
        assert fast_cfg.distances == (10, 40)
        assert fast_cfg.n_iterations == 100
        assert fast_cfg.dilate == 1
        assert fast_cfg.passes == 1

        with pytest.raises(ValueError, match="Unknown preset"):
            FreeSurferConfig.from_preset("invalid_preset")

        custom = fast_cfg.with_overrides(
            ["subject=sub-01", "seed=7", "distances=12,48", "debug=true"]
        )
        assert custom.subject == "sub-01"
        assert custom.seed == 7
        assert custom.distances == (12, 48)
        assert isinstance(custom.distances, tuple)
        assert custom.debug is True
        # Original config instance stays unmodified
        assert fast_cfg.distances == (10, 40)
        assert fast_cfg.debug is False

        json_str = custom.to_json()
        reloaded_str = FreeSurferConfig.from_json(json_str)
        assert reloaded_str.to_dict() == custom.to_dict()
        assert reloaded_str.distances == (12, 48)

        json_file = tmp_path / "freesurfer_cfg.json"
        custom.to_json_file(json_file)
        reloaded_file = FreeSurferConfig.from_json_file(json_file)
        assert reloaded_file.to_dict() == custom.to_dict()

        with pytest.raises(ValueError, match="Unknown"):
            default_cfg.with_overrides(["nonexistent_option=1"], strict=True)

    def test_is_freesurfer_available(self, monkeypatch):
        """Test ``is_freesurfer_available`` success and subprocess failure paths."""
        seen_calls: list[tuple[list[str], dict[str, object]]] = []

        def fake_run_ok(cmd, **kwargs):
            seen_calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, 0, stdout=b"7.4.1\n", stderr=b"")

        monkeypatch.setattr(fs_env.subprocess, "run", fake_run_ok)
        assert is_freesurfer_available() is True
        assert seen_calls == [
            (["mri_info", "--version"], {"capture_output": True, "check": False})
        ]

        def raise_not_found(*args, **kwargs):
            raise FileNotFoundError("mri_info not found")

        monkeypatch.setattr(fs_env.subprocess, "run", raise_not_found)
        assert is_freesurfer_available() is False

        def raise_subprocess_err(*args, **kwargs):
            raise subprocess.SubprocessError("execution failed")

        monkeypatch.setattr(fs_env.subprocess, "run", raise_subprocess_err)
        assert is_freesurfer_available() is False

    def test_check_freesurfer_environment(self, monkeypatch, capsys):
        """Test all environment checks and version branches."""
        monkeypatch.delenv("FREESURFER_HOME", raising=False)
        monkeypatch.setenv("SUBJECTS_DIR", "/tmp/subjects")
        ok, env_vars = check_freesurfer_environment(verbose=True)
        assert ok is False
        assert env_vars == {"FREESURFER_HOME": None, "SUBJECTS_DIR": "/tmp/subjects"}
        assert "FREESURFER_HOME" in capsys.readouterr().out

        monkeypatch.setenv("FREESURFER_HOME", "/opt/freesurfer")
        monkeypatch.delenv("SUBJECTS_DIR", raising=False)
        ok, env_vars = check_freesurfer_environment(verbose=True)
        assert ok is False
        assert env_vars == {"FREESURFER_HOME": "/opt/freesurfer", "SUBJECTS_DIR": None}
        assert "SUBJECTS_DIR" in capsys.readouterr().out

        monkeypatch.setenv("SUBJECTS_DIR", "/tmp/subjects")
        monkeypatch.setattr(shutil, "which", lambda _cmd: None)
        ok, env_vars = check_freesurfer_environment(verbose=True)
        assert ok is False
        assert env_vars == {
            "FREESURFER_HOME": "/opt/freesurfer",
            "SUBJECTS_DIR": "/tmp/subjects",
        }
        assert "mris_flatten not found" in capsys.readouterr().out

        monkeypatch.setattr(shutil, "which", lambda cmd: f"/opt/freesurfer/bin/{cmd}")

        # Version 6.0.0 rejected
        monkeypatch.setattr(
            fs_env.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0],
                0,
                stdout="freesurfer-linux-centos7_x86_64-6.0.0-2beb96c\n",
                stderr="",
            ),
        )
        ok, _ = check_freesurfer_environment(verbose=True)
        assert ok is False
        assert "below 7.0" in capsys.readouterr().out

        # Version 7.4.1 accepted
        monkeypatch.setattr(
            fs_env.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0],
                0,
                stdout="freesurfer-linux-ubuntu22_x86_64-7.4.1-7a9b\n",
                stderr="",
            ),
        )
        ok, env_vars = check_freesurfer_environment(verbose=True)
        assert ok is True
        assert env_vars == {
            "FREESURFER_HOME": "/opt/freesurfer",
            "SUBJECTS_DIR": "/tmp/subjects",
        }
        assert "7.4.1" in capsys.readouterr().out

        # Unrecognized version (non-zero returncode) warns and passes
        monkeypatch.setattr(
            fs_env.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 1, stdout="", stderr="unknown"
            ),
        )
        ok, _ = check_freesurfer_environment(verbose=True)
        assert ok is True
        assert "Could not determine FreeSurfer version" in capsys.readouterr().out

        # Unrecognized version text with zero returncode also passes
        monkeypatch.setattr(
            fs_env.subprocess,
            "run",
            lambda *args, **kwargs: subprocess.CompletedProcess(
                args[0], 0, stdout="freesurfer-dev-snapshot\n", stderr=""
            ),
        )
        ok, _ = check_freesurfer_environment(verbose=False)
        assert ok is True
        assert capsys.readouterr().out == ""

        # Missing mri_info executable rejected
        def raise_missing(*args, **kwargs):
            raise FileNotFoundError("mri_info missing")

        monkeypatch.setattr(fs_env.subprocess, "run", raise_missing)
        ok, _ = check_freesurfer_environment(verbose=True)
        assert ok is False
        assert "mri_info not found" in capsys.readouterr().out

    def test_setup_freesurfer(self, tmp_path, monkeypatch, capsys):
        """Test ``setup_freesurfer`` path discovery, setup sourcing, and failure."""
        missing_home = tmp_path / "no_freesurfer"
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("FREESURFER_HOME", None)
            os.environ.pop("SUBJECTS_DIR", None)
            assert setup_freesurfer(freesurfer_home=str(missing_home)) is False
        assert "FreeSurfer installation not found" in capsys.readouterr().out

        with monkeypatch.context() as mp:
            mp.setattr(fs_env.os.path, "exists", lambda _p: False)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("FREESURFER_HOME", None)
                assert setup_freesurfer() is False

        fs_home = tmp_path / "freesurfer_741"
        fs_bin = fs_home / "bin"
        fs_bin.mkdir(parents=True)
        (fs_home / "SetUpFreeSurfer.sh").write_text(
            "#!/bin/bash\nexport SUBJECTS_DIR=/ignored/from/setup\n",
            encoding="utf-8",
        )
        explicit_subjects = tmp_path / "explicit_subjects"

        def fake_check_output(cmd, **kwargs):
            if kwargs.get("shell"):
                return (
                    b"SUBJECTS_DIR=/wrong/from/script\n"
                    b"FREESURFER_TEST_TOKEN=sourced_value\n"
                )
            assert cmd == ["mri_info", "--version"]
            return b"freesurfer-7.4.1\n"

        monkeypatch.setattr(fs_env.subprocess, "check_output", fake_check_output)

        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False):
            os.environ.pop("FREESURFER_HOME", None)
            os.environ.pop("SUBJECTS_DIR", None)
            os.environ.pop("FREESURFER_TEST_TOKEN", None)

            ok = setup_freesurfer(
                freesurfer_home=str(fs_home),
                subjects_dir=str(explicit_subjects),
            )
            assert ok is True
            assert explicit_subjects.is_dir()
            assert os.environ["FREESURFER_HOME"] == str(fs_home)
            assert os.environ["SUBJECTS_DIR"] == str(explicit_subjects)
            assert os.environ["FREESURFER_TEST_TOKEN"] == "sourced_value"
            assert os.environ["PATH"].startswith(f"{fs_bin}:")

        # Default location discovery when freesurfer_home=None and FREESURFER_HOME unset
        monkeypatch.setattr(fs_env, "_DEFAULT_FREESURFER_LOCATIONS", (str(fs_home),))
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False):
            os.environ.pop("FREESURFER_HOME", None)
            os.environ.pop("SUBJECTS_DIR", None)
            ok = setup_freesurfer()
            assert ok is True
            assert os.environ["FREESURFER_HOME"] == str(fs_home)
            assert os.environ["SUBJECTS_DIR"] == str(fs_home / "subjects")

        # Sourcing error continues, while missing mri_info returns False
        def fake_fail_both(cmd, **kwargs):
            if kwargs.get("shell"):
                raise subprocess.CalledProcessError(1, cmd)
            raise FileNotFoundError("mri_info")

        monkeypatch.setattr(fs_env.subprocess, "check_output", fake_fail_both)
        with mock.patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False):
            ok = setup_freesurfer(
                freesurfer_home=str(fs_home),
                subjects_dir=str(explicit_subjects),
            )
            assert ok is False
        out = capsys.readouterr().out
        assert "Failed to source" in out
        assert "FreeSurfer setup incomplete" in out

    def test_package_and_solver_helpers(self, tmp_path, monkeypatch):
        """Test patch/subject/thread, command builder, and output-name helpers."""
        assert _infer_hemisphere_from_patch("/data/lh.cortex.patch.3d") == "lh"
        assert _infer_hemisphere_from_patch("/data/rh.autoflatten.patch.3d") == "rh"
        with pytest.raises(ValueError, match="Cannot determine hemisphere"):
            _infer_hemisphere_from_patch("/data/cortex.patch.3d")

        surf_path = tmp_path / "sub-07" / "surf" / "lh.fiducial"
        surf_path.parent.mkdir(parents=True)
        surf_path.write_text("surf", encoding="utf-8")
        assert (
            _resolve_subject_id(
                str(surf_path), subject="sub-explicit", config_subject="sub-cfg"
            )
            == "sub-explicit"
        )
        assert (
            _resolve_subject_id(str(surf_path), subject=None, config_subject="sub-cfg")
            == "sub-cfg"
        )
        assert (
            _resolve_subject_id(str(surf_path), subject=None, config_subject=None)
            == "sub-07"
        )
        bad_surf = tmp_path / "other" / "lh.fiducial"
        bad_surf.parent.mkdir(parents=True)
        bad_surf.write_text("surf", encoding="utf-8")
        with pytest.raises(ValueError, match="Cannot infer subject"):
            _resolve_subject_id(str(bad_surf), subject=None, config_subject=None)

        assert _resolve_thread_count(4) == 4
        monkeypatch.setattr(os, "cpu_count", lambda: 8)
        assert _resolve_thread_count(-1) == 8
        assert _resolve_thread_count(0) == 8
        monkeypatch.setattr(os, "cpu_count", lambda: None)
        assert _resolve_thread_count(-1) == 1

        assert _build_mris_flatten_cmd() == ["mris_flatten"]
        cmd = _build_mris_flatten_cmd(
            seed=42,
            threads=8,
            distances=(12, 48),
            n=150,
            dilate=2,
            passes=3,
            tol=0.01,
            extra_params={
                "w": None,
                "v": True,
                "omit_flag": False,
                "scale_list": [1, 2],
                "pair_tuple": (3, 4),
                "custom_val": 5,
            },
        )
        assert cmd == [
            "mris_flatten",
            "-seed",
            "42",
            "-threads",
            "8",
            "-distances",
            "12",
            "48",
            "-n",
            "150",
            "-dilate",
            "2",
            "-p",
            "3",
            "-tol",
            "0.01",
            "-w",
            "-v",
            "-scale_list",
            "1",
            "2",
            "-pair_tuple",
            "3",
            "4",
            "-custom_val",
            "5",
        ]
        assert "-omit_flag" not in cmd

        assert (
            _format_default_output_name("lh", (15, 80), 200, 1, 1, 0)
            == "lh.autoflatten_distances1580_n200_dilate1_seed0.flat.patch.3d"
        )
        assert (
            _format_default_output_name("rh", (5, 20), 100, 2, 3, 7)
            == "rh.autoflatten_distances0520_n100_dilate2_passes3_seed7.flat.patch.3d"
        )

        subjects_root = tmp_path / "subjects_root"
        subj_surf = subjects_root / "sub-01" / "surf"
        subj_surf.mkdir(parents=True)
        assert _resolve_subject_dir("sub-01", str(subjects_root)) == str(subj_surf)
        monkeypatch.setenv("SUBJECTS_DIR", str(subjects_root))
        assert _resolve_subject_dir("sub-01") == str(subj_surf)
        with pytest.raises(FileNotFoundError, match="Subject surf directory not found"):
            _resolve_subject_dir("missing_subject")
        monkeypatch.delenv("SUBJECTS_DIR", raising=False)
        with pytest.raises(ValueError, match="SUBJECTS_DIR"):
            _resolve_subject_dir("sub-01")

    def test_backend_validate_environment_and_flatten_file(
        self, tmp_path, monkeypatch, capsys
    ):
        """Test ``FreeSurferBackend.validate_environment`` and ``_flatten_file``."""
        backend = FreeSurferBackend()

        monkeypatch.setattr(
            fs_pkg,
            "check_freesurfer_environment",
            lambda verbose=True: (
                False,
                {"FREESURFER_HOME": None, "SUBJECTS_DIR": None},
            ),
        )
        with pytest.raises(RuntimeError) as exc_info:
            backend.validate_environment()
        err_msg = str(exc_info.value)
        assert "FreeSurfer environment is not properly set up." in err_msg
        assert backend.get_install_instructions() in err_msg

        monkeypatch.setattr(
            fs_pkg,
            "check_freesurfer_environment",
            lambda verbose=True: (
                True,
                {"FREESURFER_HOME": "/fs", "SUBJECTS_DIR": "/s"},
            ),
        )
        assert backend.validate_environment() is None

        recorded_calls: list[dict[str, object]] = []

        def fake_run_mris_flatten(**kwargs):
            recorded_calls.append(kwargs)
            return os.path.join(kwargs["output_dir"], kwargs["output_name"])

        monkeypatch.setattr(fs_pkg, "run_mris_flatten", fake_run_mris_flatten)

        surf_path = tmp_path / "sub-99" / "surf" / "rh.fiducial"
        surf_path.parent.mkdir(parents=True)
        surf_path.write_text("surf", encoding="utf-8")
        patch_path = tmp_path / "rh.autoflatten.patch.3d"
        patch_path.write_text("patch", encoding="utf-8")
        out_dir = tmp_path / "outputs"
        out_path = out_dir / "rh.custom.flat.patch.3d"

        cfg = FreeSurferConfig(
            n_jobs=4,
            seed=11,
            distances=(12, 48),
            n_iterations=120,
            dilate=2,
            passes=3,
            tol=0.01,
            overwrite=False,
            debug=True,
            verbose=True,
        )
        res = backend._flatten_file(
            str(patch_path),
            str(surf_path),
            str(out_path),
            cfg,
        )
        assert res == {}
        assert len(recorded_calls) == 1
        assert recorded_calls[0] == {
            "subject": "sub-99",
            "hemi": "rh",
            "patch_file": str(patch_path),
            "output_dir": str(out_dir),
            "output_name": "rh.custom.flat.patch.3d",
            "seed": 11,
            "threads": 4,
            "distances": (12, 48),
            "n": 120,
            "dilate": 2,
            "passes": 3,
            "tol": 0.01,
            "overwrite": False,
            "debug": True,
        }
        stdout = capsys.readouterr().out
        assert "Subject: sub-99" in stdout
        assert "Hemisphere: rh" in stdout

        monkeypatch.setattr(fs_pkg, "is_freesurfer_available", lambda: True)
        assert backend.is_available() is True
        monkeypatch.setattr(fs_pkg, "is_freesurfer_available", lambda: False)
        assert backend.is_available() is False

        # Explicit subject argument and n_jobs=-1 thread count resolution
        monkeypatch.setattr(os, "cpu_count", lambda: 6)
        cfg_auto = FreeSurferConfig(n_jobs=-1, verbose=False)
        backend._flatten_file(
            str(patch_path),
            str(surf_path),
            str(out_path),
            cfg_auto,
            subject="sub-override",
        )
        assert len(recorded_calls) == 2
        assert recorded_calls[1]["subject"] == "sub-override"
        assert recorded_calls[1]["threads"] == 6

        # config.subject fallback when surface_path is outside surf/
        flat_surf = tmp_path / "rh.white"
        flat_surf.write_text("surf", encoding="utf-8")
        cfg_subj = FreeSurferConfig(subject="sub-from-cfg", n_jobs=2, verbose=False)
        backend._flatten_file(
            str(patch_path),
            str(flat_surf),
            str(out_path),
            cfg_subj,
        )
        assert len(recorded_calls) == 3
        assert recorded_calls[2]["subject"] == "sub-from-cfg"
        assert recorded_calls[2]["threads"] == 2

    def test_run_command_and_missing_output_logs(self, tmp_path, monkeypatch):
        """Test ``_run_command``, relative symlinks, and missing output log saving."""
        log_file = tmp_path / "cmd.log"

        def fake_subproc_run(cmd, **kwargs):
            assert kwargs["errors"] == "replace"
            assert kwargs["check"] is False
            return subprocess.CompletedProcess(
                cmd, returncode=3, stdout="out line\n", stderr="err line\n"
            )

        monkeypatch.setattr(fs_solver.subprocess, "run", fake_subproc_run)
        rc = fs_solver._run_command(
            ["echo", "hi"], cwd=str(tmp_path), log_path=str(log_file)
        )
        assert rc == 3
        assert log_file.read_text(encoding="utf-8") == "out line\nerr line\n"

        # Relative SUBJECTS_DIR produces absolute working symlinks inside temp_root
        rel_subjects = tmp_path / "rel_subj"
        surf_dir = rel_subjects / "sub-01" / "surf"
        surf_dir.mkdir(parents=True)
        orig_white = surf_dir / "lh.white"
        orig_white.write_text("white", encoding="utf-8")
        monkeypatch.chdir(tmp_path)
        temp_root = tmp_path / "isolated_tmp"
        temp_root.mkdir()
        temp_surf = fs_solver._create_temp_surf_directory(
            "sub-01", str(Path("rel_subj") / "sub-01" / "surf"), str(temp_root)
        )
        linked = Path(temp_surf) / "lh.white"
        assert linked.is_symlink()
        assert Path(os.readlink(linked)).is_absolute()
        assert linked.read_text(encoding="utf-8") == "white"

        # run_mris_flatten copies temp log even if exit=0 but flat output missing
        patch_file = tmp_path / "lh.cortex.patch.3d"
        patch_file.write_text("patch", encoding="utf-8")
        out_dir = tmp_path / "out_missing"
        monkeypatch.setenv("SUBJECTS_DIR", str(rel_subjects))

        def fake_empty_run(cmd, cwd, log_path, env=None):
            Path(log_path).write_text("completed without output\n", encoding="utf-8")
            return 0

        monkeypatch.setattr(fs_solver, "_run_command", fake_empty_run)
        with pytest.raises(RuntimeError, match="output file not found"):
            fs_solver.run_mris_flatten(
                subject="sub-01",
                hemi="lh",
                patch_file=str(patch_file),
                output_dir=str(out_dir),
                output_name="lh.missing.flat.patch.3d",
            )
        saved_log = out_dir / "lh.missing.flat.patch.log"
        assert saved_log.is_file()
        assert "completed without output" in saved_log.read_text(encoding="utf-8")

    def test_backend_flatten_end_to_end_mocked(self, tmp_path, monkeypatch):
        """Test ``FreeSurferBackend.flatten`` end-to-end with mocked runner."""
        import nibabel as nib
        import numpy as np

        from autoflatten.io import write_patch

        backend = FreeSurferBackend()
        monkeypatch.setattr(backend, "validate_environment", lambda: None)

        verts = np.array(
            [
                [0.0, 0.0, 0.0],
                [10.0, 0.0, 0.0],
                [10.0, 10.0, 0.0],
                [0.0, 10.0, 1.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        orig_idx = np.arange(len(verts), dtype=np.int32)

        surf_path = tmp_path / "sub-08" / "surf" / "lh.fiducial"
        surf_path.parent.mkdir(parents=True)
        nib.freesurfer.write_geometry(str(surf_path), verts, faces)

        patch_path = tmp_path / "lh.autoflatten.patch.3d"
        write_patch(str(patch_path), verts, orig_idx)
        out_path = tmp_path / "out" / "lh.autoflatten.flat.patch.3d"

        seen_kwargs: dict[str, object] = {}

        def fake_runner(**kwargs):
            seen_kwargs.update(kwargs)
            out = Path(kwargs["output_dir"]) / kwargs["output_name"]
            out.parent.mkdir(parents=True, exist_ok=True)
            flat_verts = np.column_stack([verts[:, :2], np.zeros(len(verts))])
            write_patch(str(out), flat_verts, orig_idx)
            return str(out)

        monkeypatch.setattr(fs_pkg, "run_mris_flatten", fake_runner)
        result = backend.flatten(
            str(patch_path),
            str(surf_path),
            str(out_path),
            preset="fast",
            save_metrics=True,
        )
        assert seen_kwargs["distances"] == (10, 40)
        assert seen_kwargs["n"] == 100
        assert os.fspath(result) == str(out_path)
        assert out_path.is_file()
        assert result.skipped is False
        assert result.metrics_tsv_path is not None
        assert Path(result.metrics_tsv_path).is_file()
        assert result.metrics_json_path is not None
        assert Path(result.metrics_json_path).is_file()
