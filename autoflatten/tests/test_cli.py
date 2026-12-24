"""Tests for the unified, backend-agnostic autoflatten CLI."""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from unittest import mock

import pytest

from autoflatten.backend.base import FlattenResult
from autoflatten.backend.riga import RigaBackend, RigaConfig
from autoflatten.cli import (
    _resolve_snapshot_path,
    add_common_args,
    add_flatten_args,
    add_projection_args,
    main,
)
from autoflatten.project import ProjectionResult


class TestArgumentParsers:
    """Tests for unified CLI parser builders and legacy flag removal."""

    def test_add_projection_args(self):
        parser = argparse.ArgumentParser()
        add_projection_args(parser)
        args = parser.parse_args(
            ["--template-file", "/tmp/tpl.json", "--refine-geodesic"]
        )
        assert args.template_file == "/tmp/tpl.json"
        assert args.refine_geodesic is True

    def test_add_flatten_args_unified(self):
        parser = argparse.ArgumentParser()
        add_flatten_args(parser)

        args = parser.parse_args(
            [
                "--backend",
                "pyflatten-c2f",
                "--preset",
                "fast",
                "--backend-config",
                "/tmp/cfg.json",
                "--set",
                "kring.k_ring=5",
                "--set",
                "verbose=false",
                "--n-cores",
                "4",
                "--save-snapshots",
                "/tmp/snaps.npz",
                "--snapshot-every",
                "5",
                "--no-metrics",
            ]
        )
        assert args.backend == "pyflatten_c2f"
        assert args.preset == "fast"
        assert args.backend_config == "/tmp/cfg.json"
        assert args.backend_overrides == ["kring.k_ring=5", "verbose=false"]
        assert args.n_cores == 4
        assert args.snapshot_path == "/tmp/snaps.npz"
        assert args.snapshot_every == 5
        assert args.no_metrics is True

        # Bare --save-snapshots without argument maps to AUTO
        args_auto = parser.parse_args(["--save-snapshots"])
        assert args_auto.snapshot_path == "AUTO"

    def test_legacy_backend_specific_flags_rejected(self):
        parser = argparse.ArgumentParser()
        add_flatten_args(parser)
        for legacy_flag in (
            ["--pyflatten-config", "a.json"],
            ["--riga-config", "b.json"],
            ["--k-ring", "7"],
            ["--distances", "15", "80"],
            ["--fast"],
        ):
            with pytest.raises(SystemExit):
                parser.parse_args(legacy_flag)

    def test_add_common_args(self):
        parser = argparse.ArgumentParser()
        add_common_args(parser)
        args = parser.parse_args(
            [
                "--output-dir",
                "/tmp/out",
                "--overwrite",
                "--hemispheres",
                "lh",
                "--parallel",
                "--no-report",
            ]
        )
        assert args.output_dir == "/tmp/out"
        assert args.overwrite is True
        assert args.hemispheres == "lh"
        assert args.parallel is True
        assert args.no_report is True

    def test_resolve_snapshot_path(self, tmp_path):
        flat = str(tmp_path / "lh.autoflatten.flat.patch.3d")
        assert _resolve_snapshot_path(None, flat) is None
        assert _resolve_snapshot_path("AUTO", flat) == str(
            tmp_path / "lh.autoflatten.snapshots.npz"
        )
        custom = str(tmp_path / "snaps.npz")
        assert _resolve_snapshot_path(custom, flat, hemi="lh", multi_hemi=True) == str(
            tmp_path / "lh.snaps.npz"
        )


class TestDeBranchedCLIStructure:
    """Verify cli.py has zero backend-specific conditional branches."""

    def test_no_backend_name_branches_in_cli(self):
        import autoflatten.cli as cli_mod

        src = Path(cli_mod.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        backend_names = {
            "pyflatten",
            "pyflatten_c2f",
            "pyflatten-c2f",
            "riga",
            "freesurfer",
        }

        for node in ast.walk(tree):
            if isinstance(node, ast.Compare):
                text = ast.unparse(node)
                if "backend" in text:
                    for bname in backend_names:
                        assert (
                            bname not in text
                        ), f"Backend branch found in cli.py: {text}"


class TestCLICommands:
    """End-to-end mocked dispatch tests for every CLI subcommand."""

    def test_help_and_implicit_run(self, capsys):
        with mock.patch.object(sys, "argv", ["autoflatten"]):
            assert main() == 1
        captured = capsys.readouterr()
        assert "autoflatten" in captured.out or "usage" in captured.out.lower()

        with mock.patch.object(sys, "argv", ["autoflatten", "/nonexistent/sub"]):
            assert main() == 1

    def test_cmd_run_full_pipeline_unified(self, tmp_path):
        sub_dir = tmp_path / "sub-01"
        surf_dir = sub_dir / "surf"
        surf_dir.mkdir(parents=True)
        fid = surf_dir / "lh.fiducial"
        fid.write_text("dummy")

        patch_file = surf_dir / "lh.autoflatten.patch.3d"
        flat_file = surf_dir / "lh.autoflatten.flat.patch.3d"

        fake_be = RigaBackend()
        fake_res = FlattenResult(
            output_path=str(flat_file),
            backend="riga",
            preset="fast",
            config=RigaConfig.from_preset("fast"),
            metrics={"n_flipped": 0},
            elapsed_seconds=1.2,
        )

        with (
            mock.patch("autoflatten.cli.project_hemisphere") as mock_proj,
            mock.patch("autoflatten.cli.get_backend", return_value=fake_be) as mock_gb,
            mock.patch.object(
                RigaBackend, "flatten", return_value=fake_res
            ) as mock_flat,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    str(sub_dir),
                    "--hemispheres",
                    "lh",
                    "--backend",
                    "riga",
                    "--preset",
                    "fast",
                    "--set",
                    "coarse_target_faces=3500",
                    "--n-cores",
                    "2",
                    "--no-report",
                ],
            ),
        ):
            mock_proj.return_value = ProjectionResult(
                patch_path=str(patch_file),
                subject="sub-01",
                hemi="lh",
                elapsed_seconds=0.3,
            )
            rc = main()

        assert rc == 0
        mock_gb.assert_called_with("riga")
        mock_proj.assert_called_once()
        mock_flat.assert_called_once()
        _, kwargs = mock_flat.call_args
        assert kwargs["preset"] == "fast"
        assert kwargs["overrides"] == ["coarse_target_faces=3500"]
        assert kwargs["n_jobs"] == 2
        assert kwargs["save_metrics"] is True

    def test_cmd_flatten_with_backend_config_and_set(self, tmp_path):
        surf_dir = tmp_path / "sub-02" / "surf"
        surf_dir.mkdir(parents=True)
        patch = surf_dir / "lh.autoflatten.patch.3d"
        fid = surf_dir / "lh.fiducial"
        out_flat = surf_dir / "lh.custom.flat.patch.3d"
        patch.write_text("p")
        fid.write_text("s")

        cfg_json = tmp_path / "riga.json"
        cfg_json.write_text(json.dumps({"stage3_iters": 12}))

        fake_res = FlattenResult(
            output_path=str(out_flat),
            backend="riga",
            preset="default",
            config=RigaConfig(stage3_iters=12, fine_k_ring=4),
            metrics={},
            elapsed_seconds=0.5,
        )

        with (
            mock.patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            mock.patch.object(
                RigaBackend, "flatten", return_value=fake_res
            ) as mock_flat,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "flatten",
                    str(patch),
                    "-o",
                    str(out_flat),
                    "--backend",
                    "riga",
                    "--backend-config",
                    str(cfg_json),
                    "--set",
                    "fine_k_ring=4",
                    "--no-metrics",
                    "--no-report",
                ],
            ),
        ):
            rc = main()

        assert rc == 0
        _, kwargs = mock_flat.call_args
        assert kwargs["config"] == str(cfg_json)
        assert kwargs["overrides"] == ["fine_k_ring=4"]
        assert kwargs["save_metrics"] is False

    def test_cmd_project_and_parallel_core_splitting(self, tmp_path):
        sub_dir = tmp_path / "sub-03"
        (sub_dir / "surf").mkdir(parents=True)

        with mock.patch("autoflatten.cli.project_hemisphere") as mock_proj:
            mock_proj.side_effect = lambda s, h, **kw: ProjectionResult(
                patch_path=str(sub_dir / "surf" / f"{h}.autoflatten.patch.3d"),
                subject="sub-03",
                hemi=h,
            )
            with mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "project",
                    str(sub_dir),
                    "--hemispheres",
                    "lh",
                    "--no-report",
                ],
            ):
                assert main() == 0
            mock_proj.assert_called_once()

        # Verify --parallel splits n_cores across 2 hemispheres when invoking executor
        class _FakeFuture:
            def __init__(self, val):
                self._val = val

            def result(self):
                return self._val

        captured_n_jobs = []

        class _FakeExecutor:
            def __init__(self, max_workers=None):
                self.max_workers = max_workers

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def submit(self, fn, *args, **kwargs):
                captured_n_jobs.append(kwargs["n_jobs"])
                return _FakeFuture(
                    {
                        "hemi": args[1],
                        "patch_path": "p",
                        "flat_path": "f",
                        "base_surface_path": "s",
                        "backend": "riga",
                        "backend_params": {},
                        "elapsed_time": 0.1,
                    }
                )

        with (
            mock.patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            mock.patch("autoflatten.cli.ProcessPoolExecutor", _FakeExecutor),
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    str(sub_dir),
                    "--backend",
                    "riga",
                    "--parallel",
                    "--n-cores",
                    "8",
                    "--no-report",
                ],
            ),
        ):
            assert main() == 0
        assert captured_n_jobs == [4, 4]

    def test_cmd_plot_render_and_edit_backend(self, tmp_path):
        sub_dir = tmp_path / "sub-04"
        surf_dir = sub_dir / "surf"
        surf_dir.mkdir(parents=True)
        flat = surf_dir / "lh.autoflatten.flat.patch.3d"
        patch = surf_dir / "lh.autoflatten.patch.3d"
        inf = surf_dir / "lh.inflated"
        snaps = tmp_path / "snaps.npz"
        for p in (flat, patch, inf, snaps):
            p.write_text("x")

        with (
            mock.patch(
                "autoflatten.cli.plot_patch", return_value=str(tmp_path / "lh.png")
            ),
            mock.patch("sys.argv", ["autoflatten", "plot-flatmap", str(flat)]),
        ):
            assert main() == 0

        with (
            mock.patch(
                "autoflatten.cli.plot_projection",
                return_value=str(tmp_path / "proj.png"),
            ),
            mock.patch("sys.argv", ["autoflatten", "plot-projection", str(patch)]),
        ):
            assert main() == 0

        with (
            mock.patch("autoflatten.animation.render_snapshot_frames", return_value=[]),
            mock.patch("sys.argv", ["autoflatten", "render-snapshots", str(snaps)]),
        ):
            assert main() == 0

        with (
            mock.patch(
                "autoflatten.gui.server.run_gui_server", return_value=0
            ) as mock_gui,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "edit",
                    str(sub_dir),
                    "--backend",
                    "pyflatten",
                    "--no-browser",
                ],
            ),
        ):
            assert main() == 0
        assert mock_gui.call_args.kwargs["backend"] == "pyflatten"

    def test_pr91_cli_set_overrides_flatten_overwrite_and_report_base_surface(
        self, tmp_path
    ):
        from autoflatten.cli import _resolve_base_surface_for_hemi

        surf_dir = tmp_path / "sub-05" / "surf"
        surf_dir.mkdir(parents=True)
        patch = surf_dir / "lh.autoflatten.patch.3d"
        fid = surf_dir / "lh.fiducial"
        rh_fid = surf_dir / "rh.fiducial"
        out_flat = surf_dir / "lh.autoflatten.flat.patch.3d"
        for p in (patch, fid, rh_fid):
            p.write_text("x")

        # --set verbose=false / overwrite=false / save_metrics=false are not clobbered
        fake_res = FlattenResult(
            output_path=str(out_flat),
            backend="riga",
            preset="default",
            config=RigaConfig(verbose=False, overwrite=False, save_metrics=False),
            metrics={},
            elapsed_seconds=0.1,
            skipped=True,
        )
        with (
            mock.patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            mock.patch.object(
                RigaBackend, "flatten", return_value=fake_res
            ) as mock_flat,
            mock.patch("autoflatten.report.create_report") as mock_rep,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "flatten",
                    str(patch),
                    "--backend",
                    "riga",
                    "--set",
                    "verbose=false",
                    "--set",
                    "overwrite=false",
                    "--set",
                    "save_metrics=false",
                ],
            ),
        ):
            assert main() == 0
        _, f_kw = mock_flat.call_args
        assert f_kw["verbose"] is None
        assert f_kw["overwrite"] is None
        assert f_kw["save_metrics"] is None
        # Skipped run does not overwrite report provenance with new backend/params
        assert mock_rep.call_args.kwargs["backend"] is None
        assert mock_rep.call_args.kwargs["backend_params"] is None

        # Multi-hemi --base-surface resolves per hemisphere and errors if unprefixed
        assert _resolve_base_surface_for_hemi(str(fid), "rh", True) == str(rh_fid)
        unprefixed = surf_dir / "custom_surface"
        unprefixed.write_text("x")
        with pytest.raises(ValueError, match="prefix"):
            _resolve_base_surface_for_hemi(str(unprefixed), "lh", True)


class TestCreateTemplateAndPatchNameCLI:
    def test_create_template_auto_finds_fsaverage(self, tmp_path):
        fsavg_surf = tmp_path / "fsaverage" / "surf"
        fsavg_surf.mkdir(parents=True)
        (fsavg_surf / "lh.inflated").write_bytes(b"")

        tpl_dir = tmp_path / "my_templates"
        parc_dir = tmp_path / "my_parcs"

        with (
            mock.patch(
                "autoflatten.gui.server.run_gui_server", return_value=0
            ) as mock_gui,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "create-template",
                    "--name",
                    "atl",
                    "--subjects-dir",
                    str(tmp_path),
                    "--templates-dir",
                    str(tpl_dir),
                    "--parcellations-dir",
                    str(parc_dir),
                    "--no-browser",
                ],
            ),
        ):
            assert main() == 0

        _, kw = mock_gui.call_args
        assert kw["gui_mode"] == "template"
        assert kw["subject_dir"] == str((tmp_path / "fsaverage").resolve())
        assert kw["initial_template_name"] == "atl"
        assert kw["templates_dir"] == str(tpl_dir)
        assert kw["parcellations_dir"] == str(parc_dir)
        assert kw["open_browser"] is False

    def test_edit_fsaverage_shorthand_and_run_patch_name(self, tmp_path):
        fsavg_surf = tmp_path / "fsaverage" / "surf"
        fsavg_surf.mkdir(parents=True)
        (fsavg_surf / "lh.inflated").write_bytes(b"")

        with (
            mock.patch(
                "autoflatten.gui.server.run_gui_server", return_value=0
            ) as mock_gui,
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "edit",
                    "fsaverage",
                    "--subjects-dir",
                    str(tmp_path),
                    "--no-browser",
                ],
            ),
        ):
            assert main() == 0

        _, kw = mock_gui.call_args
        assert kw["gui_mode"] == "edit"
        assert kw["subject_dir"] == str((tmp_path / "fsaverage").resolve())

        # Full pipeline propagates --patch-name and derives matching .flat.patch.3d
        sub_dir = tmp_path / "sub-01"
        surf_dir = sub_dir / "surf"
        surf_dir.mkdir(parents=True)
        fid = surf_dir / "lh.fiducial"
        fid.write_bytes(b"")
        atl_patch = surf_dir / "lh.autoflatten.atl.patch.3d"
        atl_flat = surf_dir / "lh.autoflatten.atl.flat.patch.3d"

        fake_proj = ProjectionResult(
            patch_path=str(atl_patch),
            subject="sub-01",
            hemi="lh",
            patch_name="atl",
        )
        fake_flat = FlattenResult(
            output_path=str(atl_flat),
            backend="riga",
            preset="default",
            config=RigaConfig(),
            metrics={},
            elapsed_seconds=0.1,
        )
        with (
            mock.patch(
                "autoflatten.cli.project_hemisphere", return_value=fake_proj
            ) as mock_proj,
            mock.patch("autoflatten.cli.get_backend", return_value=RigaBackend()),
            mock.patch.object(
                RigaBackend, "flatten", return_value=fake_flat
            ) as mock_flat,
            mock.patch("autoflatten.cli.find_base_surface", return_value=str(fid)),
            mock.patch(
                "sys.argv",
                [
                    "autoflatten",
                    "run",
                    str(sub_dir),
                    "--hemispheres",
                    "lh",
                    "--template-file",
                    "atl",
                    "--patch-name",
                    "atl",
                    "--no-report",
                ],
            ),
        ):
            assert main() == 0

        proj_cfg = mock_proj.call_args.kwargs["config"]
        assert proj_cfg.template_file == "atl"
        assert proj_cfg.patch_name == "atl"
        assert mock_flat.call_args.args[2] == str(atl_flat)
