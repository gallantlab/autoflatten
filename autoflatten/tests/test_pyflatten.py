"""Tests for the modularized PyFlatten backend package and optimizer helpers."""

from __future__ import annotations

import ast
import importlib
import inspect
import itertools
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from autoflatten.backend import MeshFlattenResult, pyflatten
from autoflatten.backend.pyflatten import PyflattenBackend, PyflattenConfig


def _make_synthetic_3d_disk_grid(n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Build a small curved 3D disk-topology grid mesh with CCW faces."""
    xs, ys = np.meshgrid(
        np.linspace(0.0, float(n - 1), n), np.linspace(0.0, float(n - 1), n)
    )
    x = xs.ravel()
    y = ys.ravel()
    z = 0.25 * np.sin(0.8 * x) * np.cos(0.8 * y)
    verts = np.column_stack([x, y, z]).astype(np.float64)

    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = i * n + j + 1
            c = (i + 1) * n + j
            d = (i + 1) * n + j + 1
            faces.extend(([a, b, c], [b, d, c]))
    return verts, np.asarray(faces, dtype=np.int64)


def _make_high_degree_star_patch(n_rim: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build a disk-topology fan patch whose center vertex has degree ``n_rim``."""
    angles = np.linspace(0.0, 2.0 * np.pi, n_rim, endpoint=False)
    rim = np.column_stack([np.cos(angles), np.sin(angles), 0.1 * np.sin(2.0 * angles)])
    verts = np.vstack([np.zeros((1, 3), dtype=np.float64), rim])
    faces = np.array(
        [[0, 1 + i, 1 + ((i + 1) % n_rim)] for i in range(n_rim)],
        dtype=np.int64,
    )
    return verts, faces


def _iter_nested_function_defs(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[str]:
    """Return names of any nested ``def``/``async def`` inside ``func_node``."""
    nested: list[str] = []
    for child in ast.walk(func_node):
        if child is func_node:
            continue
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nested.append(child.name)
    return nested


class TestPyflattenModularStructure:
    """Verify modular file layout, re-exports, lazy JAX loading, and docstrings."""

    SUBMODULES = (
        "config",
        "init",
        "_smoothing",
        "energy",
        "_optimizer",
        "_phases",
        "solver",
    )

    def test_submodules_exist_and_import(self):
        """All seven pyflatten submodules plus __init__ exist and import."""
        pkg_dir = Path(pyflatten.__file__).resolve().parent
        assert (pkg_dir / "__init__.py").is_file()

        pkg_mod = importlib.import_module("autoflatten.backend.pyflatten")
        assert isinstance(pkg_mod, types.ModuleType)

        for name in self.SUBMODULES:
            assert (pkg_dir / f"{name}.py").is_file(), f"Missing {name}.py"
            mod = importlib.import_module(f"autoflatten.backend.pyflatten.{name}")
            assert isinstance(mod, types.ModuleType)

    def test_solver_backward_compatible_reexports(self):
        """solver.py exposes and lists all historical backward-compatible symbols."""
        mesh_mod = importlib.import_module("autoflatten.mesh")
        optimizer_mod = importlib.import_module(
            "autoflatten.backend.pyflatten._optimizer"
        )
        phases_mod = importlib.import_module("autoflatten.backend.pyflatten._phases")
        solver = importlib.import_module("autoflatten.backend.pyflatten.solver")

        expected = (
            "_LAX_MAP_HAS_BATCH_SIZE",
            "align_to_freesurfer_orientation",
            "count_flipped_triangles",
            "_compute_distance_error_jit",
            "make_energy_functions",
            "make_energy_fn",
            "make_weighted_gradient_fn",
            "_fit_quadratic_minimum",
            "make_vectorized_line_search",
            "_FusedOptimizerBundle",
            "_get_optimizer_bundle",
            "run_smoothed_optimization",
            "_apply_area_preserving_scale",
            "remove_negative_area",
            "final_spring_smoothing",
            "SurfaceFlattener",
        )
        assert hasattr(solver, "__all__")
        for symbol in expected:
            assert hasattr(solver, symbol), f"solver missing {symbol}"
            assert symbol in solver.__all__, f"solver.__all__ missing {symbol}"

        assert solver._FusedOptimizerBundle is optimizer_mod._FusedOptimizerBundle
        assert solver.run_smoothed_optimization is phases_mod.run_smoothed_optimization
        assert (
            solver.align_to_freesurfer_orientation
            is mesh_mod.align_to_freesurfer_orientation
        )

    def test_energy_backward_compatible_reexports(self):
        """energy.py re-exports smoothing/metric helpers and energy/area/spring API."""
        distance_mod = importlib.import_module("autoflatten.distance")
        smoothing_mod = importlib.import_module(
            "autoflatten.backend.pyflatten._smoothing"
        )
        energy = importlib.import_module("autoflatten.backend.pyflatten.energy")

        expected = (
            "_unique_directed_edges",
            "_smooth_gradient_dynamic",
            "prepare_metric_data",
            "prepare_smoothing_data",
            "prepare_compact_smoothing_data",
            "smooth_gradient_once",
            "smooth_gradient_compact",
            "smooth_gradient",
            "prepare_undirected_metric_edges",
            "compute_undirected_metric_energy",
            "compute_metric_energy",
            "compute_area_energy_fs_v6",
            "compute_3d_surface_area_jax",
            "compute_3d_surface_area",
            "compute_2d_areas",
            "get_vertices_with_negative_area",
            "compute_spring_displacement",
        )
        assert hasattr(energy, "__all__")
        for symbol in expected:
            assert hasattr(energy, symbol), f"energy missing {symbol}"
            assert symbol in energy.__all__, f"energy.__all__ missing {symbol}"

        assert energy.prepare_metric_data is distance_mod.prepare_metric_data
        assert energy.smooth_gradient is smoothing_mod.smooth_gradient

    def test_package_lazy_exports_accessible(self):
        """Package-level lazy __getattr__ exports resolve to submodule objects."""
        for symbol in pyflatten.__all__:
            assert hasattr(pyflatten, symbol), f"pyflatten missing {symbol}"
        for symbol in pyflatten._LAZY_EXPORTS:
            assert hasattr(pyflatten, symbol), f"pyflatten lazy export missing {symbol}"

    def test_lazy_jax_loading_in_subprocess(self):
        """Importing pyflatten or pyflatten.init never imports jax or solver."""
        pkg_probe = (
            "import sys, autoflatten, autoflatten.backend.pyflatten; "
            "assert 'jax' not in sys.modules, 'jax loaded eagerly on package import'; "
            "assert 'autoflatten.backend.pyflatten.solver' not in sys.modules, "
            "'solver loaded eagerly'; "
            "assert 'autoflatten.backend.pyflatten.energy' not in sys.modules, "
            "'energy loaded eagerly'; "
            "assert 'autoflatten.backend.pyflatten._optimizer' not in sys.modules, "
            "'_optimizer loaded eagerly'; "
            "assert 'autoflatten.backend.pyflatten._phases' not in sys.modules, "
            "'_phases loaded eagerly'"
        )
        proc_pkg = subprocess.run(
            [sys.executable, "-c", pkg_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_pkg.returncode == 0, proc_pkg.stderr + proc_pkg.stdout

        init_probe = (
            "import sys, autoflatten.backend.pyflatten.init; "
            "assert 'jax' not in sys.modules, 'jax loaded by init'; "
            "assert 'autoflatten.backend.pyflatten.solver' not in sys.modules"
        )
        proc_init = subprocess.run(
            [sys.executable, "-c", init_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_init.returncode == 0, proc_init.stderr + proc_init.stdout

        cfg_probe = (
            "import sys, autoflatten.backend.pyflatten.config; "
            "assert 'jax' not in sys.modules, 'jax loaded by config'"
        )
        proc_cfg = subprocess.run(
            [sys.executable, "-c", cfg_probe],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_cfg.returncode == 0, proc_cfg.stderr + proc_cfg.stdout

    def test_static_decoupling_from_project_and_jax_free_modules(self):
        """AST check confirms zero autoflatten.project imports across pyflatten."""
        pkg_dir = Path(pyflatten.__file__).resolve().parent
        jax_free_files = {"__init__.py", "config.py", "init.py"}

        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            is_jax_free = py_file.name in jax_free_files
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("autoflatten.project"), (
                            f"{py_file.name} imports {alias.name}"
                        )
                        if is_jax_free:
                            assert not alias.name.startswith("jax"), (
                                f"{py_file.name} imports {alias.name}"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "project" not in mod.split("."), (
                        f"{py_file.name} imports from {mod}"
                    )
                    if node.level >= 2 and mod == "":
                        for alias in node.names:
                            assert "project" not in alias.name.split("."), (
                                f"{py_file.name} imports relative project"
                            )
                    if is_jax_free:
                        assert not mod.startswith("jax"), (
                            f"{py_file.name} imports from {mod}"
                        )

    def test_numpy_style_docstrings(self):
        """All 8 modules and key public symbols provide NumPy-style docstrings."""
        config_mod = importlib.import_module("autoflatten.backend.pyflatten.config")
        init_mod = importlib.import_module("autoflatten.backend.pyflatten.init")
        smoothing_mod = importlib.import_module(
            "autoflatten.backend.pyflatten._smoothing"
        )
        energy_mod = importlib.import_module("autoflatten.backend.pyflatten.energy")
        optimizer_mod = importlib.import_module(
            "autoflatten.backend.pyflatten._optimizer"
        )
        phases_mod = importlib.import_module("autoflatten.backend.pyflatten._phases")
        solver_mod = importlib.import_module("autoflatten.backend.pyflatten.solver")

        all_modules = (
            pyflatten,
            config_mod,
            init_mod,
            smoothing_mod,
            energy_mod,
            optimizer_mod,
            phases_mod,
            solver_mod,
        )
        for mod in all_modules:
            assert inspect.getdoc(mod), f"Missing module docstring on {mod.__name__}"

        targets = [
            pyflatten.PyflattenBackend,
            pyflatten.PyflattenBackend.is_available,
            pyflatten.PyflattenBackend.get_install_instructions,
            pyflatten.PyflattenBackend.flatten_mesh,
            config_mod.KRingConfig,
            config_mod.ConvergenceConfig,
            config_mod.LineSearchConfig,
            config_mod.PhaseConfig,
            config_mod.NegativeAreaRemovalConfig,
            config_mod.SpringSmoothingConfig,
            config_mod.FinalNegativeAreaRemovalConfig,
            config_mod.DistanceOptimalScaleConfig,
            config_mod.PyflattenConfig,
            config_mod.get_kring_cache_filename,
            init_mod.flipfree_init,
            init_mod.ensure_positive_ccw,
            smoothing_mod.prepare_smoothing_data,
            smoothing_mod.prepare_compact_smoothing_data,
            smoothing_mod.smooth_gradient_once,
            smoothing_mod.smooth_gradient_compact,
            smoothing_mod.smooth_gradient,
            energy_mod.prepare_undirected_metric_edges,
            energy_mod.compute_undirected_metric_energy,
            energy_mod.compute_metric_energy,
            energy_mod.compute_area_energy_fs_v6,
            energy_mod.compute_3d_surface_area,
            energy_mod.compute_2d_areas,
            energy_mod.get_vertices_with_negative_area,
            energy_mod.compute_spring_displacement,
            optimizer_mod.count_flipped_triangles,
            optimizer_mod.make_energy_functions,
            optimizer_mod.make_energy_fn,
            optimizer_mod.make_weighted_gradient_fn,
            optimizer_mod.make_vectorized_line_search,
            optimizer_mod._FusedOptimizerBundle,
            optimizer_mod._get_optimizer_bundle,
            optimizer_mod._SingleStepResult,
            optimizer_mod._MultiStepState,
            phases_mod.build_geometric_smoothing_schedule,
            phases_mod.compute_scaled_tolerance,
            phases_mod.run_smoothed_optimization,
            phases_mod._apply_area_preserving_scale,
            phases_mod.remove_negative_area,
            phases_mod.final_spring_smoothing,
            solver_mod.SurfaceFlattener,
            solver_mod.SurfaceFlattener.load_arrays,
            solver_mod.SurfaceFlattener.load_data,
            solver_mod.SurfaceFlattener.compute_kring_distances,
            solver_mod.SurfaceFlattener.initial_projection,
            solver_mod.SurfaceFlattener.compute_vertex_distortion_pct,
            solver_mod.SurfaceFlattener.run,
            solver_mod.SurfaceFlattener.save_result,
        ]
        for obj in targets:
            doc = inspect.getdoc(obj)
            assert doc, f"Missing docstring on {obj!r}"
            has_section = "Parameters" in doc or "Attributes" in doc or "Returns" in doc
            assert has_section and "---" in doc, (
                f"Expected NumPy-style docstring section on {obj!r}"
            )
        assert inspect.getdoc(solver_mod.SurfaceFlattener.prepare_optimization)

    def test_no_nested_closures_in_phases_and_surface_flattener(self):
        """Verify zero nested def closures in _phases and SurfaceFlattener."""
        pkg_dir = Path(pyflatten.__file__).resolve().parent

        phases_tree = ast.parse((pkg_dir / "_phases.py").read_text(encoding="utf-8"))
        for node in phases_tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested = _iter_nested_function_defs(node)
                assert not nested, (
                    f"_phases.py:{node.name} has nested closures {nested}"
                )
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        nested = _iter_nested_function_defs(item)
                        assert not nested, (
                            f"_phases.py:{node.name}.{item.name} has nested closures "
                            f"{nested}"
                        )

        solver_tree = ast.parse((pkg_dir / "solver.py").read_text(encoding="utf-8"))
        flattener_cls = next(
            (
                node
                for node in solver_tree.body
                if isinstance(node, ast.ClassDef) and node.name == "SurfaceFlattener"
            ),
            None,
        )
        assert flattener_cls is not None
        for item in flattener_cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                nested = _iter_nested_function_defs(item)
                assert not nested, (
                    f"SurfaceFlattener.{item.name} has nested closures {nested}"
                )


class TestPyflattenOptimizerAndHelpers:
    """Unit and integration tests for PyFlatten helper functions and solver."""

    def test_build_geometric_smoothing_schedule(self):
        """Geometric divide-by-4 smoothing schedule matches expected sequences."""
        from autoflatten.backend.pyflatten._phases import (
            build_geometric_smoothing_schedule,
        )

        assert build_geometric_smoothing_schedule(1024) == [
            1024,
            256,
            64,
            16,
            4,
            1,
            0,
        ]
        assert build_geometric_smoothing_schedule(0) == [0]
        assert build_geometric_smoothing_schedule(8) == [8, 2, 0]
        assert build_geometric_smoothing_schedule(1) == [1, 0]

        with pytest.raises(ValueError, match="divisor"):
            build_geometric_smoothing_schedule(16, divisor=1)

    def test_compute_scaled_tolerance(self):
        """Scaled tolerance follows FreeSurfer sqrt((n_avg + 1) / 1024) formula."""
        from autoflatten.backend.pyflatten._phases import compute_scaled_tolerance

        base_tol = 0.2
        tol_1023 = compute_scaled_tolerance(base_tol, 1023)
        tol_255 = compute_scaled_tolerance(base_tol, 255)
        tol_0 = compute_scaled_tolerance(base_tol, 0)

        assert isinstance(tol_1023, float)
        assert tol_1023 == pytest.approx(base_tol)
        assert tol_255 == pytest.approx(base_tol * 0.5)
        assert tol_0 == pytest.approx(base_tol / 32.0)

        schedule = [1024, 256, 64, 16, 4, 1, 0]
        tols = [compute_scaled_tolerance(base_tol, n) for n in schedule]
        for n_avg, tol in zip(schedule, tols, strict=True):
            assert tol == pytest.approx(base_tol * np.sqrt((n_avg + 1.0) / 1024.0))
        assert all(earlier > later for earlier, later in itertools.pairwise(tols))

    def test_multistep_state_and_single_step_result_access(self):
        """_MultiStepState and _SingleStepResult support attribute and tuple access."""
        import jax.numpy as jnp

        from autoflatten.backend.pyflatten._optimizer import (
            _FusedOptimizerBundle,
            _MultiStepState,
            _SingleStepResult,
        )
        from autoflatten.backend.pyflatten.energy import (
            prepare_metric_data,
            prepare_smoothing_data,
        )

        uv_dummy = jnp.zeros((3, 2), dtype=jnp.float32)
        res = _SingleStepResult(
            uv=uv_dummy,
            energy=jnp.float32(1.5),
            alpha=jnp.float32(0.1),
            j_d=jnp.float32(1.2),
            j_a=jnp.float32(0.3),
            n_flipped=jnp.int32(0),
            pct_err=jnp.float32(2.5),
        )
        assert isinstance(res, tuple)
        assert len(res) == 7
        uv_u, e_u, a_u, jd_u, ja_u, nf_u, pe_u = res
        assert res.n_flipped == nf_u == 0
        assert float(res.energy) == float(e_u) == pytest.approx(1.5)
        assert float(res.alpha) == float(a_u) == pytest.approx(0.1)
        assert float(res.j_d) == float(jd_u) == pytest.approx(1.2)
        assert float(res.j_a) == float(ja_u) == pytest.approx(0.3)
        assert float(res.pct_err) == float(pe_u) == pytest.approx(2.5)
        assert res.uv is uv_u

        state = _MultiStepState(
            uv=uv_dummy,
            steps_done=jnp.int32(4),
            nsmall=jnp.int32(1),
            total_small=jnp.float32(2.0),
            old_sse=jnp.float32(3.0),
            has_old_sse=jnp.bool_(True),
            stop_reason=jnp.int32(3),
            last_energy=jnp.float32(2.9),
            last_alpha=jnp.float32(0.05),
            last_jd=jnp.float32(2.4),
            last_ja=jnp.float32(0.5),
            last_rel_change=jnp.float32(0.01),
        )
        assert isinstance(state, tuple)
        assert len(state) == 12
        (
            uv_s,
            steps_done,
            nsmall,
            total_small,
            old_sse,
            has_old_sse,
            stop_reason,
            last_e,
            last_a,
            last_jd,
            last_ja,
            last_rel,
        ) = state
        assert state.uv is uv_s
        assert state.steps_done == steps_done == 4
        assert state.nsmall == nsmall == 1
        assert float(state.total_small) == float(total_small) == pytest.approx(2.0)
        assert float(state.old_sse) == float(old_sse) == pytest.approx(3.0)
        assert bool(state.has_old_sse) is bool(has_old_sse) is True
        assert state.stop_reason == stop_reason == 3
        assert float(state.last_energy) == float(last_e) == pytest.approx(2.9)
        assert float(state.last_alpha) == float(last_a) == pytest.approx(0.05)
        assert float(state.last_jd) == float(last_jd) == pytest.approx(2.4)
        assert float(state.last_ja) == float(last_ja) == pytest.approx(0.5)
        assert float(state.last_rel_change) == float(last_rel) == pytest.approx(0.01)

        verts, faces = _make_synthetic_3d_disk_grid(n=4)
        n_v = len(verts)
        k_rings = [np.array([j for j in range(n_v) if j != i]) for i in range(n_v)]
        dists = [
            np.linalg.norm(verts[kr] - verts[i], axis=1) for i, kr in enumerate(k_rings)
        ]
        nb, tgt, msk = prepare_metric_data(k_rings, dists)
        s_nb, s_msk, s_cnt = prepare_smoothing_data(faces, n_v)
        bundle = _FusedOptimizerBundle(
            neighbors_jax=jnp.asarray(nb),
            targets_jax=jnp.asarray(tgt, dtype=jnp.float32),
            mask_jax=jnp.asarray(msk),
            faces_jax=jnp.asarray(faces),
            avg_nbrs=float(np.mean([len(kr) for kr in k_rings])),
            smooth_neighbors_jax=jnp.asarray(s_nb),
            smooth_mask_jax=jnp.asarray(s_msk),
            smooth_counts_jax=jnp.asarray(s_cnt, dtype=jnp.float32),
        )
        uv0 = jnp.asarray(verts[:, :2] * 0.8, dtype=jnp.float32)
        step_out = bundle.step(
            uv0, lambda_d=1.0, lambda_a=1.0, n_avg=1, n_coarse_steps=5
        )
        assert isinstance(step_out, _SingleStepResult)
        assert len(step_out) == 7
        uv_step, *_ = step_out
        assert uv_step is step_out.uv
        assert int(step_out.n_flipped) == 0

        multi_out = bundle.multi_step(
            uv0,
            lambda_d=1.0,
            lambda_a=1.0,
            n_avg=1,
            n_coarse_steps=5,
            max_steps=3,
            scaled_tol=0.0,
            max_small=100,
            total_small_limit=100.0,
            nsmall_init=0,
            total_small_init=0.0,
            old_sse_init=None,
            has_old_sse_init=False,
        )
        assert isinstance(multi_out, _MultiStepState)
        assert len(multi_out) == 12
        uv_multi, steps_multi, *_ = multi_out
        assert uv_multi is multi_out.uv
        assert int(multi_out.steps_done) == int(steps_multi) >= 1
        assert int(multi_out.stop_reason) >= 0

    def test_compact_smoothing_overflow_parity(self):
        """Compact smoothing with >8 neighbor overflow matches dense smoothing."""
        import jax.numpy as jnp

        from autoflatten.backend.pyflatten.energy import (
            prepare_compact_smoothing_data,
            prepare_smoothing_data,
            smooth_gradient,
            smooth_gradient_compact,
            smooth_gradient_once,
        )

        verts, faces = _make_high_degree_star_patch(n_rim=12)
        n_v = len(verts)

        s_nb, s_msk, s_cnt = prepare_smoothing_data(faces, n_v)
        bn, bm, od, on, cnt = prepare_compact_smoothing_data(faces, n_v)

        assert s_nb.shape == (n_v, 12)
        assert bn.shape == (n_v, 8)
        assert od.shape == (4,)
        assert np.all(od == 0)
        assert on.shape == (4,)

        rng = np.random.default_rng(7)
        grad = jnp.asarray(rng.standard_normal((n_v, 2)), dtype=jnp.float32)

        s_nb_j, s_msk_j, s_cnt_j = (
            jnp.asarray(s_nb),
            jnp.asarray(s_msk),
            jnp.asarray(s_cnt),
        )
        bn_j, bm_j, od_j, on_j, cnt_j = (
            jnp.asarray(bn),
            jnp.asarray(bm),
            jnp.asarray(od),
            jnp.asarray(on),
            jnp.asarray(cnt),
        )

        once_ref = smooth_gradient_once(grad, s_nb_j, s_msk_j, s_cnt_j)
        once_compact = smooth_gradient_compact(
            grad, bn_j, bm_j, od_j, on_j, cnt_j, jnp.int32(1)
        )
        np.testing.assert_allclose(once_compact, once_ref, rtol=1e-6, atol=1e-6)

        for n_iters in (0, 1, 4, 16):
            ref = smooth_gradient(grad, s_nb_j, s_msk_j, s_cnt_j, n_iters)
            got = smooth_gradient_compact(
                grad, bn_j, bm_j, od_j, on_j, cnt_j, jnp.int32(n_iters)
            )
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)

    def test_pyflatten_backend_flatten_mesh_synthetic_disk_grid(self):
        """PyflattenBackend.flatten_mesh yields zero flips and finite distortion."""
        verts, faces = _make_synthetic_3d_disk_grid(n=5)
        cfg = PyflattenConfig.from_preset("interactive").with_overrides(
            {
                "distance_optimal_scale.n_sources": 12,
                "verbose": False,
            }
        )
        res = PyflattenBackend().flatten_mesh(verts, faces, config=cfg)

        assert isinstance(res, MeshFlattenResult)
        assert res.backend == "pyflatten"
        assert res.uv.shape == (len(verts), 2)
        assert np.all(np.isfinite(res.uv))
        assert res.n_flipped == 0
        assert np.isfinite(res.mean_pct_error)
        assert res.vertex_distortion_pct.shape == (len(verts),)
        assert np.all(np.isfinite(res.vertex_distortion_pct))
