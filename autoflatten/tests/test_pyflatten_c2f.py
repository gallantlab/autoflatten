"""Unit and integration tests for the modularized pyflatten_c2f package."""

from __future__ import annotations

import ast
import importlib
import re
import subprocess
import sys
import warnings
from collections import deque
from pathlib import Path

import igl
import numpy as np
import pytest

import autoflatten
from autoflatten.distance import _build_adj_csr
from autoflatten.mesh import (
    compute_3d_surface_area_np,
    count_boundary_loops,
    count_flipped_triangles_np,
)


def _c2f_package_dir() -> Path:
    """Return the filesystem directory of ``autoflatten.backend.pyflatten_c2f``."""
    return Path(autoflatten.__file__).resolve().parent / "backend" / "pyflatten_c2f"


def _make_grid_patch(
    n: int, *, amplitude: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Build an ``n x n`` triangulated 3D grid patch with CCW +Z winding.

    Parameters
    ----------
    n : int
        Number of grid vertices per side.
    amplitude : float, default=0.0
        Amplitude of a smooth sinusoidal surface undulation in ``z``.

    Returns
    -------
    vertices : ndarray of shape (n * n, 3)
        3D vertex coordinates.
    faces : ndarray of shape (2 * (n - 1) ** 2, 3)
        Triangle vertex indices with CCW orientation when viewed from ``+Z``.
    """
    xs, ys = np.meshgrid(
        np.arange(n, dtype=np.float64),
        np.arange(n, dtype=np.float64),
        indexing="ij",
    )
    x_flat = xs.ravel()
    y_flat = ys.ravel()
    if amplitude != 0.0:
        z_flat = amplitude * np.sin(0.55 * x_flat) * np.cos(0.55 * y_flat)
    else:
        z_flat = np.zeros_like(x_flat)
    vertices = np.column_stack([x_flat, y_flat, z_flat]).astype(np.float64)

    faces_list: list[list[int]] = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = (i + 1) * n + j
            c = i * n + (j + 1)
            d = (i + 1) * n + (j + 1)
            faces_list.append([a, b, c])
            faces_list.append([b, d, c])
    faces = np.asarray(faces_list, dtype=np.int64)
    return vertices, faces


def _linear_harmonic_field(xy: np.ndarray) -> np.ndarray:
    """Evaluate ``u(x, y) = (2x - y + 1, x + 3y - 2)`` on 2D coordinates.

    Parameters
    ----------
    xy : ndarray of shape (N, 2)
        Input 2D coordinates.

    Returns
    -------
    uv : ndarray of shape (N, 2)
        Linear harmonic target coordinates.
    """
    x = xy[:, 0]
    y = xy[:, 1]
    return np.column_stack([2.0 * x - y + 1.0, x + 3.0 * y - 2.0]).astype(np.float64)


def _bfs_hop_distances(
    adj_flat: np.ndarray,
    adj_offsets: np.ndarray,
    anchors: np.ndarray,
    n_nodes: int,
) -> np.ndarray:
    """Compute shortest-path hop distances from anchors via multi-source BFS.

    Parameters
    ----------
    adj_flat : ndarray of shape (E,)
        CSR adjacency neighbor array.
    adj_offsets : ndarray of shape (n_nodes + 1,)
        CSR offset array.
    anchors : ndarray
        Valid anchor vertex indices.
    n_nodes : int
        Total number of graph vertices.

    Returns
    -------
    dist : ndarray of shape (n_nodes,)
        Minimum hop distance to any anchor (``-1`` if unreachable).
    """
    dist = np.full(n_nodes, -1, dtype=np.int64)
    queue: deque[int] = deque()
    for a in anchors.tolist():
        if dist[a] == -1:
            dist[a] = 0
            queue.append(a)
    while queue:
        u = queue.popleft()
        for idx in range(int(adj_offsets[u]), int(adj_offsets[u + 1])):
            nb = int(adj_flat[idx])
            if dist[nb] == -1:
                dist[nb] = dist[u] + 1
                queue.append(nb)
    return dist


def _assert_has_numpy_sections(
    docstring: str | None,
    required_sections: tuple[str, ...],
    target_name: str,
) -> None:
    """Assert that a docstring exists and contains required NumPy section headers.

    Parameters
    ----------
    docstring : str or None
        Extracted docstring text.
    required_sections : tuple of str
        NumPy section names (e.g., ``("Parameters", "Returns")``).
    target_name : str
        Symbol name used in failure messages.
    """
    assert docstring and docstring.strip(), f"{target_name} is missing a docstring"
    for section in required_sections:
        pattern = rf"(?m)^\s*{re.escape(section)}\s*\n\s*-+\s*$"
        assert re.search(pattern, docstring), (
            f"{target_name} docstring is missing NumPy section {section!r}"
        )


def _collect_ast_symbols(
    tree: ast.Module,
) -> dict[str, ast.AST]:
    """Map top-level classes, functions, and ``Class.method`` nodes by name.

    Parameters
    ----------
    tree : ast.Module
        Parsed AST module.

    Returns
    -------
    symbols : dict of str to ast.AST
        Mapping from qualified symbol name to AST node.
    """
    symbols: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols[node.name] = node
        elif isinstance(node, ast.ClassDef):
            symbols[node.name] = node
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols[f"{node.name}.{child.name}"] = child
    return symbols


class TestPyflattenC2FModularStructure:
    """Verify modular structure, lazy JAX loading, decoupling, and docstrings."""

    def test_submodules_and_reexports(self) -> None:
        """Verify submodules exist, expose ``__all__``, and re-export cleanly."""
        pkg_dir = _c2f_package_dir()
        for filename in ("__init__.py", "config.py", "_prolongation.py", "solver.py"):
            assert (pkg_dir / filename).is_file(), f"Missing {filename} in {pkg_dir}"

        pkg = importlib.import_module("autoflatten.backend.pyflatten_c2f")
        cfg_mod = importlib.import_module("autoflatten.backend.pyflatten_c2f.config")
        prolong_mod = importlib.import_module(
            "autoflatten.backend.pyflatten_c2f._prolongation"
        )
        solver_mod = importlib.import_module("autoflatten.backend.pyflatten_c2f.solver")
        pyf_cfg = importlib.import_module("autoflatten.backend.pyflatten.config")

        for mod in (pkg, cfg_mod, prolong_mod, solver_mod):
            assert hasattr(mod, "__all__"), f"{mod.__name__} missing __all__"
            assert len(mod.__all__) > 0
            for sym in mod.__all__:
                assert hasattr(mod, sym), f"{mod.__name__} missing {sym!r}"

        expected_pkg_all = {
            "CoarseToFineConfig",
            "PyflattenC2FBackend",
            "PyflattenC2FConfig",
            "coarse_to_fine_init",
            "prolongate_intrinsic_numba",
            "run_c2f_flattener",
        }
        assert expected_pkg_all.issubset(set(pkg.__all__))
        assert "prolongate_intrinsic_numba" in prolong_mod.__all__
        assert "verify_coarse_anchors_cover_components" in prolong_mod.__all__
        assert "prolongate_intrinsic_numba" in solver_mod.__all__
        assert "coarse_to_fine_init" in solver_mod.__all__
        assert "run_c2f_flattener" in solver_mod.__all__

        assert (
            solver_mod.prolongate_intrinsic_numba
            is prolong_mod.prolongate_intrinsic_numba
        )
        assert hasattr(solver_mod, "_default_phases")
        assert solver_mod._default_phases is pyf_cfg._default_phases

        assert pkg.coarse_to_fine_init is solver_mod.coarse_to_fine_init
        assert pkg.prolongate_intrinsic_numba is prolong_mod.prolongate_intrinsic_numba
        assert pkg.run_c2f_flattener is solver_mod.run_c2f_flattener

        with pytest.raises(AttributeError):
            _ = pkg.nonexistent_c2f_symbol

    def test_lazy_jax_loading_in_subprocess(self) -> None:
        """Verify JAX and ``solver`` stay unloaded on lightweight imports."""
        code_pkg = (
            "import sys, autoflatten, autoflatten.backend.pyflatten_c2f; "
            "assert 'jax' not in sys.modules, 'jax eagerly loaded'; "
            "assert 'autoflatten.backend.pyflatten_c2f.solver' not in sys.modules, "
            "'solver eagerly loaded'"
        )
        proc_pkg = subprocess.run(
            [sys.executable, "-c", code_pkg],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_pkg.returncode == 0, proc_pkg.stderr + proc_pkg.stdout

        code_sub = (
            "import sys; "
            "import autoflatten.backend.pyflatten_c2f._prolongation; "
            "import autoflatten.backend.pyflatten_c2f.config; "
            "assert 'jax' not in sys.modules, 'jax loaded by _prolongation or config'"
        )
        proc_sub = subprocess.run(
            [sys.executable, "-c", code_sub],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_sub.returncode == 0, proc_sub.stderr + proc_sub.stdout

    def test_static_decoupling_from_project_and_jax_free_modules(self) -> None:
        """Verify no ``project`` imports and zero ``jax`` in pure-Python modules."""
        pkg_dir = _c2f_package_dir()
        jax_free_files = {"__init__.py", "config.py", "_prolongation.py"}

        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            is_jax_free = py_file.name in jax_free_files

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("autoflatten.project"), (
                            f"{py_file.name}: forbidden import {alias.name!r}"
                        )
                        if is_jax_free:
                            assert alias.name != "jax" and not alias.name.startswith(
                                "jax."
                            ), f"{py_file.name}: forbidden jax import {alias.name!r}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "project" not in mod.split("."), (
                        f"{py_file.name}: forbidden import from {mod!r}"
                    )
                    assert not any(
                        "project" in a.name.split(".") for a in node.names
                    ), f"{py_file.name}: forbidden import of project"
                    if is_jax_free:
                        assert mod != "jax" and not mod.startswith("jax."), (
                            f"{py_file.name}: forbidden jax import from {mod!r}"
                        )

    def test_numpy_style_docstrings(self) -> None:
        """Verify module docstrings and NumPy section headers across the package."""
        pkg_dir = _c2f_package_dir()
        expected_sections: dict[str, dict[str, tuple[str, ...]]] = {
            "__init__.py": {
                "PyflattenC2FBackend": ("Attributes",),
                "PyflattenC2FBackend.is_available": ("Returns",),
                "PyflattenC2FBackend.get_install_instructions": ("Returns",),
                "PyflattenC2FBackend._flatten_file": ("Parameters", "Returns"),
                "PyflattenC2FBackend.flatten_mesh": ("Parameters", "Returns"),
                "__getattr__": ("Parameters", "Returns"),
            },
            "config.py": {
                "CoarseToFineConfig": ("Attributes",),
                "PyflattenC2FConfig": ("Attributes",),
                "PyflattenC2FConfig._presets": ("Returns",),
                "_default_c2f_phases": ("Returns",),
                "_default_c2f_final_nar": ("Returns",),
            },
            "_prolongation.py": {
                "prolongate_intrinsic_numba": ("Parameters", "Returns"),
                "verify_coarse_anchors_cover_components": ("Parameters",),
            },
            "solver.py": {
                "_build_coarse_smoothing_schedule": ("Parameters", "Returns"),
                "_decimate_to_coarse_disk": ("Parameters", "Returns"),
                "_build_coarse_flattener_config": ("Parameters", "Returns"),
                "_solve_coarse_patch": ("Parameters", "Returns"),
                "_compute_single_scale_fallback_uv": ("Parameters", "Returns"),
                "coarse_to_fine_init": ("Parameters", "Returns"),
                "_prepare_fine_run_config": ("Parameters", "Returns"),
                "run_c2f_flattener": ("Parameters", "Returns"),
            },
        }

        for filename, targets in expected_sections.items():
            py_file = pkg_dir / filename
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            mod_doc = ast.get_docstring(tree)
            assert mod_doc and mod_doc.strip(), f"{filename} missing module docstring"

            symbols = _collect_ast_symbols(tree)
            for sym_name, sections in targets.items():
                assert sym_name in symbols, f"{filename} missing symbol {sym_name!r}"
                sym_node = symbols[sym_name]
                assert isinstance(
                    sym_node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
                )
                doc = ast.get_docstring(sym_node)
                _assert_has_numpy_sections(doc, sections, f"{filename}:{sym_name}")

            # Ensure any additional helper functions/methods also carry docstrings.
            for sym_name, node in symbols.items():
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    doc = ast.get_docstring(node)
                    assert doc and doc.strip(), (
                        f"{filename}:{sym_name} is missing a docstring"
                    )

    def test_no_nested_closures(self) -> None:
        """Verify zero nested ``def`` closures in prolongation and solver."""
        pkg_dir = _c2f_package_dir()
        for filename in ("_prolongation.py", "solver.py"):
            tree = ast.parse((pkg_dir / filename).read_text(encoding="utf-8"))
            for sym_name, node in _collect_ast_symbols(tree).items():
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for child in ast.walk(node):
                    if child is node:
                        continue
                    assert not isinstance(
                        child, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ), f"Nested def {child.name!r} found inside {filename}:{sym_name}"


class TestProlongationAndHelpers:
    """Functional tests for prolongation, components, schedules, and C2F solver."""

    def test_prolongate_voronoi_and_linear_harmonic_exactness(self) -> None:
        """Verify Voronoi partition, harmonic linear recovery, and edge-case guards."""
        from autoflatten.backend.pyflatten_c2f._prolongation import (
            prolongate_intrinsic_numba,
        )

        # 1. 1D chain with unique nearest-anchor partition at n_jacobi=0
        n_chain = 8
        chain_edges = np.array([[i, i + 1] for i in range(n_chain - 1)], dtype=np.int32)
        chain_faces = np.column_stack(
            [chain_edges[:, 0], chain_edges[:, 1], chain_edges[:, 1]]
        )
        chain_adj_flat, chain_offsets = _build_adj_csr(chain_faces, n_chain)
        chain_anchors = np.array([1, 6], dtype=np.int64)
        chain_xy = np.column_stack(
            [np.arange(n_chain, dtype=np.float64), np.zeros(n_chain, dtype=np.float64)]
        )
        chain_target = _linear_harmonic_field(chain_xy)

        uv_chain_vor = prolongate_intrinsic_numba(
            chain_adj_flat,
            chain_offsets,
            chain_anchors,
            chain_target[chain_anchors],
            n_chain,
            n_jacobi=0,
        )
        expected_vor_idx = np.array([1, 1, 1, 1, 6, 6, 6, 6], dtype=np.int64)
        np.testing.assert_allclose(uv_chain_vor, chain_target[expected_vor_idx])

        # 2. 2D grid: Voronoi distance property at n_jacobi=0 and linear recovery
        n_side = 11
        verts, faces = _make_grid_patch(n_side)
        n_fine = len(verts)
        adj_flat, adj_offsets = _build_adj_csr(faces.astype(np.int32), n_fine)
        xy = verts[:, :2]
        u_exact = _linear_harmonic_field(xy)

        grid_idx = np.arange(n_fine).reshape(n_side, n_side)
        boundary_mask = np.zeros((n_side, n_side), dtype=bool)
        boundary_mask[0, :] = True
        boundary_mask[-1, :] = True
        boundary_mask[:, 0] = True
        boundary_mask[:, -1] = True
        boundary_anchors = grid_idx[boundary_mask].astype(np.int64)

        uv_vor = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            boundary_anchors,
            u_exact[boundary_anchors],
            n_fine,
            n_jacobi=0,
        )
        hop_dist = _bfs_hop_distances(adj_flat, adj_offsets, boundary_anchors, n_fine)
        anchor_uv_set = u_exact[boundary_anchors]
        # Every vertex receives an anchor UV from an anchor at exact BFS hop distance
        for v in range(n_fine):
            matches = np.where(
                np.all(np.isclose(anchor_uv_set, uv_vor[v], atol=1e-12), axis=1)
            )[0]
            assert len(matches) >= 1
            matched_anchor = int(boundary_anchors[matches[0]])
            single_dist = _bfs_hop_distances(
                adj_flat,
                adj_offsets,
                np.array([matched_anchor], dtype=np.int64),
                n_fine,
            )
            assert single_dist[v] == hop_dist[v]

        # 3a. Exact interior Jacobi convergence without anchor relaxation (n_jacobi<=4):
        # On a 3x3 grid, the single interior vertex has 6 pinned boundary neighbors,
        # so 4 Jacobi steps (relax_anchors=False) recover the linear field exactly.
        verts_3, faces_3 = _make_grid_patch(3)
        n_3 = len(verts_3)
        adj3_flat, adj3_off = _build_adj_csr(faces_3.astype(np.int32), n_3)
        u3_exact = _linear_harmonic_field(verts_3[:, :2])
        b3 = np.array([0, 1, 2, 3, 5, 6, 7, 8], dtype=np.int64)
        uv3_harm = prolongate_intrinsic_numba(
            adj3_flat, adj3_off, b3, u3_exact[b3], n_3, n_jacobi=4
        )
        np.testing.assert_allclose(uv3_harm, u3_exact, atol=1e-12)

        # 3b. Large n_jacobi on 11x11 grid converges deep interior & interior overall.
        # Note: n_jacobi > 4 relaxes boundary anchors in the final 4 steps, so vertices
        # within 3 hops of the boundary shift slightly while hop_dist >= 4 stays exact.
        uv_harm = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            boundary_anchors,
            u_exact[boundary_anchors],
            n_fine,
            n_jacobi=500,
        )
        interior_mask = ~boundary_mask.ravel()
        vor_err = float(
            np.mean(
                np.linalg.norm(uv_vor[interior_mask] - u_exact[interior_mask], axis=1)
            )
        )
        harm_err = float(
            np.mean(
                np.linalg.norm(uv_harm[interior_mask] - u_exact[interior_mask], axis=1)
            )
        )
        assert harm_err < 0.1 * vor_err
        deep_interior = hop_dist >= 4
        assert np.sum(deep_interior) > 5
        np.testing.assert_allclose(
            uv_harm[deep_interior], u_exact[deep_interior], atol=1e-5
        )

        # 4. Empty mesh, out-of-range/duplicate anchors, disconnected vertex, errors
        empty_uv = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            np.array([0], dtype=np.int64),
            np.array([[1.0, 2.0]], dtype=np.float64),
            n_fine=0,
            n_jacobi=10,
        )
        assert empty_uv.shape == (0, 2)

        tiny_flat = np.array([1, 0], dtype=np.int32)
        tiny_off = np.array([0, 1, 2, 2], dtype=np.int32)
        uv_edge = prolongate_intrinsic_numba(
            tiny_flat,
            tiny_off,
            np.array([-1, 0, 99, 0], dtype=np.int64),
            np.array([[9.0, 9.0], [3.0, -4.0], [8.0, 8.0], [7.0, 7.0]]),
            n_fine=3,
            n_jacobi=2,
        )
        # First occurrence of anchor 0 wins; disconnected vertex 2 gets anchor mean
        np.testing.assert_allclose(uv_edge[0], [3.0, -4.0])
        np.testing.assert_allclose(uv_edge[1], [3.0, -4.0])
        np.testing.assert_allclose(uv_edge[2], [3.0, -4.0])

        with pytest.raises(ValueError, match="No valid anchor"):
            prolongate_intrinsic_numba(
                tiny_flat,
                tiny_off,
                np.array([-5, 10], dtype=np.int64),
                np.array([[1.0, 1.0], [2.0, 2.0]]),
                n_fine=3,
                n_jacobi=5,
            )

    def test_verify_coarse_anchors_cover_components(self) -> None:
        """Verify component coverage checks pass when covered and raise otherwise."""
        from autoflatten.backend.pyflatten_c2f._prolongation import (
            verify_coarse_anchors_cover_components,
        )

        # Single component passes
        _, faces_single = _make_grid_patch(4)
        verify_coarse_anchors_cover_components(
            faces_single, np.array([0, 5], dtype=np.int64)
        )

        # Multi-component mesh where every component has an anchor passes
        faces_two = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
        verify_coarse_anchors_cover_components(
            faces_two, np.array([1, 4], dtype=np.int64)
        )

        # Multi-component mesh with an uncovered component raises ValueError
        with pytest.raises(
            ValueError,
            match="Fine mesh has disconnected components without coarse anchors",
        ):
            verify_coarse_anchors_cover_components(
                faces_two, np.array([0, 2], dtype=np.int64)
            )

        # Empty faces is a clean no-op and out-of-range anchors don't crash indexing
        verify_coarse_anchors_cover_components(
            np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.int64)
        )
        with pytest.raises(
            ValueError,
            match="Fine mesh has disconnected components without coarse anchors",
        ):
            verify_coarse_anchors_cover_components(
                faces_two, np.array([-1, 999], dtype=np.int64)
            )

    def test_build_coarse_smoothing_schedule(self) -> None:
        """Verify geometric divide-by-4 coarse smoothing schedules."""
        from autoflatten.backend.pyflatten_c2f.solver import (
            _build_coarse_smoothing_schedule,
        )

        assert _build_coarse_smoothing_schedule(64) == [64, 16, 4, 1, 0]
        assert _build_coarse_smoothing_schedule(16) == [16, 4, 1, 0]
        assert _build_coarse_smoothing_schedule(0) == [0]
        assert _build_coarse_smoothing_schedule(-4) == [0]

    def test_decimate_to_coarse_disk(self) -> None:
        """Verify decimation of a 15x15 wavy 3D disk produces a valid coarse disk."""
        from autoflatten.backend.pyflatten_c2f.solver import _decimate_to_coarse_disk

        verts, faces = _make_grid_patch(15, amplitude=0.6)
        coarse_verts, coarse_faces, anchor_fine_indices, coarse_area = (
            _decimate_to_coarse_disk(verts, faces, target_faces=80)
        )

        assert len(coarse_faces) > 0
        assert len(coarse_faces) < len(faces)
        n_edges = int(igl.edges(coarse_faces).shape[0])
        euler = len(coarse_verts) - n_edges + len(coarse_faces)
        assert euler == 1
        n_loops, _ = count_boundary_loops(coarse_faces)
        assert n_loops == 1
        assert coarse_area > 0.0
        assert coarse_area == pytest.approx(
            compute_3d_surface_area_np(coarse_verts, coarse_faces)
        )
        assert anchor_fine_indices.shape == (len(coarse_verts),)
        assert int(anchor_fine_indices.min()) >= 0
        assert int(anchor_fine_indices.max()) < len(verts)

    def test_pyflatten_c2f_backend_flatten_mesh_synthetic_disk(self) -> None:
        """Run ``PyflattenC2FBackend.flatten_mesh`` with coarse init end-to-end."""
        from autoflatten.backend.pyflatten.config import (
            DistanceOptimalScaleConfig,
            FinalNegativeAreaRemovalConfig,
            KRingConfig,
            LineSearchConfig,
            PhaseConfig,
            SpringSmoothingConfig,
        )
        from autoflatten.backend.pyflatten_c2f import (
            CoarseToFineConfig,
            PyflattenC2FBackend,
            PyflattenC2FConfig,
        )

        verts, faces = _make_grid_patch(15, amplitude=0.45)
        cfg = PyflattenC2FConfig(
            coarse=CoarseToFineConfig(
                target_faces=100,
                coarse_k_ring=2,
                coarse_n_neighbors_per_ring=4,
                coarse_n_coarse_steps=5,
                coarse_max_smooth=4,
                coarse_iters_per_level=5,
                prolongation_jacobi_iters=10,
            ),
            kring=KRingConfig(k_ring=2, n_neighbors_per_ring=4),
            line_search=LineSearchConfig(n_coarse_steps=5),
            phases=[
                PhaseConfig(
                    name="epoch_3",
                    l_nlarea=0.1,
                    l_dist=1.0,
                    smoothing_schedule=[4, 0],
                    iters_per_level=5,
                )
            ],
            final_negative_area_removal=FinalNegativeAreaRemovalConfig(
                enabled=True,
                base_averages=4,
                l_dist_ratios=[1e-3, 1e-2, 1e-1],
                iters_per_level=5,
                min_area_pct=0.0,
            ),
            spring_smoothing=SpringSmoothingConfig(n_iterations=2, enabled=True),
            distance_optimal_scale=DistanceOptimalScaleConfig(
                enabled=True, n_sources=15, seed=0
            ),
            align_orientation=False,
            verbose=False,
        )

        backend = PyflattenC2FBackend()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = backend.flatten_mesh(verts, faces, config=cfg)

        fallback_warns = [
            w
            for w in caught
            if "fell back" in str(w.message) or "fallback" in str(w.message)
        ]
        assert not fallback_warns, f"Unexpected C2F fallback: {fallback_warns}"

        assert res.backend == "pyflatten_c2f"
        assert res.uv.shape == (len(verts), 2)
        assert np.all(np.isfinite(res.uv))
        assert res.n_flipped == 0
        assert count_flipped_triangles_np(res.uv, faces) == 0
        assert res.vertex_distortion_pct is not None
        assert res.vertex_distortion_pct.shape == (len(verts),)
        assert np.all(np.isfinite(res.vertex_distortion_pct))
        assert np.isfinite(res.mean_pct_error)
        assert res.elapsed_seconds >= 0.0
        assert res.used_warm_start is False
