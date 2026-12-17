"""Rapid Injective Geodesic-ARAP (RIGA) cortical surface flattening solver.

Orchestrates the four-stage multiscale CPU flattening pipeline across modular
RIGA submodules without any JAX dependency:

1. **Stage 1a — Coarse Exact-Fine-Geodesic SMACOF** (:mod:`.config`,
   :mod:`._geodesic`, :mod:`._geometry`, :mod:`._energies`, :mod:`._optimizers`):
   Decimates large patches, evaluates exact fine-mesh truncated Dijkstra
   geodesics between coarse ``k``-ring pairs, initializes with positive-cotangent
   Tutte, and solves Anderson-accelerated SMACOF + ARAP.
2. **Stage 1b — Guarded Coarse Equiareal Sobolev L-BFGS** (:mod:`._untangle`,
   :mod:`._energies`, :mod:`._optimizers`):
   Locally untangles the coarse scaffold under a displacement guard and polishes
   with coupled geodesic + equiareal + ARAP + Symmetric Dirichlet Sobolev L-BFGS.
3. **Stage 2 — Harmonic Prolongation & Garanzha Untangling** (:mod:`._geometry`,
   :mod:`._energies`, :mod:`._untangle`):
   Lifts coarse coordinates harmonically, relaxes pin artifacts via
   soft-tethered ARAP, and eliminates foldovers via Garanzha continuation.
4. **Stage 3 — Untethered Fine Sobolev Polish & Post-Processing**
   (:mod:`._geodesic`, :mod:`._energies`, :mod:`._optimizers`):
   Optimizes fine ``k``-ring springs, equiareal area, ARAP, and Symmetric
   Dirichlet using flip-free Sobolev L-BFGS, followed by ``SO(2)`` alignment
   and distance-optimal scaling. Small meshes use a single-scale path, and
   valid flip-free inputs warm-start directly into Stage 3.
"""

from __future__ import annotations

import os
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import igl
import numba
import numpy as np
import scipy.sparse as sp
from scipy.sparse import csgraph

from ...distance import _optimal_scale_grid
from ...io import extract_patch_faces, read_patch, read_surface, write_patch
from ...mesh import (
    TopologyError,
    _emit_snapshot,
    _wrap_callback,
    align_to_freesurfer_orientation_ccw,
    compute_3d_surface_area_np,
    count_boundary_loops,
    count_flipped_triangles_np,
    remove_isolated_vertices,
    remove_small_components,
    validate_topology,
)
from ..base import FlattenCancelledError
from ._energies import (  # noqa: F401
    compute_arap_rhs_parallel,
    fine_coupled_fg,
    garanzha_subpatch_fg,
    smacof_coarse_rhs,
)
from ._geodesic import (  # noqa: F401
    KRingSprings,
    _build_edge_graph_csr,
    _degree_balanced_weights,
    build_edge_graph_csr,
    build_kring_fast,
    compute_degree_balanced_weights,
    exact_fine_dijkstra_for_coarse_pairs,
)
from ._geometry import (  # noqa: F401
    TriangleRestFrames,
    _build_positive_cot_laplacian,
    _map_boundary_to_circle,
    _min_normalized_det,
    _trivial_single_triangle_uv,
    _tutte_init_positive_cot,
    assemble_arap_laplacian,
    build_exact_jacobian_laplacian_coo,
    build_positive_cot_laplacian,
    compute_rest_frames,
    compute_tutte_embedding,
    min_normalized_jacobian_det,
    precompute_arap_frames,
    signed_triangle_areas_2d,
)
from ._optimizers import (  # noqa: F401
    _anderson_extrapolate,
    _run_smacof_loop,
    _run_sobolev_lbfgs,
    max_flipfree_step,
    per_face_flipfree_steps,
    sparse_local_velocity_smooth,
)
from ._untangle import untangle_garanzha_all
from .config import RigaConfig

RigaCancelledError = FlattenCancelledError

_COARSE_DECIMATION_FACE_RATIO = 1.5
_MIN_COARSE_FACES = 4
_MIN_COARSE_VERTICES = 4
_MIN_BOUNDARY_VERTICES = 3
_COARSE_DIJKSTRA_RADIUS_MULT = 6.0
_WARM_START_UNTANGLE_PASSES = 3
_WARM_START_MAX_REL_DISP = 0.08
_STAGE1B_UNTANGLE_PASSES = 3
_STAGE1B_MAX_REL_DISP = 0.04
_STAGE1B_SOBOLEV_MASS_COEFF = 0.25
_STAGE1B_MIN_LBFGS_MEM = 10
_STAGE1B_MAX_NUMBA_THREADS = 4
_STAGE1B_SNAP_STRIDE = 2
_STAGE1A_UNBOUNDED_SNAP_STRIDE = 4
_STAGE3_SOBOLEV_MASS_COEFF = 0.4
_DIRECT_SMACOF_MAX_ITERS = 80
_FALLBACK_UNTANGLE_PASSES = 3
_MAX_NUMBA_WORKER_THREADS = 16
_MIN_DET_STRICT = 1e-12
_MIN_DET_FALLBACK_GUARD = 1e-9
_MIN_TARGET_DIST = 1e-12
_MIN_AREA_FLOOR = 1e-300
_LOAD_SMALL_COMPONENT_SIZE = 20
_LOAD_WARN_MEDIUM_THRESHOLD = 100
_SINGLE_TRI_FACES = 1
_SINGLE_TRI_VERTICES = 3


@dataclass(frozen=True)
class _FineMeshContext:
    """Fine-mesh geometry, FEM operators, CSR graph, and run-control callbacks."""

    v3d: np.ndarray
    ref_verts: np.ndarray
    faces: np.ndarray
    n_vertices: int
    orig_area: float
    boundary_loop: np.ndarray
    n_threads: int
    buf_chunks: np.ndarray
    frames: TriangleRestFrames
    vertex_masses: np.ndarray
    l_arap: sp.csc_matrix
    l_pos: sp.csc_matrix
    indptr: np.ndarray
    indices: np.ndarray
    edge_lengths: np.ndarray
    snapshot_callback: Callable | None = None
    snapshot_min_interval_s: float = 0.0
    should_cancel: Callable[[], bool] | None = None
    history: list[dict[str, Any]] | None = None
    t_start: float = 0.0


@dataclass(frozen=True)
class _CoarseScaffold:
    """Decimated coarse disk scaffold, fine anchor map, and harmonic prolongation."""

    vertices: np.ndarray
    faces: np.ndarray
    anchor_fine_idx: np.ndarray
    mq_prolong: igl.min_quad_with_fixed_data
    z_rhs_prolong: np.ndarray
    z0_prolong: np.ndarray
    scaled_frames: TriangleRestFrames
    area_scale: float
    l_arap_scaled: sp.csc_matrix
    l_pos_init: sp.csc_matrix
    boundary_loop: np.ndarray

    def prolong(self, uv_coarse: np.ndarray) -> np.ndarray:
        """Harmonic-prolong coarse 2D coordinates to the fine mesh."""
        return igl.min_quad_with_fixed_solve(
            self.mq_prolong,
            self.z_rhs_prolong,
            np.ascontiguousarray(uv_coarse, dtype=np.float64),
            self.z0_prolong,
        )


def warmup_riga_numba() -> None:
    """Pre-compile RIGA's cached Numba kernels on a tiny 4-vertex disk mesh."""
    v3d = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.866, 0.0], [0.5, 0.289, 0.3]],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.int64)
    cfg = RigaConfig(
        coarse_target_faces=100,
        coarse_smacof_iters=2,
        stage3_iters=2,
        fine_k_ring=2,
        verbose=False,
    )
    flattener = RigaFlattener(cfg)
    flattener.load_arrays(v3d, faces)
    uv_w = flattener.run()
    step_w = np.ones_like(uv_w) * 0.05
    _ = per_face_flipfree_steps(uv_w, step_w, faces)
    ip_w = np.array([0, 3, 6, 9, 12], dtype=np.int32)
    ix_w = np.array([1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2], dtype=np.int32)
    sparse_local_velocity_smooth(
        uv_w, step_w, faces, np.array([0], dtype=np.int32), ip_w, ix_w
    )


def _build_sobolev_preconditioner(
    l_pos: sp.csc_matrix,
    vertex_masses: np.ndarray,
    orig_area: float,
    mass_coeff: float,
) -> tuple[sp.csc_matrix, igl.min_quad_with_fixed_data, bool]:
    """Assemble and Cholesky-factorize ``l_pos + (mass_coeff / orig_area) * M``."""
    n_v = l_pos.shape[0]
    scale = mass_coeff / max(orig_area, _MIN_AREA_FLOOR)
    q_prec = (l_pos + sp.diags(scale * vertex_masses, format="csc")).tocsc()
    mq = igl.min_quad_with_fixed_data()
    ok = igl.min_quad_with_fixed_precompute(
        q_prec, np.array([], dtype=np.int64), sp.csc_matrix((0, n_v)), True, mq
    )
    return q_prec, mq, ok is not False


class RigaFlattener:
    """Multiscale second-order Rapid Injective Geodesic-ARAP surface flattener.

    Mirrors :class:`autoflatten.flatten.SurfaceFlattener` lifecycle methods
    (``load_data``, ``run``, ``save_result``) while also supporting in-memory
    array loading via :meth:`load_arrays` and warm-start optimization.

    Parameters
    ----------
    config : RigaConfig or None, default=None
        Solver hyperparameters and execution settings. Uses default
        :class:`RigaConfig` values when ``None``.

    Attributes
    ----------
    config : RigaConfig
        Active solver configuration.
    vertices : ndarray of shape (V, 3) or None
        Reference 3D coordinates used for FreeSurfer orientation alignment.
    fiducial_vertices : ndarray of shape (V, 3) or None
        Fiducial 3D coordinates used for intrinsic distances and rest areas.
    faces : ndarray of shape (F, 3) or None
        Zero-indexed triangle connectivity array.
    orig_indices : ndarray of shape (V,) or None
        Original base-surface vertex indices for FreeSurfer patch I/O.
    is_border : ndarray of shape (V,) or None
        FreeSurfer border flags per patch vertex.
    orig_area : float or None
        Total 3D surface area of the patch.
    history : list of dict
        Per-iteration diagnostics when ``config.record_history=True``.
    last_kring : tuple of (ndarray, ndarray, ndarray) or None
        Fine-mesh ``(src, dst, target_dist)`` k-ring spring tuple.
    last_mean_pct_error : float
        Mean percentage k-ring geodesic distance error after the last run.
    last_optimal_scale : float or None
        Distance-optimal scale factor applied during post-processing.
    last_flipped_init : int or None
        Initial flipped triangle count prior to Stage 2/3 refinement.
    last_flipped_final : int or None
        Final flipped triangle count after optimization.
    used_warm_start : bool
        Whether the last run accepted a valid flip-free warm start.
    last_stage3_stats : dict
        Summary diagnostics returned by Stage 3 Sobolev L-BFGS.
    last_stage3_stalled : bool
        Whether Stage 3 reported a flip-bound stall or non-finite abort.
    """

    def __init__(self, config: RigaConfig | None = None) -> None:
        """Initialize the RIGA flattener with optional configuration."""
        self.config = config or RigaConfig()
        self.vertices: np.ndarray | None = None
        self.fiducial_vertices: np.ndarray | None = None
        self.faces: np.ndarray | None = None
        self.orig_indices: np.ndarray | None = None
        self.is_border: np.ndarray | None = None
        self.orig_area: float | None = None
        self._boundary_loop: np.ndarray | None = None
        self.history: list[dict[str, Any]] = []
        self.last_kring: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.last_mean_pct_error: float = 0.0
        self.last_optimal_scale: float | None = None
        self.last_flipped_init: int | None = None
        self.last_flipped_final: int | None = None
        self.used_warm_start: bool = False
        self.last_stage3_stats: dict[str, Any] = {}
        self.last_stage3_stalled: bool = False

    def load_arrays(
        self,
        vertices_fiducial: np.ndarray,
        faces: np.ndarray,
        ref_vertices: np.ndarray | None = None,
        orig_indices: np.ndarray | None = None,
        is_border: np.ndarray | None = None,
        validate: bool = False,
    ) -> None:
        """Load an in-memory disk-topology patch without reading files from disk.

        Parameters
        ----------
        vertices_fiducial : ndarray of shape (V, 3)
            Fiducial 3D coordinates used for intrinsic distances and rest areas.
        faces : ndarray of shape (F, 3)
            Zero-indexed triangle vertex indices.
        ref_vertices : ndarray of shape (V, 3) or None, default=None
            Optional reference coordinates for orientation alignment.
        orig_indices : ndarray of shape (V,) or None, default=None
            Optional base-surface vertex indices for patch serialization.
        is_border : ndarray of shape (V,) or None, default=None
            Optional border-vertex flags.
        validate : bool, default=False
            Whether to verify Euler characteristic disk topology on load.

        Raises
        ------
        ValueError
            If the loaded mesh has non-positive 3D surface area.
        TopologyError
            If ``validate=True``, ``config.strict_topology=True``, and the
            mesh does not have Euler characteristic 1.
        """
        v_fid = np.ascontiguousarray(vertices_fiducial, dtype=np.float64)
        f_arr = np.ascontiguousarray(faces, dtype=np.int64)
        v_ref = (
            np.ascontiguousarray(ref_vertices, dtype=np.float64)
            if ref_vertices is not None
            else v_fid
        )
        self.fiducial_vertices = v_fid
        self.vertices = v_ref
        self.faces = f_arr
        self.orig_indices = (
            np.asarray(orig_indices, dtype=np.int64)
            if orig_indices is not None
            else np.arange(len(v_fid), dtype=np.int64)
        )
        self.is_border = (
            np.asarray(is_border, dtype=np.int32)
            if is_border is not None
            else np.zeros(len(v_fid), dtype=np.int32)
        )
        if validate:
            validate_topology(v_ref, f_arr, strict=self.config.strict_topology)
        self._boundary_loop = igl.boundary_loop(f_arr)
        self.orig_area = compute_3d_surface_area_np(v_fid, f_arr)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )

    def load_data(self, patch_path: str, surface_path: str) -> None:
        """Load patch and base fiducial surface, clean components, verify topology.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer 3D patch file (``.patch.3d``).
        surface_path : str
            Path to the base FreeSurfer surface file (e.g., ``lh.fiducial``).

        Raises
        ------
        TopologyError
            If ``config.strict_topology=True`` and the patch fails Euler
            characteristic or single-boundary-loop disk checks.
        ValueError
            If the loaded patch has non-positive 3D surface area.
        """
        if self.config.verbose:
            print("Loading cortical surface patch...")
        orig_vertices, orig_faces = read_surface(surface_path)
        patch_vertices, orig_idx, is_border = read_patch(patch_path)
        patch_faces = extract_patch_faces(orig_faces, orig_idx)

        patch_v_clean, patch_f_clean, used_clean = remove_small_components(
            patch_vertices.astype(np.float64),
            patch_faces,
            max_small_component_size=_LOAD_SMALL_COMPONENT_SIZE,
            warn_medium_threshold=_LOAD_WARN_MEDIUM_THRESHOLD,
        )
        orig_idx = orig_idx[used_clean]
        is_border = is_border[used_clean]

        self.vertices, self.faces, used = remove_isolated_vertices(
            patch_v_clean, patch_f_clean
        )
        fid_patch = orig_vertices[orig_idx].astype(np.float64)
        self.fiducial_vertices, _, _ = remove_isolated_vertices(
            fid_patch, patch_f_clean
        )
        self.orig_indices = orig_idx[used]
        self.is_border = is_border[used]
        if self.config.verbose:
            print(f"Mesh: {len(self.vertices):,} vertices, {len(self.faces):,} faces")

        euler = validate_topology(
            self.vertices, self.faces, strict=self.config.strict_topology
        )
        self._boundary_loop = igl.boundary_loop(self.faces)
        n_loops, loops = count_boundary_loops(self.faces)
        if n_loops != 1:
            loop_sizes = sorted((len(loop) for loop in loops), reverse=True)
            msg = (
                f"Patch has {n_loops} boundary loops (expected 1 for disk topology).\n"
                f"  Loop sizes: {loop_sizes}\n"
                "  Check cut projection for gaps between cuts and medial wall."
            )
            if self.config.strict_topology:
                raise TopologyError(msg)
            print(f"WARNING: {msg}")
        if self.config.verbose:
            print(
                f"Euler characteristic: {euler}, "
                f"Boundary vertices: {len(self._boundary_loop)}"
            )

        self.orig_area = compute_3d_surface_area_np(self.fiducial_vertices, self.faces)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )
        if self.config.verbose:
            print(f"Original 3D patch surface area: {self.orig_area:.2f}")

    def save_result(self, uv: np.ndarray, output_path: str) -> None:
        """Save flattened 2D coordinates to FreeSurfer binary patch format.

        Parameters
        ----------
        uv : ndarray of shape (V, 2)
            Flattened 2D vertex coordinates.
        output_path : str
            Destination file path (e.g., ``lh.autoflatten.flat.patch.3d``).

        Raises
        ------
        RuntimeError
            If called before :meth:`load_data` or :meth:`load_arrays` sets
            ``orig_indices``.
        """
        if self.orig_indices is None:
            raise RuntimeError("Must call load_data before save_result")
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        flat_vertices = np.column_stack([uv, np.zeros(len(uv))])
        write_patch(output_path, flat_vertices, self.orig_indices, self.is_border)
        if self.config.verbose:
            print(f"Saved flattened patch to {output_path}")

    def run(
        self,
        snapshot_callback: Callable | None = None,
        uv_init: np.ndarray | None = None,
        should_cancel: Callable[[], bool] | None = None,
        snapshot_min_interval_s: float = 0.0,
    ) -> np.ndarray:
        """Run the multiscale RIGA flattening optimization.

        Parameters
        ----------
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` snapshots.
        uv_init : ndarray of shape (V, 2) or None, default=None
            Optional warm-start embedding skipping Stages 1 and 2 when valid.
        should_cancel : callable or None, default=None
            Cancellation predicate raising :class:`RigaCancelledError` if true.
        snapshot_min_interval_s : float, default=0.0
            Minimum interval in seconds between intermediate snapshot emissions.

        Returns
        -------
        ndarray of shape (V, 2)
            Flattened 2D vertex coordinates.

        Raises
        ------
        RuntimeError
            If mesh vertices/faces have not been loaded, or if ``libigl >= 2.6.0``
            is missing.
        RigaCancelledError
            If ``should_cancel()`` returns ``True`` during optimization.
        """
        if self.faces is None or (
            self.fiducial_vertices is None and self.vertices is None
        ):
            raise RuntimeError("Must call load_data before run")

        cfg = self.config
        prev_threads = int(numba.get_num_threads())
        threads_overridden = False
        if cfg.n_jobs is not None and cfg.n_jobs > 0:
            cap = int(getattr(numba.config, "NUMBA_NUM_THREADS", prev_threads))
            target = max(1, min(int(cfg.n_jobs), cap))
            if target != prev_threads:
                numba.set_num_threads(target)
                threads_overridden = True
        try:
            return self._run_impl(
                snapshot_callback=snapshot_callback,
                uv_init=uv_init,
                should_cancel=should_cancel,
                snapshot_min_interval_s=snapshot_min_interval_s,
            )
        finally:
            if threads_overridden:
                numba.set_num_threads(prev_threads)

    def _reset_run_state(self) -> None:
        """Clear per-run diagnostic attributes before starting a new solve."""
        self.history = []
        self.last_kring = None
        self.last_mean_pct_error = 0.0
        self.last_optimal_scale = None
        self.last_flipped_init = None
        self.last_flipped_final = None
        self.used_warm_start = False
        self.last_stage3_stats = {}
        self.last_stage3_stalled = False

    def _run_impl(
        self,
        snapshot_callback: Callable | None = None,
        uv_init: np.ndarray | None = None,
        should_cancel: Callable[[], bool] | None = None,
        snapshot_min_interval_s: float = 0.0,
    ) -> np.ndarray:
        """Execute RIGA solver stages inside the configured threading scope."""
        t_start = time.perf_counter()
        cfg = self.config
        cfg.validate()
        if not hasattr(igl, "min_quad_with_fixed_data"):
            raise RuntimeError(
                "RIGA requires libigl>=2.6.0 (missing igl.min_quad_with_fixed_data)."
            )
        self._reset_run_state()
        history = self.history if cfg.record_history else None
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        v3d = np.ascontiguousarray(
            self.fiducial_vertices
            if self.fiducial_vertices is not None
            else self.vertices,
            dtype=np.float64,
        )
        faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        if len(faces) == _SINGLE_TRI_FACES and len(v3d) == _SINGLE_TRI_VERTICES:
            ref_v = np.asarray(
                self.vertices if self.vertices is not None else v3d, dtype=np.float64
            )
            return self._solve_single_triangle(
                v3d, ref_v, faces, snapshot_callback, history, t_start
            )

        fine = self._build_fine_mesh_context(
            snapshot_callback=snapshot_callback,
            snapshot_min_interval_s=snapshot_min_interval_s,
            should_cancel=should_cancel,
            history=history,
            t_start=t_start,
        )
        if cfg.verbose:
            print(
                f"RIGA init: {fine.n_vertices:,} verts, {len(fine.faces):,} faces, "
                f"threads={fine.n_threads} ({time.perf_counter() - t_start:.2f}s)"
            )

        uv, n_flipped_init = self._try_warm_start(fine, uv_init)
        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        fine_springs: KRingSprings | None = None
        if uv is None:
            scaffold = self._prepare_coarse_scaffold(fine)
            if scaffold is not None:
                uv_c = self._run_coarse_stages(scaffold, fine)
                if should_cancel is not None and should_cancel():
                    raise RigaCancelledError()
                uv = self._run_stage2_prolong_and_untangle(uv_c, scaffold, fine)
            else:
                uv, n_flipped_init, fine_springs = self._run_direct_single_scale_init(
                    fine
                )

        if should_cancel is not None and should_cancel():
            raise RigaCancelledError()

        uv, fine_springs, e_s3 = self._run_stage3_fine_polish(uv, fine, fine_springs)
        return self._postprocess_orientation_and_scale(
            uv, fine, fine_springs, n_flipped_init, e_s3
        )

    def _solve_single_triangle(
        self,
        v3d: np.ndarray,
        ref_verts: np.ndarray,
        faces: np.ndarray,
        snapshot_callback: Callable | None,
        history: list[dict[str, Any]] | None,
        t_start: float,
    ) -> np.ndarray:
        """Return exact isometric 2D coordinates for a single-triangle mesh."""
        cfg = self.config
        uv = _trivial_single_triangle_uv(v3d, faces)
        if cfg.align_orientation:
            uv = align_to_freesurfer_orientation_ccw(uv, ref_verts, faces)
        if snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(snapshot_callback, "initial"),
                uv,
                iteration=0,
                energy=0.0,
                n_flipped=0,
            )
        if history is not None:
            history.append(
                {
                    "stage": "final",
                    "iter": 0,
                    "elapsed_s": time.perf_counter() - t_start,
                    "flips": 0,
                    "mean_pct_error": 0.0,
                }
            )
        if cfg.verbose:
            self._print_final_summary(0, 0, 0.0, time.perf_counter() - t_start)
        return uv

    def _build_fine_mesh_context(
        self,
        *,
        snapshot_callback: Callable | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
        history: list[dict[str, Any]] | None = None,
        t_start: float = 0.0,
    ) -> _FineMeshContext:
        """Assemble fine-mesh geometry, FEM Laplacians, and graph CSR structures."""
        v3d = np.ascontiguousarray(
            self.fiducial_vertices
            if self.fiducial_vertices is not None
            else self.vertices,
            dtype=np.float64,
        )
        ref_verts = np.asarray(
            self.vertices if self.vertices is not None else v3d, dtype=np.float64
        )
        faces = np.ascontiguousarray(self.faces, dtype=np.int64)
        n_v = len(v3d)
        orig_area = (
            float(self.orig_area)
            if self.orig_area is not None
            else compute_3d_surface_area_np(v3d, faces)
        )
        bnd = (
            np.asarray(self._boundary_loop)
            if self._boundary_loop is not None
            else igl.boundary_loop(faces)
        )
        if bnd is None or len(bnd) < _MIN_BOUNDARY_VERTICES:
            raise ValueError("Patch has no valid boundary loop (not disk topology).")

        n_threads = max(1, min(_MAX_NUMBA_WORKER_THREADS, int(numba.get_num_threads())))
        buf_chunks = np.zeros((n_threads, n_v, 2), dtype=np.float64)
        frames = compute_rest_frames(v3d, faces)
        m_v = np.bincount(
            faces.ravel(), weights=np.repeat(frames.areas / 3.0, 3), minlength=n_v
        )
        l_arap_f = assemble_arap_laplacian(faces, frames, n_v)
        l_pos_f = build_positive_cot_laplacian(
            l_arap_f, n_v, self.config.tutte_min_cot_weight
        )
        g_csr_f = build_edge_graph_csr(v3d, faces)
        return _FineMeshContext(
            v3d=v3d,
            ref_verts=ref_verts,
            faces=faces,
            n_vertices=n_v,
            orig_area=orig_area,
            boundary_loop=bnd,
            n_threads=n_threads,
            buf_chunks=buf_chunks,
            frames=frames,
            vertex_masses=m_v,
            l_arap=l_arap_f,
            l_pos=l_pos_f,
            indptr=g_csr_f.indptr.astype(np.int32),
            indices=g_csr_f.indices.astype(np.int32),
            edge_lengths=g_csr_f.data,
            snapshot_callback=snapshot_callback,
            snapshot_min_interval_s=snapshot_min_interval_s,
            should_cancel=should_cancel,
            history=history,
            t_start=t_start,
        )

    def _try_warm_start(
        self, fine: _FineMeshContext, uv_init: np.ndarray | None
    ) -> tuple[np.ndarray | None, int]:
        """Validate and locally untangle an optional warm-start 2D embedding."""
        if uv_init is None:
            return None, 0
        cand = np.asarray(uv_init, dtype=np.float64)
        if cand.shape != (fine.n_vertices, 2) or not np.all(np.isfinite(cand)):
            return None, 0

        cand = cand.copy()
        if float(np.sum(signed_triangle_areas_2d(cand, fine.faces))) < 0.0:
            cand[:, 0] = -cand[:, 0]

        fr = fine.frames
        if min_normalized_jacobian_det(cand, fine.faces, fr.areas) <= _MIN_DET_STRICT:
            cand_unt = untangle_garanzha_all(
                cand,
                fine.faces,
                fr.m00,
                fr.m01,
                fr.m11,
                fr.areas,
                max_passes=_WARM_START_UNTANGLE_PASSES,
                local_only=True,
            )
            disp_rms = float(np.sqrt(np.mean(np.sum((cand_unt - cand) ** 2, axis=1))))
            max_disp = _WARM_START_MAX_REL_DISP * np.sqrt(
                max(fine.orig_area, _MIN_AREA_FLOOR)
            )
            if (
                min_normalized_jacobian_det(cand_unt, fine.faces, fr.areas)
                > _MIN_DET_STRICT
                and disp_rms < max_disp
            ):
                cand = cand_unt

        if min_normalized_jacobian_det(cand, fine.faces, fr.areas) <= _MIN_DET_STRICT:
            return None, 0

        n_flipped_init = count_flipped_triangles_np(cand, fine.faces)
        self.used_warm_start = True
        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "warm_start"),
                cand,
                iteration=0,
                energy=0.0,
                n_flipped=0,
            )
        return cand, int(n_flipped_init)

    @staticmethod
    def _decimate_coarse_disk(
        v3d: np.ndarray, faces: np.ndarray, cfg: RigaConfig
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Decimate patch and verify disk topology for coarse multiscale stage."""
        try:
            u_c, g_c, _, idx_i = igl.decimate(
                np.asfortranarray(v3d),
                np.asfortranarray(faces.astype(np.int32)),
                int(cfg.coarse_target_faces),
            )
            u_c, g_c, c2 = remove_isolated_vertices(u_c, g_c)
            idx_i = idx_i[c2]
            g_c = np.ascontiguousarray(g_c, dtype=np.int64)
            if len(g_c) < _MIN_COARSE_FACES or len(u_c) < _MIN_COARSE_VERTICES:
                return None

            adj_c = build_edge_graph_csr(u_c, g_c)
            n_comp, _ = csgraph.connected_components(adj_c, directed=False)
            if n_comp != 1:
                if cfg.verbose:
                    print(
                        f"Coarse decimation produced {n_comp} components; "
                        "falling back to direct fine-mesh path."
                    )
                return None

            n_loops, _ = count_boundary_loops(g_c)
            if n_loops != 1:
                return None
            bnd_c = igl.boundary_loop(g_c)
            if (
                bnd_c is None
                or len(bnd_c) < _MIN_BOUNDARY_VERTICES
                or len(bnd_c) >= len(u_c)
            ):
                return None
            euler = len(u_c) - len(igl.edges(g_c)) + len(g_c)
            return (u_c, g_c, idx_i) if euler == 1 else None
        except Exception as exc:  # noqa: BLE001
            if cfg.verbose:
                print(
                    f"Coarse decimation failed ({exc}); "
                    "falling back to direct fine-mesh path."
                )
            return None

    def _prepare_coarse_scaffold(
        self, fine: _FineMeshContext
    ) -> _CoarseScaffold | None:
        """Decimate fine mesh and construct coarse scaffold and harmonic prolongator."""
        cfg = self.config
        if len(fine.faces) <= int(
            cfg.coarse_target_faces * _COARSE_DECIMATION_FACE_RATIO
        ):
            return None
        coarse_data = self._decimate_coarse_disk(fine.v3d, fine.faces, cfg)
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()
        if coarse_data is None:
            return None

        u_c, g_c, idx_i = coarse_data
        mq_p = igl.min_quad_with_fixed_data()
        try:
            ok_p = igl.min_quad_with_fixed_precompute(
                fine.l_pos,
                idx_i.astype(np.int64),
                sp.csc_matrix((0, fine.n_vertices)),
                True,
                mq_p,
            )
        except RuntimeError:
            ok_p = False
        if ok_p is False:
            return None

        z0_p = np.zeros((0, 2), dtype=np.float64)
        z_rhs_p = np.zeros((fine.n_vertices, 2), dtype=np.float64)
        n_vc = len(u_c)
        frames_c = compute_rest_frames(u_c, g_c)
        l_pos_c = build_positive_cot_laplacian(
            assemble_arap_laplacian(g_c, frames_c, n_vc), n_vc, cfg.tutte_min_cot_weight
        )
        asc = np.sqrt(
            fine.orig_area / max(float(np.sum(frames_c.areas)), _MIN_AREA_FLOOR)
        )
        scaled_frames = TriangleRestFrames(
            m00=frames_c.m00 / asc,
            m01=frames_c.m01 / asc,
            m11=frames_c.m11 / asc,
            areas=frames_c.areas * (asc * asc),
        )
        return _CoarseScaffold(
            vertices=u_c,
            faces=g_c,
            anchor_fine_idx=idx_i,
            mq_prolong=mq_p,
            z_rhs_prolong=z_rhs_p,
            z0_prolong=z0_p,
            scaled_frames=scaled_frames,
            area_scale=float(asc),
            l_arap_scaled=assemble_arap_laplacian(g_c, scaled_frames, n_vc),
            l_pos_init=l_pos_c,
            boundary_loop=igl.boundary_loop(g_c),
        )

    def _build_coarse_exact_geodesic_springs(
        self, scaffold: _CoarseScaffold, fine: _FineMeshContext
    ) -> KRingSprings:
        """Evaluate exact fine-mesh Dijkstra geodesics between coarse k-ring pairs."""
        cfg = self.config
        n_vc = len(scaffold.vertices)
        g_csr_c = build_edge_graph_csr(scaffold.vertices, scaffold.faces)
        eu_c0, ev_c0, ed_c_approx = build_kring_fast(
            g_csr_c.indptr.astype(np.int32),
            g_csr_c.indices.astype(np.int32),
            g_csr_c.data,
            int(cfg.coarse_k_ring),
            float(cfg.coarse_graph_distance_correction),
            fine.n_threads,
        )
        c_csr = sp.csr_matrix(
            (np.arange(len(eu_c0), dtype=np.int32), (eu_c0, ev_c0)), shape=(n_vc, n_vc)
        )
        max_d = (
            float(np.max(ed_c_approx))
            * _COARSE_DIJKSTRA_RADIUS_MULT
            * float(cfg.graph_distance_correction)
            if len(ed_c_approx) > 0
            else 0.0
        )
        ed_exact = exact_fine_dijkstra_for_coarse_pairs(
            fine.indptr,
            fine.indices,
            fine.edge_lengths,
            scaffold.anchor_fine_idx.astype(np.int32),
            c_csr.indptr.astype(np.int32),
            c_csr.indices.astype(np.int32),
            max_d,
            float(cfg.graph_distance_correction),
            fine.n_threads,
        )
        eu_c = np.repeat(np.arange(n_vc, dtype=np.int32), np.diff(c_csr.indptr))
        ev_c = c_csr.indices.astype(np.int32)
        ed_c = np.where(
            ed_exact > 0.0,
            ed_exact,
            np.maximum(
                ed_c_approx[c_csr.data] * scaffold.area_scale,
                max_d / max(float(cfg.graph_distance_correction), _MIN_TARGET_DIST),
            ),
        )
        ew_c = compute_degree_balanced_weights(
            eu_c, ev_c, ed_c, n_vc, fine.orig_area, 1.0
        )
        return KRingSprings(src=eu_c, dst=ev_c, target_dist=ed_c, weights=ew_c)

    def _run_coarse_stages(
        self, scaffold: _CoarseScaffold, fine: _FineMeshContext
    ) -> np.ndarray:
        """Run Stage 1a (Coarse SMACOF) and Stage 1b (Guarded Coarse L-BFGS)."""
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()
        cfg = self.config
        n_vc = len(scaffold.vertices)
        ref_sub = (
            fine.ref_verts[scaffold.anchor_fine_idx] if cfg.align_orientation else None
        )
        uv_c = compute_tutte_embedding(
            scaffold.vertices,
            scaffold.faces,
            scaffold.boundary_loop,
            scaffold.l_pos_init,
            fine.orig_area,
            ref_vertices=ref_sub,
        )
        prolong_fn = scaffold.prolong if fine.snapshot_callback is not None else None
        if fine.snapshot_callback is not None and prolong_fn is not None:
            uv_init_p = prolong_fn(uv_c)
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "initial"),
                uv_init_p,
                iteration=0,
                energy=0.0,
                n_flipped=count_flipped_triangles_np(uv_init_p, fine.faces),
            )

        sp_c = self._build_coarse_exact_geodesic_springs(scaffold, fine)
        sf = scaffold.scaled_frames
        uv_c, e_s1a = _run_smacof_loop(
            uv_c,
            sp_c.src,
            sp_c.dst,
            sp_c.target_dist,
            sp_c.weights,
            scaffold.faces,
            sf.m00,
            sf.m01,
            sf.m11,
            sf.areas,
            scaffold.l_arap_scaled,
            float(cfg.coarse_arap_weight),
            int(cfg.coarse_smacof_iters),
            int(cfg.anderson_memory),
            orig_area=fine.orig_area,
            tol=float(cfg.smacof_tol),
            cb=_wrap_callback(fine.snapshot_callback, "stage1a_coarse"),
            prolong_fn=prolong_fn,
            snap_stride=1 if cfg.smacof_tol > 0.0 else _STAGE1A_UNBOUNDED_SNAP_STRIDE,
            snapshot_min_interval_s=fine.snapshot_min_interval_s,
            should_cancel=fine.should_cancel,
            history=fine.history,
            stage_name="stage1a",
            t0_wall=fine.t_start,
        )
        if cfg.verbose:
            print(
                f"  Stage 1a (Coarse Exact-Geodesic SMACOF, {n_vc:,}v): E={e_s1a:.4f}"
            )
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()

        flips_c_pre = count_flipped_triangles_np(uv_c, scaffold.faces)
        uv_c_unt = untangle_garanzha_all(
            uv_c,
            scaffold.faces,
            sf.m00,
            sf.m01,
            sf.m11,
            sf.areas,
            max_passes=_STAGE1B_UNTANGLE_PASSES,
            local_only=True,
        )
        disp_rms = float(np.sqrt(np.mean(np.sum((uv_c_unt - uv_c) ** 2, axis=1))))
        min_det_c = min_normalized_jacobian_det(uv_c_unt, scaffold.faces, sf.areas)
        guard_ok = (
            min_det_c > _MIN_DET_STRICT
            and disp_rms < _STAGE1B_MAX_REL_DISP * np.sqrt(fine.orig_area)
        )
        if fine.history is not None:
            fine.history.append(
                {
                    "stage": "stage1b_guard",
                    "iter": 0,
                    "elapsed_s": time.perf_counter() - fine.t_start,
                    "flips_pre": int(flips_c_pre),
                    "flips_post": count_flipped_triangles_np(uv_c_unt, scaffold.faces),
                    "min_det_j": float(min_det_c),
                    "disp_rms_rel": float(
                        disp_rms / np.sqrt(max(fine.orig_area, _MIN_AREA_FLOOR))
                    ),
                    "accepted": bool(guard_ok),
                }
            )
        if not guard_ok:
            return uv_c

        l_pos_cs = build_positive_cot_laplacian(
            scaffold.l_arap_scaled, n_vc, cfg.tutte_min_cot_weight
        )
        mc_v = np.bincount(
            scaffold.faces.ravel(),
            weights=np.repeat(sf.areas / 3.0, 3),
            minlength=n_vc,
        )
        qc_prec, mq_cs, ok_cs = _build_sobolev_preconditioner(
            l_pos_cs, mc_v, fine.orig_area, _STAGE1B_SOBOLEV_MASS_COEFF
        )
        if not ok_cs:
            return uv_c

        nt_c = max(1, min(_STAGE1B_MAX_NUMBA_THREADS, fine.n_threads))
        buf_cc = np.zeros((nt_c, n_vc, 2), dtype=np.float64)
        ew_s1b = float(cfg.coarse_polish_ring_weight) * sp_c.weights
        uv_c, e_s1b = _run_sobolev_lbfgs(
            uv_c_unt,
            mq_cs,
            qc_prec,
            lambda u_in, wg: fine_coupled_fg(
                u_in,
                sp_c.src,
                sp_c.dst,
                sp_c.target_dist,
                ew_s1b,
                float(cfg.coarse_polish_stiff_beta),
                scaffold.faces,
                sf.m00,
                sf.m01,
                sf.m11,
                sf.areas,
                float(cfg.coarse_polish_arap_weight),
                float(cfg.coarse_polish_area_weight),
                float(cfg.coarse_polish_symdir_weight),
                buf_cc,
                wg,
            ),
            scaffold.faces,
            sf.areas,
            fine.orig_area,
            int(cfg.coarse_polish_iters),
            max(int(cfg.lbfgs_memory), _STAGE1B_MIN_LBFGS_MEM),
            gtol=float(cfg.lbfgs_gtol),
            ftol=float(cfg.lbfgs_ftol),
            cb=_wrap_callback(fine.snapshot_callback, "stage1b_coarse"),
            prolong_fn=prolong_fn,
            snap_stride=_STAGE1B_SNAP_STRIDE,
            snapshot_min_interval_s=fine.snapshot_min_interval_s,
            should_cancel=fine.should_cancel,
            history=fine.history,
            stage_name="stage1b",
            t0_wall=fine.t_start,
        )
        if cfg.verbose:
            print(f"  Stage 1b (Coarse Equiareal Sobolev L-BFGS): E={e_s1b:.4f}")
        return uv_c

    def _untangle_with_fallback(
        self,
        uv: np.ndarray,
        fine: _FineMeshContext,
        *,
        uv_tutte: np.ndarray | None,
        path_label: str,
    ) -> np.ndarray:
        """Run Stage 2 / direct Garanzha untangling with Tutte safety fallback."""
        cfg = self.config
        fr = fine.frames
        uv = untangle_garanzha_all(
            uv,
            fine.faces,
            fr.m00,
            fr.m01,
            fr.m11,
            fr.areas,
            max_passes=cfg.untangle_max_passes,
            uv_fallback=uv_tutte,
            min_det_margin=float(cfg.untangle_min_det_margin),
        )
        if min_normalized_jacobian_det(uv, fine.faces, fr.areas) <= _MIN_DET_STRICT:
            msg = (
                f"RIGA {path_label} untangling could not eliminate all degeneracies; "
                "falling back to positive-cotangent Tutte initialization."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=3)
            if cfg.verbose:
                print(f"  WARNING: {msg}")
            if uv_tutte is not None:
                uv = uv_tutte.copy()
            else:
                uv = compute_tutte_embedding(
                    fine.v3d,
                    fine.faces,
                    fine.boundary_loop,
                    fine.l_pos,
                    fine.orig_area,
                    ref_vertices=fine.ref_verts if cfg.align_orientation else None,
                )
            if (
                min_normalized_jacobian_det(uv, fine.faces, fr.areas)
                <= _MIN_DET_FALLBACK_GUARD
            ):
                uv = untangle_garanzha_all(
                    uv,
                    fine.faces,
                    fr.m00,
                    fr.m01,
                    fr.m11,
                    fr.areas,
                    max_passes=_FALLBACK_UNTANGLE_PASSES,
                    local_only=True,
                    min_det_margin=0.0,
                )
        return uv

    def _run_stage2_prolong_and_untangle(
        self, uv_coarse: np.ndarray, scaffold: _CoarseScaffold, fine: _FineMeshContext
    ) -> np.ndarray:
        """Prolong coarse embedding, relax soft-tethered ARAP, and untangle folds."""
        uv = scaffold.prolong(uv_coarse)
        flips_prolong = count_flipped_triangles_np(uv, fine.faces)
        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "stage2_prolong"),
                uv,
                iteration=0,
                energy=0.0,
                n_flipped=flips_prolong,
            )

        uv = self._run_stage2_relax(
            uv, fine, _wrap_callback(fine.snapshot_callback, "stage2_local")
        )
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()

        flips_pre_untangle = count_flipped_triangles_np(uv, fine.faces)
        uv = self._untangle_with_fallback(uv, fine, uv_tutte=None, path_label="Stage 2")
        flips_post = count_flipped_triangles_np(uv, fine.faces)
        if fine.history is not None:
            fine.history.append(
                {
                    "stage": "stage2_untangle",
                    "iter": 0,
                    "elapsed_s": time.perf_counter() - fine.t_start,
                    "flips_prolong": int(flips_prolong),
                    "flips_pre_untangle": int(flips_pre_untangle),
                    "flips_post_untangle": int(flips_post),
                    "min_det_j": min_normalized_jacobian_det(
                        uv, fine.faces, fine.frames.areas
                    ),
                }
            )
        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "untangle"),
                uv,
                iteration=0,
                n_flipped=int(flips_post),
            )
        return uv

    def _run_stage2_relax(
        self, uv: np.ndarray, fine: _FineMeshContext, cb: Callable | None
    ) -> np.ndarray:
        """Relax prolonged pin tent-poles with lightly tethered local ARAP solves."""
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()
        cfg = self.config
        fr = fine.frames
        mu_soft = (
            float(cfg.prolong_tether_weight) / max(fine.orig_area, _MIN_AREA_FLOOR)
        ) * fine.vertex_masses
        q_s2 = (fine.l_arap + sp.diags(mu_soft, format="csc")).tocsc()
        mq_s2 = igl.min_quad_with_fixed_data()
        ok_s2 = igl.min_quad_with_fixed_precompute(
            q_s2,
            np.array([], dtype=np.int64),
            sp.csc_matrix((0, fine.n_vertices)),
            True,
            mq_s2,
        )
        if ok_s2 is False:
            raise RuntimeError("Stage 2 ARAP Cholesky factorization failed.")

        z0 = np.zeros((0, 2), dtype=np.float64)
        uv_anchor = uv.copy()
        r2 = np.empty((0, 2), dtype=np.float64)
        e_curr = 0.0
        for it in range(int(cfg.prolong_arap_iters) + 1):
            if fine.should_cancel is not None and fine.should_cancel():
                raise RigaCancelledError()
            if it > 0:
                uv = igl.min_quad_with_fixed_solve(mq_s2, -r2, z0, z0)
            e_curr, r2 = compute_arap_rhs_parallel(
                uv,
                fine.faces,
                fr.m00,
                fr.m01,
                fr.m11,
                fr.areas,
                mu_soft,
                uv_anchor,
                fine.buf_chunks,
            )
            n_fl = count_flipped_triangles_np(uv, fine.faces)
            if fine.history is not None:
                fine.history.append(
                    {
                        "stage": "stage2_local",
                        "iter": it,
                        "elapsed_s": time.perf_counter() - fine.t_start,
                        "energy": float(e_curr),
                        "flips": int(n_fl),
                    }
                )
            if it > 0:
                cb = _emit_snapshot(
                    cb, uv, iteration=it, energy=float(e_curr), n_flipped=int(n_fl)
                )
        if cfg.verbose:
            print(
                f"  Stage 2 (Prolong + Soft ARAP): E={e_curr:.4f}, "
                f"flips_before_untangle={count_flipped_triangles_np(uv, fine.faces)}"
            )
        return uv

    def _run_direct_single_scale_init(
        self, fine: _FineMeshContext
    ) -> tuple[np.ndarray, int, KRingSprings]:
        """Run single-scale Tutte + SMACOF + Garanzha untangling for small patches."""
        cfg = self.config
        fr = fine.frames
        uv = compute_tutte_embedding(
            fine.v3d,
            fine.faces,
            fine.boundary_loop,
            fine.l_pos,
            fine.orig_area,
            ref_vertices=fine.ref_verts if cfg.align_orientation else None,
        )
        uv_tutte = uv.copy()
        n_flipped_init = count_flipped_triangles_np(uv, fine.faces)
        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "initial"),
                uv,
                iteration=0,
                n_flipped=n_flipped_init,
            )

        eu_f, ev_f, ed_f = build_kring_fast(
            fine.indptr,
            fine.indices,
            fine.edge_lengths,
            int(cfg.fine_k_ring),
            float(cfg.graph_distance_correction),
            fine.n_threads,
        )
        ew_base = compute_degree_balanced_weights(
            eu_f, ev_f, ed_f, fine.n_vertices, fine.orig_area, 1.0
        )
        fine_springs = KRingSprings(
            src=eu_f, dst=ev_f, target_dist=ed_f, weights=ew_base
        )
        uv, e_s1 = _run_smacof_loop(
            uv,
            eu_f,
            ev_f,
            ed_f,
            ew_base,
            fine.faces,
            fr.m00,
            fr.m01,
            fr.m11,
            fr.areas,
            fine.l_arap,
            float(cfg.coarse_arap_weight),
            min(int(cfg.coarse_smacof_iters), _DIRECT_SMACOF_MAX_ITERS),
            cfg.anderson_memory,
            orig_area=fine.orig_area,
            tol=float(cfg.smacof_tol),
            cb=_wrap_callback(fine.snapshot_callback, "stage1_global"),
            snapshot_min_interval_s=fine.snapshot_min_interval_s,
            should_cancel=fine.should_cancel,
            history=fine.history,
            stage_name="stage1_global",
            t0_wall=fine.t_start,
        )
        if cfg.verbose:
            print(f"  Stage 1 (Direct k-ring SMACOF): E={e_s1:.4f}")
        if fine.should_cancel is not None and fine.should_cancel():
            raise RigaCancelledError()

        uv = self._untangle_with_fallback(
            uv, fine, uv_tutte=uv_tutte, path_label="direct-path"
        )
        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "untangle"),
                uv,
                iteration=0,
                n_flipped=int(count_flipped_triangles_np(uv, fine.faces)),
            )
        return uv, int(n_flipped_init), fine_springs

    def _run_stage3_fine_polish(
        self,
        uv: np.ndarray,
        fine: _FineMeshContext,
        fine_springs: KRingSprings | None,
    ) -> tuple[np.ndarray, KRingSprings, float]:
        """Run Stage 3 untethered fine k-ring + equiareal Sobolev L-BFGS polish."""
        cfg = self.config
        fr = fine.frames
        if fine_springs is None:
            eu_f, ev_f, ed_f = build_kring_fast(
                fine.indptr,
                fine.indices,
                fine.edge_lengths,
                int(cfg.fine_k_ring),
                float(cfg.graph_distance_correction),
                fine.n_threads,
            )
        else:
            eu_f, ev_f, ed_f = (
                fine_springs.src,
                fine_springs.dst,
                fine_springs.target_dist,
            )

        self.last_kring = (eu_f, ev_f, ed_f)
        ew_f = compute_degree_balanced_weights(
            eu_f,
            ev_f,
            ed_f,
            fine.n_vertices,
            fine.orig_area,
            float(cfg.stage3_ring_weight),
        )
        stage3_springs = KRingSprings(
            src=eu_f, dst=ev_f, target_dist=ed_f, weights=ew_f
        )

        q_prec, mq_s, ok_s = _build_sobolev_preconditioner(
            fine.l_pos, fine.vertex_masses, fine.orig_area, _STAGE3_SOBOLEV_MASS_COEFF
        )
        if not ok_s:
            raise RuntimeError("Stage 3 Sobolev preconditioner factorization failed.")

        s3_stats: dict[str, Any] = {}
        uv, e_s3 = _run_sobolev_lbfgs(
            uv,
            mq_s,
            q_prec,
            lambda u_in, wg: fine_coupled_fg(
                u_in,
                eu_f,
                ev_f,
                ed_f,
                ew_f,
                float(cfg.stage3_stiff_beta),
                fine.faces,
                fr.m00,
                fr.m01,
                fr.m11,
                fr.areas,
                float(cfg.stage3_arap_weight),
                float(cfg.stage3_area_weight),
                float(cfg.stage3_symdir_weight),
                fine.buf_chunks,
                wg,
            ),
            fine.faces,
            fr.areas,
            fine.orig_area,
            int(cfg.stage3_iters),
            int(cfg.lbfgs_memory),
            gtol=float(cfg.lbfgs_gtol),
            ftol=float(cfg.lbfgs_ftol),
            cb=_wrap_callback(fine.snapshot_callback, "stage3_polish"),
            snap_stride=1,
            snapshot_min_interval_s=fine.snapshot_min_interval_s,
            should_cancel=fine.should_cancel,
            history=fine.history,
            stage_name="stage3",
            t0_wall=fine.t_start,
            enable_local_step_smoothing=bool(cfg.stage3_local_step_smoothing),
            stats_out=s3_stats,
        )
        self.last_stage3_stats = s3_stats
        self.last_stage3_stalled = bool(s3_stats.get("stalled", False))
        if self.last_stage3_stalled:
            warn_msg = (
                "RIGA Stage 3 optimization stalled/skipped "
                f"(nonfinite_abort={s3_stats.get('nonfinite_abort', False)}, "
                f"step_sum={s3_stats.get('step_sum', 0.0):.3e}, "
                f"median_step={s3_stats.get('median_step', 0.0):.3e}, "
                f"flip_capped_iters={s3_stats.get('flip_capped_iters', 0)}/"
                f"{s3_stats.get('iters_run', 0)})."
            )
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
            if cfg.verbose:
                print(f"  WARNING: {warn_msg}")
        if cfg.verbose:
            print(f"  Stage 3 (Untethered Sobolev Equiareal L-BFGS): E={e_s3:.4f}")
        return uv, stage3_springs, float(e_s3)

    def _postprocess_orientation_and_scale(
        self,
        uv: np.ndarray,
        fine: _FineMeshContext,
        fine_springs: KRingSprings,
        n_flipped_init: int,
        e_s3: float,
    ) -> np.ndarray:
        """Align output to FreeSurfer projection and apply optimal geodesic scale."""
        cfg = self.config
        n_flipped_final = count_flipped_triangles_np(uv, fine.faces)
        self.last_flipped_init = int(n_flipped_init)
        self.last_flipped_final = int(n_flipped_final)

        if cfg.align_orientation:
            uv = align_to_freesurfer_orientation_ccw(uv, fine.ref_verts, fine.faces)
            if cfg.verbose:
                print("Aligned output to FreeSurfer-projection orientation (CCW)")

        eu_f, ev_f, ed_f = fine_springs.src, fine_springs.dst, fine_springs.target_dist
        d2_k = np.hypot(uv[eu_f, 0] - uv[ev_f, 0], uv[eu_f, 1] - uv[ev_f, 1])
        pos_e = ed_f > _MIN_TARGET_DIST
        s_opt = 1.0
        if cfg.distance_optimal_scale and np.any(pos_e):
            s_opt = _optimal_scale_grid(d2_k[pos_e], ed_f[pos_e])
            if np.isfinite(s_opt) and s_opt > 0.0 and s_opt != 1.0:
                centroid = uv.mean(axis=0, keepdims=True)
                uv = (uv - centroid) * s_opt + centroid
                d2_k = d2_k * s_opt
            self.last_optimal_scale = float(s_opt)
            if cfg.verbose:
                print(f"Distance-optimal output scale: x{s_opt:.4f}")

        total_d3 = float(np.sum(ed_f[pos_e])) if np.any(pos_e) else 0.0
        mean_pct_error = (
            100.0 * float(np.sum(np.abs(d2_k[pos_e] - ed_f[pos_e]))) / total_d3
            if total_d3 > 0.0
            else 0.0
        )
        self.last_mean_pct_error = float(mean_pct_error)

        if fine.snapshot_callback is not None:
            _emit_snapshot(
                _wrap_callback(fine.snapshot_callback, "final"),
                uv,
                iteration=0,
                energy=float(e_s3),
                n_flipped=int(n_flipped_final),
            )
        if fine.history is not None:
            fine.history.append(
                {
                    "stage": "final",
                    "iter": 0,
                    "elapsed_s": time.perf_counter() - fine.t_start,
                    "flips": int(n_flipped_final),
                    "s_opt": float(s_opt),
                    "mean_pct_error": float(mean_pct_error),
                    "min_det_j": min_normalized_jacobian_det(
                        uv, fine.faces, fine.frames.areas
                    ),
                }
            )
        if cfg.verbose:
            self._print_final_summary(
                n_flipped_init,
                n_flipped_final,
                mean_pct_error,
                time.perf_counter() - fine.t_start,
            )
        return uv

    @staticmethod
    def _print_final_summary(
        n_flipped_init: int,
        n_flipped_final: int,
        mean_pct_error: float,
        total_elapsed: float,
    ) -> None:
        """Print FreeSurfer-compatible final flattening summary to stdout."""
        print(f"\n{'=' * 85}")
        print("FINAL RESULT")
        print(f"{'=' * 85}")
        print(f"Flipped triangles: {n_flipped_init} -> {n_flipped_final}")
        print(f"Mean % distance error: {mean_pct_error:.2f}%")
        hours = int(total_elapsed // 3600)
        minutes = int((total_elapsed % 3600) // 60)
        seconds = total_elapsed % 60
        if hours > 0:
            print(f"Total elapsed time: {hours}h {minutes}m {seconds:.1f}s")
        elif minutes > 0:
            print(f"Total elapsed time: {minutes}m {seconds:.1f}s")
        else:
            print(f"Total elapsed time: {seconds:.2f}s")
