"""Cortical surface flattening orchestrator for the PyFlatten backend.

This module provides :class:`SurfaceFlattener`, which coordinates the full
single-scale FreeSurfer-style optimization pipeline:

1. **Patch loading and topology validation**: Extracts disk-topology cortical
   patches, removes small disconnected artifacts, and computes 3D patch area.
2. **K-ring geodesic constraints**: Computes (or loads from cache) truncated
   local geodesic distances across k-ring neighborhoods with optional angular
   sampling.
3. **Initialization**: Generates a 2D starting embedding via flip-free Tutte
   harmonic / LSCM mapping or legacy FreeSurfer normal-axis projection.
4. **Multi-stage optimization**: Runs optional initial negative area removal
   (NAR), multi-epoch Jacobi-smoothed gradient descent with vectorized ray
   line search, final NAR (with optional stretch-stiffened safety polish),
   and Laplacian spring smoothing.
5. **Post-processing**: Aligns output orientation to FreeSurfer projection
   conventions and applies heat-geodesic optimal global rescaling.

Historical symbols from :mod:`._optimizer`, :mod:`._phases`, and
:mod:`...mesh` are re-exported in ``__all__`` for backward compatibility.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import igl
import jax.numpy as jnp
import numpy as np

from ...distance import (
    compute_kring_geodesic_distances,
    compute_kring_geodesic_distances_angular,
    distance_optimal_scale,
    prepare_metric_data,
)
from ...io import extract_patch_faces, read_patch, read_surface, write_patch
from ...mesh import (
    TopologyError,
    _emit_snapshot,
    _wrap_callback,
    align_to_freesurfer_orientation,
    count_boundary_loops,
    freesurfer_projection,
    remove_isolated_vertices,
    remove_small_components,
    scale_to_area,
    validate_topology,
)
from ..base import FlattenCancelledError
from ._optimizer import (
    _LAX_MAP_HAS_BATCH_SIZE,
    _compute_distance_error_jit,
    _fit_quadratic_minimum,
    _FusedOptimizerBundle,
    _get_optimizer_bundle,
    count_flipped_triangles,
    make_energy_fn,
    make_energy_functions,
    make_vectorized_line_search,
    make_weighted_gradient_fn,
)
from ._phases import (
    _apply_area_preserving_scale,
    final_spring_smoothing,
    remove_negative_area,
    run_smoothed_optimization,
)
from .config import NegativeAreaRemovalConfig, PyflattenConfig
from .energy import (
    compute_3d_surface_area,
    prepare_compact_smoothing_data,
    prepare_smoothing_data,
    prepare_undirected_metric_edges,
)
from .init import flipfree_init

__all__ = [
    "_LAX_MAP_HAS_BATCH_SIZE",
    "SurfaceFlattener",
    "_FusedOptimizerBundle",
    "_apply_area_preserving_scale",
    "_compute_distance_error_jit",
    "_fit_quadratic_minimum",
    "_get_optimizer_bundle",
    "align_to_freesurfer_orientation",
    "count_flipped_triangles",
    "final_spring_smoothing",
    "make_energy_fn",
    "make_energy_functions",
    "make_vectorized_line_search",
    "make_weighted_gradient_fn",
    "remove_negative_area",
    "run_smoothed_optimization",
]

_CLEAN_SMALL_COMPONENT_MAX_FACES = 20
_CLEAN_MEDIUM_COMPONENT_WARN_FACES = 100
_DEFAULT_COMPACT_DEGREE_CAP = 8
_MIN_VALID_TARGET_DIST = 1e-6
_PCT_SCALE = 100.0
_PHASE_BANNER_WIDTH = 85

_SAFETY_POLISH_MIN_LAST_LDIST = 0.05
_SAFETY_POLISH_MAX_FLIPPED = 5
_SAFETY_POLISH_MAX_AVERAGES = 16
_SAFETY_POLISH_MAX_ITERS = 12
_SAFETY_POLISH_LDIST_RATIOS = (1e-5, 1e-3, 1e-2)


class SurfaceFlattener:
    """Orchestrate single-scale FreeSurfer-style cortical surface flattening.

    Manages surface patch loading, k-ring geodesic target computation, JAX
    array preparation, multi-phase gradient-smoothed optimization, orientation
    alignment, distance-optimal global scaling, and FreeSurfer patch export.

    Parameters
    ----------
    config : PyflattenConfig or None, default=None
        Flattening configuration specifying k-ring distances, initialization,
        optimization schedules, and post-processing options. If ``None``, a
        default :class:`PyflattenConfig` is constructed.

    Attributes
    ----------
    config : PyflattenConfig
        Active solver configuration.
    vertices : ndarray of shape (V, 3) or None
        Working 3D vertex coordinates used for projection and alignment.
    faces : ndarray of shape (F, 3) or None
        Triangle vertex index connectivity of the cleaned disk patch.
    fiducial_vertices : ndarray of shape (V, 3) or None
        3D fiducial coordinates used for anatomical geodesic distances.
    orig_indices : ndarray of shape (V,) or None
        Original base-surface vertex indices for FreeSurfer patch export.
    is_border : ndarray of shape (V,) or None
        Border vertex flags preserved from the input patch.
    orig_area : float or None
        Original 3D surface area of the loaded patch.
    k_rings : list of ndarray or None
        Per-vertex k-ring neighbor vertex index arrays.
    target_distances : list of ndarray or None
        Per-vertex target 3D geodesic distances corresponding to ``k_rings``.
    avg_neighbors : float or None
        Mean k-ring constraint count per vertex for gradient normalization.
    neighbors_jax : jax.Array or None
        Padded k-ring neighbor indices on device.
    targets_jax : jax.Array or None
        Padded float32 target geodesic distances on device.
    mask_jax : jax.Array or None
        Padded boolean neighbor validity mask on device.
    faces_jax : jax.Array or None
        Triangle face index array on device.
    smooth_neighbors_jax : jax.Array or None
        Padded 1-ring smoothing neighbor indices on device.
    smooth_mask_jax : jax.Array or None
        Padded 1-ring smoothing validity mask on device.
    smooth_counts_jax : jax.Array or None
        Float32 1-ring smoothing denominators (``degree + 1``) on device.
    is_boundary_jax : jax.Array or None
        Boolean mask identifying topological boundary loop vertices.
    last_distance_error : float or None
        Final mean percentage geodesic distance error from the last :meth:`run`.
    last_optimal_scale : float or None
        Global scale factor applied by heat-geodesic rescaling, or ``None``.
    last_flipped_init : int or None
        Flipped triangle count measured immediately after initialization.
    last_flipped_final : int or None
        Flipped triangle count measured at the end of optimization prior to
        post-hoc orientation alignment.

    Notes
    -----
    Implements FreeSurfer's multi-epoch ``mris_flatten`` continuation scheme
    using JAX-accelerated undirected metric energies and compact Jacobi
    gradient smoothing.

    Examples
    --------
    >>> from autoflatten.backend.pyflatten import PyflattenConfig, SurfaceFlattener
    >>> config = PyflattenConfig()
    >>> flattener = SurfaceFlattener(config)
    >>> flattener.load_data("lh.cortex.patch.3d", "lh.fiducial")
    >>> flattener.compute_kring_distances()
    >>> flattener.prepare_optimization()
    >>> uv = flattener.run()
    >>> flattener.save_result(uv, "lh.flat.patch.3d")
    """

    def __init__(self, config: PyflattenConfig | None = None) -> None:
        self.config = config or PyflattenConfig()

        # Mesh data (populated by load_data or load_arrays)
        self.vertices: np.ndarray | None = None
        self.faces: np.ndarray | None = None
        self.fiducial_vertices: np.ndarray | None = None
        self.orig_indices: np.ndarray | None = None
        self.is_border: np.ndarray | None = None
        self.orig_area: float | None = None
        self._boundary_loop: np.ndarray | None = None

        # K-ring data (populated by compute_kring_distances)
        self.k_rings: list | None = None
        self.target_distances: list | None = None
        self.avg_neighbors: float | None = None
        self._padded_neighbors: np.ndarray | None = None
        self._padded_targets: np.ndarray | None = None
        self._padded_mask: np.ndarray | None = None
        self._padded_k_rings_ref: list | None = None

        # Device arrays (populated by prepare_optimization)
        self.neighbors_jax: jnp.ndarray | None = None
        self.targets_jax: jnp.ndarray | None = None
        self.mask_jax: jnp.ndarray | None = None
        self.faces_jax: jnp.ndarray | None = None
        self.smooth_neighbors_jax: jnp.ndarray | None = None
        self.smooth_mask_jax: jnp.ndarray | None = None
        self.smooth_counts_jax: jnp.ndarray | None = None
        self.is_boundary_jax: jnp.ndarray | None = None

        # Compiled operators and run diagnostics
        self._compute_energies: Callable | None = None
        self._grad_J_d: Callable | None = None
        self._grad_J_a: Callable | None = None
        self._undirected_edges: tuple | None = None
        self._compact_smooth: tuple | None = None
        self._optimizer_bundle: _FusedOptimizerBundle | None = None
        self.last_distance_error: float | None = None
        self.last_optimal_scale: float | None = None
        self.last_flipped_init: int | None = None
        self.last_flipped_final: int | None = None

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
            3D fiducial vertex coordinates used for geodesic target distances.
        faces : ndarray of shape (F, 3)
            Triangle vertex index array.
        ref_vertices : ndarray of shape (V, 3) or None, default=None
            Optional reference 3D coordinates used for initial projection,
            surface area, and orientation alignment. Defaults to
            ``vertices_fiducial``.
        orig_indices : ndarray of shape (V,) or None, default=None
            Original base-surface vertex indices. Defaults to ``0..V-1``.
        is_border : ndarray of shape (V,) or None, default=None
            Border flags per vertex. Defaults to all zeros.
        validate : bool, default=False
            If ``True``, validate Euler characteristic ``chi = 1`` via
            :func:`~autoflatten.mesh.validate_topology`.

        Raises
        ------
        TopologyError
            If ``validate=True``, ``config.strict_topology=True``, and the
            mesh does not have Euler characteristic 1.
        ValueError
            If the mesh has non-positive 3D surface area.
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
        self.orig_area = compute_3d_surface_area(v_ref, f_arr)
        if self.orig_area <= 0.0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "Cannot flatten degenerate mesh."
            )

    def load_data(self, patch_path: str, surface_path: str) -> None:
        """Load FreeSurfer patch and fiducial surface files from disk.

        Removes small disconnected components and isolated vertices, checks
        disk topology (Euler characteristic 1 and a single boundary loop), and
        records the 3D patch surface area.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer ``.patch.3d`` file.
        surface_path : str
            Path to the matching FreeSurfer base surface (for example
            ``lh.fiducial``).

        Raises
        ------
        TopologyError
            If ``config.strict_topology=True`` and the cleaned patch fails disk
            topology or single-boundary-loop validation.
        ValueError
            If the cleaned patch has non-positive 3D surface area.
        """
        if self.config.verbose:
            print("Loading cortical surface patch...")

        orig_vertices, orig_faces = read_surface(surface_path)
        patch_vertices, orig_idx, is_border = read_patch(patch_path)
        patch_faces = extract_patch_faces(orig_faces, orig_idx)

        patch_vertices_clean, patch_faces_clean, used_after_clean = (
            remove_small_components(
                patch_vertices.astype(np.float64),
                patch_faces,
                max_small_component_size=_CLEAN_SMALL_COMPONENT_MAX_FACES,
                warn_medium_threshold=_CLEAN_MEDIUM_COMPONENT_WARN_FACES,
            )
        )
        orig_idx = orig_idx[used_after_clean]
        is_border = is_border[used_after_clean]

        self.vertices, self.faces, used = remove_isolated_vertices(
            patch_vertices_clean, patch_faces_clean
        )
        fiducial_patch_vertices = orig_vertices[orig_idx].astype(np.float64)
        self.fiducial_vertices, _, _ = remove_isolated_vertices(
            fiducial_patch_vertices, patch_faces_clean
        )
        self.orig_indices = orig_idx[used]
        self.is_border = is_border[used]

        if self.config.verbose:
            print(f"Mesh: {len(self.vertices):,} vertices, {len(self.faces):,} faces")

        euler = validate_topology(
            self.vertices, self.faces, strict=self.config.strict_topology
        )
        boundary = igl.boundary_loop(self.faces)
        self._boundary_loop = boundary

        n_loops, loops = count_boundary_loops(self.faces)
        if n_loops != 1:
            loop_sizes = sorted([len(loop) for loop in loops], reverse=True)
            msg = (
                f"Patch has {n_loops} boundary loops (expected 1 for disk topology).\n"
                f"  Loop sizes: {loop_sizes}\n"
                f"  This indicates the patch has holes or disconnected boundaries.\n"
                f"  Check the cut projection for gaps between cuts and medial wall."
            )
            if self.config.strict_topology:
                raise TopologyError(msg)
            print(f"WARNING: {msg}")

        if self.config.verbose:
            print(f"Euler characteristic: {euler}, Boundary vertices: {len(boundary)}")

        # Use cleaned patch vertices (cuts/medial wall removed) for target 3D area
        self.orig_area = compute_3d_surface_area(self.vertices, self.faces)
        if self.orig_area <= 0:
            raise ValueError(
                f"Surface has non-positive area ({self.orig_area:.6f}). "
                "This indicates a degenerate mesh that cannot be flattened."
            )
        if self.config.verbose:
            print(f"Original 3D patch surface area: {self.orig_area:.2f}")

    def _load_or_compute_kring_arrays(
        self, cache_path: str | None, tqdm_position: int
    ) -> int:
        """Load cached k-ring arrays or compute and optionally cache them.

        Parameters
        ----------
        cache_path : str or None
            Optional ``.npz`` path to read existing k-ring data from or write
            newly computed arrays to.
        tqdm_position : int
            Progress bar row index forwarded to the distance computation kernel.

        Returns
        -------
        total_neighbors : int
            Total number of directed k-ring distance constraints across all
            vertices.
        """
        if cache_path and os.path.exists(cache_path):
            if self.config.verbose:
                print(f"Loading cached k-ring distances from {cache_path}...")
            with np.load(cache_path, allow_pickle=True) as cached:
                self.k_rings = list(cached["k_rings"])
                self.target_distances = list(cached["target_distances"])
            return sum(len(neighbors) for neighbors in self.k_rings)

        kring_config = self.config.kring
        if kring_config.n_neighbors_per_ring is None:
            if self.config.verbose:
                print(
                    f"Computing {kring_config.k_ring}-ring geodesic distances "
                    "(all neighbors)..."
                )
            neighbors_p, targets_p, mask_p, total_neighbors = (
                compute_kring_geodesic_distances(
                    self.fiducial_vertices,
                    self.faces,
                    kring_config.k_ring,
                    tqdm_position=tqdm_position,
                    return_padded=True,
                )
            )
        else:
            if self.config.verbose:
                n_per_ring = kring_config.n_neighbors_per_ring
                print(
                    f"Computing {kring_config.k_ring}-ring geodesic distances "
                    f"with angular sampling ({n_per_ring}/ring)..."
                )
            neighbors_p, targets_p, mask_p, total_neighbors = (
                compute_kring_geodesic_distances_angular(
                    self.fiducial_vertices,
                    self.faces,
                    kring_config.k_ring,
                    n_samples_per_ring=kring_config.n_neighbors_per_ring,
                    tqdm_position=tqdm_position,
                    return_padded=True,
                )
            )

        counts = mask_p.sum(axis=1)
        self.k_rings = [neighbors_p[v, :c] for v, c in enumerate(counts)]
        self.target_distances = [targets_p[v, :c] for v, c in enumerate(counts)]
        self._padded_neighbors = neighbors_p
        self._padded_targets = targets_p
        self._padded_mask = mask_p
        self._padded_k_rings_ref = self.k_rings

        if cache_path:
            if self.config.verbose:
                print(f"Caching to {cache_path}...")
            cache_dir = os.path.dirname(cache_path)
            if cache_dir:
                os.makedirs(cache_dir, exist_ok=True)
            np.savez(
                cache_path,
                k_rings=np.array(self.k_rings, dtype=object),
                target_distances=np.array(self.target_distances, dtype=object),
            )

        return int(total_neighbors)

    def compute_kring_distances(
        self, cache_path: str | None = None, tqdm_position: int = 0
    ) -> None:
        """Compute or load cached k-ring geodesic distances.

        Parameters
        ----------
        cache_path : str or None, default=None
            Path to ``.npz`` cache file. If ``None``, no caching is performed.
        tqdm_position : int, default=0
            Position of tqdm progress bar for parallel execution.

        Raises
        ------
        RuntimeError
            If called before :meth:`load_data` or :meth:`load_arrays`.
        """
        if self.fiducial_vertices is None:
            raise RuntimeError("Must call load_data before compute_kring_distances")

        self._padded_neighbors = None
        self._padded_targets = None
        self._padded_mask = None
        self._padded_k_rings_ref = None

        total_neighbors = self._load_or_compute_kring_arrays(cache_path, tqdm_position)
        self.avg_neighbors = total_neighbors / len(self.k_rings)

        if self.config.verbose:
            print(
                f"Distance constraints: {total_neighbors:,} edges, "
                f"avg {self.avg_neighbors:.1f} neighbors/vertex"
            )

    def prepare_optimization(self) -> None:
        """Prepare JAX arrays, smoothing operators, and fused optimizer bundle.

        Raises
        ------
        RuntimeError
            If called before :meth:`compute_kring_distances`.
        """
        if self.k_rings is None:
            raise RuntimeError(
                "Must call compute_kring_distances before prepare_optimization"
            )

        # Reuse pre-padded arrays from distance computation when unmodified
        if (
            self._padded_neighbors is not None
            and self._padded_k_rings_ref is self.k_rings
        ):
            neighbors = self._padded_neighbors
            targets = self._padded_targets
            mask = self._padded_mask
        else:
            neighbors, targets, mask = prepare_metric_data(
                self.k_rings, self.target_distances
            )
        self.neighbors_jax = jnp.asarray(neighbors)
        self.targets_jax = jnp.asarray(targets.astype(np.float32, copy=False))
        self.mask_jax = jnp.asarray(mask)

        if self.config.verbose:
            print("Preparing smoothing data...")
        smooth_neighbors, smooth_mask, smooth_counts = prepare_smoothing_data(
            self.faces, len(self.vertices)
        )
        self.smooth_neighbors_jax = jnp.asarray(smooth_neighbors)
        self.smooth_mask_jax = jnp.asarray(smooth_mask)
        self.smooth_counts_jax = jnp.asarray(smooth_counts.astype(np.float32))

        if self.config.verbose:
            print(f"Max vertex degree: {smooth_mask.shape[1]}")

        self.faces_jax = jnp.asarray(self.faces)

        bn, bm, od, on, sc = prepare_compact_smoothing_data(
            self.faces, len(self.vertices), cap_degree=_DEFAULT_COMPACT_DEGREE_CAP
        )
        self._compact_smooth = (
            jnp.asarray(bn),
            jnp.asarray(bm),
            jnp.asarray(od),
            jnp.asarray(on),
            jnp.asarray(sc),
        )
        bnd_balance = bool(getattr(self.config, "boundary_degree_balance", True))
        length_power = float(getattr(self.config, "metric_length_power", 0.0))
        stretch_b = float(getattr(self.config, "stretch_stiffening", 4.0))

        eu, ev, et, ew, err_w, tot_err = prepare_undirected_metric_edges(
            neighbors,
            targets,
            mask,
            boundary_degree_balance=bnd_balance,
            metric_length_power=length_power,
        )
        self._undirected_edges = (
            jnp.asarray(eu),
            jnp.asarray(ev),
            jnp.asarray(et),
            jnp.asarray(ew),
            jnp.asarray(err_w),
            float(tot_err),
        )

        boundary = (
            self._boundary_loop
            if self._boundary_loop is not None
            else igl.boundary_loop(self.faces)
        )
        is_boundary = np.zeros(len(self.vertices), dtype=bool)
        is_boundary[boundary] = True
        self.is_boundary_jax = jnp.asarray(is_boundary)

        if self.config.verbose:
            print(f"Boundary vertices: {len(boundary)}")
            print("Initializing gradient functions...")

        self._compute_energies, self._grad_J_d, self._grad_J_a = make_energy_functions(
            self.neighbors_jax,
            self.targets_jax,
            self.mask_jax,
            self.faces_jax,
            undirected_edges=self._undirected_edges,
            stretch_stiffening=stretch_b,
        )
        self._optimizer_bundle = _FusedOptimizerBundle(
            neighbors_jax=self.neighbors_jax,
            targets_jax=self.targets_jax,
            mask_jax=self.mask_jax,
            faces_jax=self.faces_jax,
            avg_nbrs=self.avg_neighbors,
            undirected_edges=self._undirected_edges,
            compact_smooth=self._compact_smooth,
            stretch_stiffening=stretch_b,
        )

    def initial_projection(self) -> np.ndarray:
        """Compute initial 2D projection, dispatching on ``config.init_method``.

        Returns
        -------
        uv : ndarray of shape (V, 2)
            Initial 2D vertex coordinates.

        Raises
        ------
        RuntimeError
            If ``init_method`` is ``"tutte"`` or ``"lscm"`` and ``orig_area``
            has not been initialized via :meth:`load_data` or
            :meth:`load_arrays`.
        ValueError
            If ``config.init_method`` is not one of ``"tutte"``, ``"lscm"``,
            or ``"freesurfer"``.

        Notes
        -----
        ``"tutte"`` and ``"lscm"`` compute a flip-free (or near-flip-free) map
        via :func:`flipfree_init` rescaled to match ``orig_area`` with
        :func:`~autoflatten.mesh.scale_to_area`. ``"freesurfer"`` applies the
        legacy average-normal projection followed by ``config.initial_scale``.
        """
        method = self.config.init_method
        if method in ("tutte", "lscm"):
            if self.orig_area is None:
                raise RuntimeError(
                    "orig_area is not set; call load_data before initial_projection."
                )
            uv = flipfree_init(
                self.vertices,
                self.faces,
                method=method,
                boundary=self._boundary_loop,
            )
            return scale_to_area(uv, np.asarray(self.faces), self.orig_area)
        if method == "freesurfer":
            uv = freesurfer_projection(self.vertices, self.faces)
            scale = self.config.initial_scale
            if scale != 1.0:
                centroid = np.mean(uv, axis=0)
                uv = (uv - centroid) * scale + centroid
            return uv
        raise ValueError(
            f"Unknown init_method: {method!r}. "
            "Valid values are 'tutte', 'lscm', 'freesurfer'."
        )

    def compute_vertex_distortion_pct(self, uv: np.ndarray) -> np.ndarray:
        """Compute per-vertex mean percentage metric distortion.

        Parameters
        ----------
        uv : ndarray of shape (V, 2)
            2D flatmap vertex coordinates.

        Returns
        -------
        distortion_pct : ndarray of shape (V,) of float64
            Per-vertex mean absolute relative geodesic error in percent across
            incident k-ring edges with target distance above
            ``_MIN_VALID_TARGET_DIST``.
        """
        n_v = len(uv)
        if n_v == 0 or self._undirected_edges is None:
            return np.zeros(n_v, dtype=np.float64)
        eu_j, ev_j, et_j, _, _, _ = self._undirected_edges
        eu = np.asarray(eu_j)
        ev = np.asarray(ev_j)
        et = np.asarray(et_j, dtype=np.float64)
        valid = et > _MIN_VALID_TARGET_DIST
        if not np.any(valid):
            return np.zeros(n_v, dtype=np.float64)
        d2d = np.linalg.norm(uv[ev[valid]] - uv[eu[valid]], axis=1)
        rel = _PCT_SCALE * np.abs(d2d - et[valid]) / et[valid]
        v_sum = np.bincount(eu[valid], weights=rel, minlength=n_v) + np.bincount(
            ev[valid], weights=rel, minlength=n_v
        )
        v_cnt = np.bincount(eu[valid], minlength=n_v) + np.bincount(
            ev[valid], minlength=n_v
        )
        return np.where(v_cnt > 0, v_sum / np.maximum(v_cnt, 1), 0.0)

    def _run_nar_pass(
        self,
        uv: np.ndarray,
        nar_config: NegativeAreaRemovalConfig,
        *,
        phase_name: str,
        orig_area: float | None,
        snapshot_callback: Callable | None,
        should_cancel: Callable[[], bool] | None,
    ) -> np.ndarray:
        """Execute a single negative-area-removal pass with shared solver setup."""
        config = self.config
        return remove_negative_area(
            uv,
            neighbors_jax=self.neighbors_jax,
            targets_jax=self.targets_jax,
            mask_jax=self.mask_jax,
            faces_jax=self.faces_jax,
            smooth_neighbors_jax=self.smooth_neighbors_jax,
            smooth_mask_jax=self.smooth_mask_jax,
            smooth_counts_jax=self.smooth_counts_jax,
            compute_energies_fn=self._compute_energies,
            grad_J_d_fn=self._grad_J_d,
            grad_J_a_fn=self._grad_J_a,
            avg_nbrs=self.avg_neighbors,
            config=nar_config,
            convergence_max_small=config.convergence.max_small,
            convergence_total_small=config.convergence.total_small,
            n_coarse_steps=config.line_search.n_coarse_steps,
            print_every=config.print_every,
            verbose=config.verbose,
            orig_area=orig_area,
            snapshot_callback=_wrap_callback(snapshot_callback, phase_name),
            _optimizer_bundle=self._optimizer_bundle,
            should_cancel=should_cancel,
            max_mm=config.line_search.max_mm,
            min_mm=config.line_search.min_mm,
        )

    def _run_initial_nar_phase(
        self,
        uv: np.ndarray,
        snapshot_callback: Callable | None,
        should_cancel: Callable[[], bool] | None,
    ) -> np.ndarray:
        """Run optional Phase 0 negative area removal before main epochs."""
        nar_cfg = self.config.negative_area_removal
        if not nar_cfg.enabled:
            return uv
        scale_orig_area = self.orig_area if nar_cfg.scale_area else None
        return self._run_nar_pass(
            uv,
            nar_cfg,
            phase_name="nar",
            orig_area=scale_orig_area,
            snapshot_callback=snapshot_callback,
            should_cancel=should_cancel,
        )

    def _run_main_epoch_phases(
        self,
        uv: np.ndarray,
        snapshot_callback: Callable | None,
        should_cancel: Callable[[], bool] | None,
    ) -> np.ndarray:
        """Run all enabled multi-scale gradient-smoothing optimization epochs."""
        config = self.config
        verbose = config.verbose
        for phase_idx, phase in enumerate(config.phases):
            if not phase.enabled:
                continue
            if should_cancel is not None and should_cancel():
                raise FlattenCancelledError()

            if verbose:
                print("\n" + "=" * _PHASE_BANNER_WIDTH)
                print(
                    f"MAIN OPTIMIZATION: Phase {phase_idx + 1} - {phase.name} "
                    f"(l_nlarea={phase.l_nlarea}, l_dist={phase.l_dist})"
                )
                print("=" * _PHASE_BANNER_WIDTH)

            lambda_d = phase.l_dist
            lambda_a = phase.l_nlarea

            if verbose:
                j_d_curr, j_a_curr = self._compute_energies(jnp.asarray(uv))
                print(f"  J_d={float(j_d_curr):.4f}, J_a={float(j_a_curr):.6f}")
                print(f"  l_dist={lambda_d:.2e}, l_nlarea={lambda_a:.2e}")

            base_tol = (
                phase.base_tol
                if phase.base_tol is not None
                else config.convergence.base_tol
            )
            uv = run_smoothed_optimization(
                uv,
                lambda_d=lambda_d,
                lambda_a=lambda_a,
                smoothing_schedule=phase.smoothing_schedule,
                neighbors_jax=self.neighbors_jax,
                targets_jax=self.targets_jax,
                mask_jax=self.mask_jax,
                faces_jax=self.faces_jax,
                smooth_neighbors_jax=self.smooth_neighbors_jax,
                smooth_mask_jax=self.smooth_mask_jax,
                smooth_counts_jax=self.smooth_counts_jax,
                avg_nbrs=self.avg_neighbors,
                iters_per_level=phase.iters_per_level,
                print_every=config.print_every,
                verbose=verbose,
                base_tol=base_tol,
                max_small=config.convergence.max_small,
                total_small_limit=config.convergence.total_small,
                n_coarse_steps=config.line_search.n_coarse_steps,
                grad_J_d_fn=self._grad_J_d,
                grad_J_a_fn=self._grad_J_a,
                snapshot_callback=_wrap_callback(snapshot_callback, phase.name),
                _optimizer_bundle=self._optimizer_bundle,
                should_cancel=should_cancel,
                max_mm=config.line_search.max_mm,
                min_mm=config.line_search.min_mm,
            )

        return uv

    def _run_final_nar_phase(
        self,
        uv: np.ndarray,
        snapshot_callback: Callable | None,
        should_cancel: Callable[[], bool] | None,
    ) -> np.ndarray:
        """Run final negative area removal and optional stretch-stiffened polish."""
        config = self.config
        final_nar = config.final_negative_area_removal
        if not final_nar.enabled:
            return uv

        if config.verbose:
            print("\n" + "=" * _PHASE_BANNER_WIDTH)
            print(
                "FINAL NEGATIVE AREA REMOVAL "
                f"(l_nlarea={final_nar.l_nlarea}, "
                f"l_dist_ratios={final_nar.l_dist_ratios})"
            )
            print("=" * _PHASE_BANNER_WIDTH)

        final_nar_config = NegativeAreaRemovalConfig(
            base_averages=final_nar.base_averages,
            min_area_pct=(
                final_nar.min_area_pct
                if final_nar.min_area_pct is not None
                else config.negative_area_removal.min_area_pct
            ),
            l_nlarea=final_nar.l_nlarea,
            l_dist_ratios=final_nar.l_dist_ratios,
            iters_per_level=final_nar.iters_per_level,
            base_tol=final_nar.base_tol,
            enabled=True,
            scale_area=False,
        )
        uv = self._run_nar_pass(
            uv,
            final_nar_config,
            phase_name="final_nar",
            orig_area=None,
            snapshot_callback=snapshot_callback,
            should_cancel=should_cancel,
        )

        # Safety unflip polish: when stretch_stiffening > 0 and final NAR's last
        # high-l_dist pass leaves >5 flipped triangles on large meshes, run a
        # brief low-l_dist pass to unfold them without relaxing the border.
        if (
            float(getattr(config, "stretch_stiffening", 0.0)) > 0.0
            and final_nar.l_dist_ratios
            and final_nar.l_dist_ratios[-1] >= _SAFETY_POLISH_MIN_LAST_LDIST
            and int(count_flipped_triangles(jnp.asarray(uv), self.faces_jax))
            > _SAFETY_POLISH_MAX_FLIPPED
        ):
            polish_nar_config = NegativeAreaRemovalConfig(
                base_averages=min(_SAFETY_POLISH_MAX_AVERAGES, final_nar.base_averages),
                min_area_pct=0.0,
                l_nlarea=final_nar.l_nlarea,
                l_dist_ratios=list(_SAFETY_POLISH_LDIST_RATIOS),
                iters_per_level=min(
                    _SAFETY_POLISH_MAX_ITERS, final_nar.iters_per_level
                ),
                base_tol=final_nar.base_tol,
                enabled=True,
                scale_area=False,
            )
            uv = self._run_nar_pass(
                uv,
                polish_nar_config,
                phase_name="final_nar_polish",
                orig_area=None,
                snapshot_callback=snapshot_callback,
                should_cancel=should_cancel,
            )

        return uv

    def _run_spring_smoothing_phase(
        self,
        uv: np.ndarray,
        snapshot_callback: Callable | None,
    ) -> np.ndarray:
        """Run optional final FreeSurfer-style Laplacian spring smoothing."""
        config = self.config
        if not config.spring_smoothing.enabled:
            return uv
        return final_spring_smoothing(
            uv,
            faces_jax=self.faces_jax,
            smooth_neighbors_jax=self.smooth_neighbors_jax,
            smooth_mask_jax=self.smooth_mask_jax,
            smooth_counts_jax=self.smooth_counts_jax,
            is_boundary_jax=self.is_boundary_jax,
            neighbors_jax=self.neighbors_jax,
            targets_jax=self.targets_jax,
            mask_jax=self.mask_jax,
            config=config.spring_smoothing,
            verbose=config.verbose,
            snapshot_callback=_wrap_callback(snapshot_callback, "smoothing"),
        )

    def _postprocess_orientation_and_scale(self, uv: np.ndarray) -> np.ndarray:
        """Align output orientation and apply optional heat-geodesic rescaling."""
        config = self.config
        verbose = config.verbose

        if getattr(config, "align_orientation", True):
            uv = align_to_freesurfer_orientation(uv, self.vertices, self.faces)
            if verbose:
                print("Aligned output to FreeSurfer-projection orientation")

        dos = config.distance_optimal_scale
        if dos.enabled:
            ref_vertices = (
                self.fiducial_vertices
                if self.fiducial_vertices is not None
                else self.vertices
            )
            try:
                s_opt = distance_optimal_scale(
                    ref_vertices,
                    self.faces,
                    uv,
                    n_sources=dos.n_sources,
                    seed=dos.seed,
                )
            except Exception as exc:  # noqa: BLE001
                # Never discard a completed flatten if post-hoc heat-geodesic
                # rescaling fails
                s_opt = 1.0
                if verbose:
                    print(
                        f"Distance-optimal output scale failed ({exc}); "
                        "leaving unscaled"
                    )
            if not np.isfinite(s_opt) or s_opt <= 0:
                s_opt = 1.0
            if s_opt != 1.0:
                centroid = uv.mean(axis=0)
                uv = (uv - centroid) * s_opt + centroid
            self.last_optimal_scale = float(s_opt)
            if verbose:
                print(f"Distance-optimal output scale: x{s_opt:.4f}")

        return uv

    @staticmethod
    def _print_final_summary(
        n_flipped_init: int,
        n_flipped_final: int,
        mean_pct_error: float,
        total_elapsed: float,
    ) -> None:
        """Print final optimization summary block matching report log parsers."""
        print(f"\n{'=' * _PHASE_BANNER_WIDTH}")
        print("FINAL RESULT")
        print(f"{'=' * _PHASE_BANNER_WIDTH}")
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
            print(f"Total elapsed time: {seconds:.1f}s")

    def run(
        self,
        snapshot_callback: Callable | None = None,
        uv_init: np.ndarray | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> np.ndarray:
        """Run the complete cortical surface flattening optimization pipeline.

        Parameters
        ----------
        snapshot_callback : callable or None, default=None
            Optional callback receiving ``(uv, metadata)`` snapshots at
            initialization and during optimization stages.
        uv_init : ndarray of shape (V, 2) or None, default=None
            Optional initial 2D coordinates bypassing
            :meth:`initial_projection`.
        should_cancel : callable or None, default=None
            Optional zero-argument predicate polled between stages; returning
            ``True`` raises :class:`~autoflatten.backend.base.FlattenCancelledError`.

        Returns
        -------
        uv : ndarray of shape (V, 2)
            Final flattened 2D coordinates.

        Raises
        ------
        RuntimeError
            If called before :meth:`prepare_optimization`.
        FlattenCancelledError
            If ``should_cancel()`` returns ``True``.
        """
        if self._compute_energies is None:
            raise RuntimeError("Must call prepare_optimization before run")

        if should_cancel is not None and should_cancel():
            raise FlattenCancelledError()

        total_start_time = time.time()
        verbose = self.config.verbose
        self.last_distance_error = None
        self.last_optimal_scale = None
        self.last_flipped_init = None
        self.last_flipped_final = None

        if verbose:
            print("\n" + "=" * _PHASE_BANNER_WIDTH)
            print("FREESURFER-STYLE OPTIMIZATION (Vectorized Quadratic Line Search)")
            print("=" * _PHASE_BANNER_WIDTH)

        uv = (
            np.asarray(uv_init, dtype=np.float64)
            if uv_init is not None
            else self.initial_projection()
        )
        snapshot_callback = _emit_snapshot(snapshot_callback, uv, phase="initial")

        uv_jax = jnp.asarray(uv)
        n_flipped_init = int(count_flipped_triangles(uv_jax, self.faces_jax))
        self.last_flipped_init = n_flipped_init
        if verbose:
            print(f"Initial projection: {n_flipped_init} flipped triangles")

        j_d_init, j_a_init = self._compute_energies(uv_jax)
        if verbose:
            print(
                f"Initial energies: J_d={float(j_d_init):.4f}, "
                f"J_a={float(j_a_init):.4f}"
            )
            ratio_str = (
                f"{float(j_d_init) / float(j_a_init):.2e}"
                if float(j_a_init) > 0
                else "inf"
            )
            print(f"Raw ratio J_d/J_a = {ratio_str}")

        uv = self._run_initial_nar_phase(
            uv, snapshot_callback=snapshot_callback, should_cancel=should_cancel
        )
        uv = self._run_main_epoch_phases(
            uv, snapshot_callback=snapshot_callback, should_cancel=should_cancel
        )
        uv = self._run_final_nar_phase(
            uv, snapshot_callback=snapshot_callback, should_cancel=should_cancel
        )
        uv = self._run_spring_smoothing_phase(uv, snapshot_callback=snapshot_callback)

        # Measure flipped count BEFORE alignment: align_to_freesurfer_orientation
        # may apply an improper reflection (det < 0) to match FreeSurfer
        # chirality, which reverses every triangle's signed area.
        n_flipped_final = int(count_flipped_triangles(jnp.asarray(uv), self.faces_jax))
        self.last_flipped_final = n_flipped_final

        uv = self._postprocess_orientation_and_scale(uv)

        uv_jax = jnp.asarray(uv)
        mean_pct_error = float(
            _compute_distance_error_jit(
                uv_jax, self.neighbors_jax, self.targets_jax, self.mask_jax
            )
        )
        self.last_distance_error = mean_pct_error

        total_elapsed = time.time() - total_start_time
        if verbose:
            self._print_final_summary(
                n_flipped_init, n_flipped_final, mean_pct_error, total_elapsed
            )

        return uv

    def save_result(self, uv: np.ndarray, output_path: str) -> None:
        """Save flattened 2D coordinates in FreeSurfer patch format.

        Parameters
        ----------
        uv : ndarray of shape (V, 2)
            Flattened 2D vertex coordinates.
        output_path : str
            Destination path for the FreeSurfer ``.flat.patch.3d`` file.

        Raises
        ------
        RuntimeError
            If called before :meth:`load_data` or :meth:`load_arrays`.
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
