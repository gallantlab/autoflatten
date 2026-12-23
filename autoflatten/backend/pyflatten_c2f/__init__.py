"""PyFlatten coarse-to-fine multigrid JAX backend.

Implements :class:`PyflattenC2FBackend`, which solves cortical surface
flattening in two stages: quadric mesh decimation followed by coarse k-ring
optimization and intrinsic graph-Voronoi plus Jacobi harmonic prolongation,
then fine-mesh polishing via
:class:`~autoflatten.backend.pyflatten.solver.SurfaceFlattener`.

Notes
-----
This package is strictly JAX-free at import time. Both
:mod:`~autoflatten.backend.pyflatten.solver` and :mod:`.solver` are imported
lazily inside :meth:`PyflattenC2FBackend._flatten_file`, inside
:meth:`PyflattenC2FBackend.flatten_mesh` after
:func:`~autoflatten.backend._threading.configure_threading`, or via
:func:`__getattr__`, so CPU/XLA thread settings take effect before JAX
initializes.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ...mesh import count_flipped_triangles_np
from .._threading import configure_threading
from ..base import FlattenBackend, MeshFlattenResult, _throttle_snapshot_callback
from ..pyflatten import _check_pyflatten_available
from ..pyflatten.config import get_kring_cache_filename
from .config import CoarseToFineConfig, PyflattenC2FConfig

_LAZY_SOLVER_EXPORTS: tuple[str, ...] = (
    "coarse_to_fine_init",
    "prolongate_intrinsic_numba",
    "run_c2f_flattener",
)


class PyflattenC2FBackend(FlattenBackend):
    """Coarse-to-fine multigrid JAX-accelerated flattening backend.

    Uses quadric decimation and a coarse k-ring solve to unfold global
    cortical geometry, lifts the coarse embedding back to the fine mesh via
    intrinsic graph-Voronoi and Jacobi harmonic prolongation, and finishes with
    reduced-smoothing fine-mesh k-ring optimization.

    Attributes
    ----------
    name : str
        Canonical backend registry key (``"pyflatten_c2f"``).
    label : str
        Human-readable backend label (``"PyFlatten Coarse-to-Fine (JAX)"``).
    badge_tone : str
        UI badge color identifier (``"violet"``).
    config_class : type of PyflattenC2FConfig
        Configuration dataclass paired with this backend.
    supports_in_memory : bool
        True; supports in-memory solving via :meth:`flatten_mesh`.
    uses_jax : bool
        True; configures XLA threading prior to lazy JAX solver imports.
    default_snapshot_every : int
        Default iteration stride for optimization snapshot capture (``10``).

    Notes
    -----
    Instantiating :class:`PyflattenC2FBackend` does not import JAX or initialize
    XLA. Solver modules are loaded only when flattening executes.
    """

    name = "pyflatten_c2f"
    label = "PyFlatten Coarse-to-Fine (JAX)"
    badge_tone = "violet"
    config_class = PyflattenC2FConfig
    supports_in_memory = True
    uses_jax = True
    default_snapshot_every = 10

    def is_available(self) -> bool:
        """Check whether PyFlatten C2F runtime dependencies are importable.

        Returns
        -------
        available : bool
            True if ``jax``, ``igl``, and ``numba`` can all be imported in the
            current Python environment, False otherwise.
        """
        return _check_pyflatten_available()

    def get_install_instructions(self) -> str:
        """Return installation instructions for missing backend dependencies.

        Returns
        -------
        instructions : str
            Multi-line pip installation instructions covering standard CPU
            and optional CUDA GPU environments.
        """
        return (
            "PyFlatten Coarse-to-Fine backend requires JAX, libigl, and numba.\n"
            "Install with: pip install autoflatten\n"
            "For GPU acceleration: pip install autoflatten[cuda]"
        )

    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: PyflattenC2FConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Flatten a FreeSurfer patch file using coarse-to-fine initialization.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer ``.patch.3d`` file.
        surface_path : str
            Path to the base FreeSurfer surface file (e.g., ``lh.fiducial``
            or ``lh.smoothwm``).
        output_path : str
            Destination path for the flattened ``.flat.patch.3d`` file.
        config : PyflattenC2FConfig
            Resolved backend configuration instance.
        subject : str or None, default=None
            Optional FreeSurfer subject identifier passed by
            :meth:`FlattenBackend.flatten`. Unused during file solving because
            outputs are written directly to ``output_path``.
        snapshot_callback : callable or None, default=None
            Optional callback ``callback(uv, metadata)`` receiving intermediate
            2D coordinate snapshots of shape ``(n_vertices, 2)``.
        snapshot_min_interval_s : float, default=0.0
            Minimum elapsed wall-clock interval in seconds between intermediate
            snapshot callback invocations.
        should_cancel : callable or None, default=None
            Optional zero-argument predicate polled during optimization; when
            it returns True, solving aborts with :class:`FlattenCancelledError`.

        Returns
        -------
        result : dict of {str: Any}
            Dictionary containing:

            - ``"solver_metrics"``: dict with ``"solver_distance_error"``,
              ``"log_distance_error"``, ``"flipped_init"``, and
              ``"distance_optimal_scale"``.
            - ``"snapshot_mesh"``: tuple ``(vertices, faces, orig_indices)``
              describing the cleaned patch mesh for snapshot serialization.

        Raises
        ------
        FlattenCancelledError
            If ``should_cancel()`` returns True during coarse or fine solving.
        TopologyError
            If the loaded patch fails disk-topology validation when
            ``config.strict_topology`` is True.

        Notes
        -----
        :meth:`FlattenBackend.flatten` invokes ``configure_threading`` before
        calling this method, so importing ``SurfaceFlattener`` and
        ``run_c2f_flattener`` locally keeps package import JAX-free while
        honoring ``config.n_jobs``.
        """
        from ..pyflatten.solver import SurfaceFlattener
        from .solver import run_c2f_flattener

        if config.verbose:
            print(
                f"  K-ring: {config.kring.k_ring}, "
                f"neighbors/ring: {config.kring.n_neighbors_per_ring}"
            )
            print(
                f"  Coarse target faces: {config.coarse.target_faces}, "
                f"coarse_k_ring: {config.coarse.coarse_k_ring}"
            )

        flattener = SurfaceFlattener(config)
        flattener.load_data(patch_path, surface_path)

        cache_path = None
        if config.cache_distances:
            cache_path = get_kring_cache_filename(output_path, config.kring)

        uv = run_c2f_flattener(
            flattener,
            config,
            cache_path=cache_path,
            snapshot_callback=_throttle_snapshot_callback(
                snapshot_callback, snapshot_min_interval_s
            ),
            should_cancel=should_cancel,
        )
        flattener.save_result(uv, output_path)

        return {
            "solver_metrics": {
                "solver_distance_error": flattener.last_distance_error,
                "log_distance_error": flattener.last_distance_error,
                "flipped_init": flattener.last_flipped_init,
                "distance_optimal_scale": flattener.last_optimal_scale,
            },
            "snapshot_mesh": (
                flattener.vertices,
                flattener.faces,
                flattener.orig_indices,
            ),
        }

    def flatten_mesh(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        config: PyflattenC2FConfig | str | dict[str, Any] | None = None,
        *,
        preset: str = "default",
        overrides: dict[str, Any] | list[str] | None = None,
        n_jobs: int | None = None,
        verbose: bool | None = None,
        ref_vertices: np.ndarray | None = None,
        uv_init: np.ndarray | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> MeshFlattenResult:
        """Flatten an in-memory disk-topology triangle mesh with C2F multigrid.

        Parameters
        ----------
        vertices : ndarray of shape (n_vertices, 3)
            3D fiducial vertex coordinates used for k-ring geodesic distance
            targets and coarse quadric decimation.
        faces : ndarray of shape (n_faces, 3)
            Triangle face vertex indices into ``vertices``.
        config : PyflattenC2FConfig, str, dict, or None, default=None
            Explicit configuration object, path to a JSON configuration file,
            override mapping, or None to use ``preset`` defaults.
        preset : str, default="default"
            Named preset passed to :meth:`PyflattenC2FConfig.from_preset`
            (``"default"``, ``"fast"``, or ``"interactive"``) when ``config``
            is not already a :class:`PyflattenC2FConfig` instance.
        overrides : dict or list of str or None, default=None
            Strict configuration overrides as a mapping or ``KEY=VALUE``
            strings (supporting dotted nested keys such as
            ``"coarse.target_faces=4000"``).
        n_jobs : int or None, default=None
            Optional override for CPU thread count (``-1`` uses all CPUs).
        verbose : bool or None, default=None
            Optional override controlling solver progress output.
        ref_vertices : ndarray of shape (n_vertices, 3) or None, default=None
            Optional reference 3D coordinates (e.g., inflated or spherical
            surface) used for initial 2D projection when coarse initialization
            falls back to single-scale initialization. Defaults to ``vertices``.
        uv_init : ndarray of shape (n_vertices, 2) or None, default=None
            Optional warm-start 2D coordinates bypassing coarse-to-fine
            initialization.
        snapshot_callback : callable or None, default=None
            Optional callback ``callback(uv, metadata)`` receiving intermediate
            2D coordinate snapshots.
        snapshot_min_interval_s : float, default=0.0
            Minimum elapsed wall-clock interval in seconds between intermediate
            snapshot callback invocations.
        should_cancel : callable or None, default=None
            Optional zero-argument cancellation predicate polled during
            optimization.

        Returns
        -------
        result : MeshFlattenResult
            In-memory flattening result containing ``uv`` coordinates,
            ``backend="pyflatten_c2f"``, ``elapsed_seconds``, ``n_flipped``,
            ``mean_pct_error``, ``vertex_distortion_pct``, and
            ``used_warm_start``.

        Raises
        ------
        TypeError
            If ``config`` is an unsupported type or a config instance for a
            different backend.
        ValueError
            If ``preset`` or an override key is invalid, if both a config
            instance and a non-default ``preset`` are supplied, or if the input
            mesh has non-positive 3D surface area.
        FlattenCancelledError
            If ``should_cancel()`` returns True during coarse or fine solving.

        Notes
        -----
        :func:`~autoflatten.backend._threading.configure_threading` is called
        before importing
        :class:`~autoflatten.backend.pyflatten.solver.SurfaceFlattener` and
        :func:`~autoflatten.backend.pyflatten_c2f.solver.run_c2f_flattener` so
        ``XLA_FLAGS`` and BLAS/Numba thread limits take effect prior to lazy
        JAX initialization.
        """
        cfg = self.build_config(
            config,
            preset=preset,
            overrides=overrides,
            n_jobs=n_jobs,
            verbose=verbose,
        )
        configure_threading(cfg.n_jobs, configure_xla=self.uses_jax)

        from ..pyflatten.solver import SurfaceFlattener
        from .solver import run_c2f_flattener

        t0 = time.perf_counter()

        flattener = SurfaceFlattener(cfg)
        flattener.load_arrays(vertices, faces, ref_vertices=ref_vertices)
        uv = run_c2f_flattener(
            flattener,
            cfg,
            snapshot_callback=_throttle_snapshot_callback(
                snapshot_callback, snapshot_min_interval_s
            ),
            uv_init=uv_init,
            should_cancel=should_cancel,
        )
        elapsed = time.perf_counter() - t0
        n_flipped = count_flipped_triangles_np(uv, np.asarray(faces))
        v_dist = flattener.compute_vertex_distortion_pct(uv)
        mean_err = float(flattener.last_distance_error or 0.0)

        return MeshFlattenResult(
            uv=uv,
            backend=self.name,
            elapsed_seconds=elapsed,
            n_flipped=int(n_flipped),
            mean_pct_error=mean_err,
            vertex_distortion_pct=v_dist,
            used_warm_start=uv_init is not None,
        )


def __getattr__(name: str) -> Any:
    """Lazily import solver symbols on first attribute access.

    Parameters
    ----------
    name : str
        Attribute name requested on :mod:`autoflatten.backend.pyflatten_c2f`.

    Returns
    -------
    value : Any
        Resolved symbol imported from :mod:`.solver` and cached in module
        globals.

    Raises
    ------
    AttributeError
        If ``name`` is not one of the lazily exported solver symbols.

    Notes
    -----
    Deferring import of :mod:`.solver` keeps package import free of JAX and
    XLA initialization until a solver function is explicitly requested.
    """
    if name in _LAZY_SOLVER_EXPORTS:
        mod = importlib.import_module(".solver", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CoarseToFineConfig",
    "PyflattenC2FBackend",
    "PyflattenC2FConfig",
    "coarse_to_fine_init",
    "prolongate_intrinsic_numba",
    "run_c2f_flattener",
]
