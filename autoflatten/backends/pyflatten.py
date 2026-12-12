"""Pyflatten backend (JAX-accelerated flattening).

This module provides the pyflatten backend for cortical surface flattening,
using JAX-accelerated gradient descent optimization.
"""

from typing import Optional
import warnings

from .base import FlattenBackend

# Import threading configuration (does NOT import JAX)
from ..flatten.threading import configure_threading


def _check_pyflatten_available() -> bool:
    """Check if pyflatten dependencies are available."""
    import logging

    logger = logging.getLogger(__name__)

    missing = []
    for module in ["jax", "igl", "numba"]:
        try:
            __import__(module)
        except ImportError as e:
            missing.append(f"{module}: {e}")

    if missing:
        logger.debug(f"Pyflatten dependencies unavailable: {'; '.join(missing)}")
        return False
    return True


class PyflattenBackend(FlattenBackend):
    """Pyflatten backend using JAX-accelerated optimization.

    This backend uses the autoflatten.flatten module for cortical surface
    flattening with JAX-accelerated gradient descent and vectorized line search.
    """

    @property
    def name(self) -> str:
        return "pyflatten"

    def is_available(self) -> bool:
        """Check if pyflatten dependencies are available."""
        return _check_pyflatten_available()

    def get_install_instructions(self) -> str:
        return (
            "Pyflatten backend requires JAX, libigl, and numba.\n"
            "Install with: pip install autoflatten\n"
            "For GPU acceleration: pip install autoflatten[cuda]"
        )

    def flatten(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        verbose: bool = True,
        k_ring: int = 7,
        n_neighbors_per_ring: Optional[int] = 12,
        skip_phases: Optional[list] = None,
        skip_spring_smoothing: bool = False,
        skip_neg_area: bool = False,
        neg_area: bool = False,
        init_method: Optional[str] = None,
        n_coarse_steps: Optional[int] = None,
        config_path: Optional[str] = None,
        n_jobs: int = -1,
        cache_distances: bool = False,
        tqdm_position: int = 0,
        print_every: Optional[int] = None,
        snapshot_path: Optional[str] = None,
        snapshot_every: int = 10,
        coarse_to_fine: bool = False,
        fast: bool = False,
        **kwargs,
    ) -> str:
        """Flatten a cortical surface patch using pyflatten.

        Parameters
        ----------
        patch_path : str
            Path to the input patch file
        surface_path : str
            Path to the base surface file (fiducial or white)
        output_path : str
            Path for the output flat patch file
        verbose : bool
            Whether to print progress messages
        k_ring : int
            Number of neighborhood rings for distance computation
        n_neighbors_per_ring : int or None
            Number of angular samples per ring (None = use all neighbors)
        skip_phases : list of str, optional
            Phase names to skip (e.g., ['epoch_3'])
        skip_spring_smoothing : bool
            Whether to skip final spring smoothing
        skip_neg_area : bool
            Whether to skip the initial negative area removal phase. Retained for
            backward compatibility: initial NAR is off by default (see ``neg_area``),
            so this is a no-op unless ``neg_area`` was also requested. If both are
            passed, ``skip_neg_area`` wins.
        neg_area : bool
            Whether to run the initial negative-area-removal phase. Off by default,
            since the default flip-free (Tutte) init starts with zero flipped
            triangles; useful mainly with ``init_method="freesurfer"``.
        init_method : {"tutte", "lscm", "freesurfer"}, optional
            Initial 2D projection method. ``"tutte"`` is a flip-free harmonic map;
            ``"lscm"`` is a least-squares conformal map (not guaranteed flip-free);
            ``"freesurfer"`` is the legacy normal-axis projection. If None, leaves
            whatever the config carries (``FlattenConfig.init_method``, default
            ``"tutte"``), so a ``config_path`` JSON can set it.
        n_coarse_steps : int, optional
            Number of log-spaced line-search step sizes to evaluate. If None,
            uses the config default (15). Lower values (e.g. 7) trade a small
            amount of distortion for faster convergence.
        config_path : str, optional
            Path to JSON config file for custom configuration
        n_jobs : int
            Number of parallel jobs (-1 = use all CPUs)
        cache_distances : bool
            Whether to cache computed k-ring distances
        tqdm_position : int
            Position of tqdm progress bar (for stacking bars in parallel execution)
        print_every : int, optional
            Print progress every N iterations. If None, uses the config default
            (100), keeping batched XLA multi-step execution active and
            preserving any value from ``config_path``.
        snapshot_path : str, optional
            If provided, save intermediate UV snapshots to this ``.npz``
            file for animation. See :class:`autoflatten.animation.SnapshotCollector`.
        snapshot_every : int
            Save a snapshot every N optimization iterations (default: 10).
            Only used when *snapshot_path* is set.
        coarse_to_fine : bool
            If True (and ``config_path`` is None), use the coarse-to-fine
            multigrid configuration preset (``coarse_to_fine_fast`` when
            ``fast=True``, otherwise ``coarse_to_fine_default``).
        fast : bool
            Whether the ``--fast`` speed preset was requested. Used to select
            ``coarse_to_fine_fast`` cleanly even when individual parameters like
            ``n_neighbors_per_ring`` are customized.
        **kwargs
            Additional arguments (ignored)

        Returns
        -------
        str
            Path to the output flat patch file
        """
        # Configure threading BEFORE importing JAX-dependent modules
        configure_threading(n_jobs)

        # Import here to allow lazy loading and graceful fallback
        from ..flatten import (
            SurfaceFlattener,
            FlattenConfig,
            setup_logging,
            restore_logging,
            get_kring_cache_filename,
        )

        # Load or create configuration
        if config_path is not None:
            config = FlattenConfig.from_json_file(config_path)
            if coarse_to_fine:
                warnings.warn(
                    "coarse_to_fine is ignored when config_path is provided; set "
                    "coarse_to_fine.enabled=true in the JSON config instead.",
                    UserWarning,
                    stacklevel=2,
                )
        elif coarse_to_fine:
            use_fast = fast or (n_neighbors_per_ring == 6 and n_coarse_steps == 7)
            config = (
                FlattenConfig.coarse_to_fine_fast()
                if use_fast
                else FlattenConfig.coarse_to_fine_default()
            )
        else:
            config = FlattenConfig()

        # Apply CLI overrides
        config.kring.k_ring = k_ring
        config.kring.n_neighbors_per_ring = n_neighbors_per_ring
        config.verbose = verbose
        if print_every is not None:
            config.print_every = print_every
        if init_method is not None:
            if config.coarse_to_fine.enabled and init_method == "freesurfer":
                warnings.warn(
                    "init_method='freesurfer' is ignored when coarse_to_fine is "
                    "enabled (using coarse-to-fine init with 'tutte' fallback).",
                    UserWarning,
                    stacklevel=2,
                )
            config.init_method = init_method
        if n_coarse_steps is not None:
            config.line_search.n_coarse_steps = n_coarse_steps

        if skip_spring_smoothing:
            config.spring_smoothing.enabled = False

        if neg_area:
            config.negative_area_removal.enabled = True

        if skip_neg_area:
            config.negative_area_removal.enabled = False

        if skip_phases:
            for phase in config.phases:
                if phase.name in skip_phases:
                    phase.enabled = False

        # Setup logging to output_path.log
        original_stdout, log_file = setup_logging(output_path, verbose=verbose)

        try:
            if verbose:
                print("Running pyflatten backend")
                print(f"  Input patch: {patch_path}")
                print(f"  Base surface: {surface_path}")
                print(f"  Output: {output_path}")
                print(f"  K-ring: {k_ring}, neighbors/ring: {n_neighbors_per_ring}")
                if config.coarse_to_fine.enabled:
                    fallback = (
                        config.init_method
                        if config.init_method in ("tutte", "lscm")
                        else "tutte"
                    )
                    print(f"  Init method: coarse_to_fine (fallback={fallback})")
                else:
                    print(f"  Init method: {config.init_method}")
                print(
                    f"  Metric weighting: boundary_degree_balance="
                    f"{config.boundary_degree_balance}, "
                    f"length_power={config.metric_length_power}, "
                    f"stretch_stiffening={config.stretch_stiffening}"
                )

            # Create flattener
            flattener = SurfaceFlattener(config)

            # Load data
            flattener.load_data(patch_path, surface_path)

            # Compute or load cached k-ring distances
            cache_path = None
            if cache_distances:
                cache_path = get_kring_cache_filename(output_path, config.kring)

            flattener.compute_kring_distances(
                cache_path=cache_path, tqdm_position=tqdm_position
            )

            # Prepare optimization
            flattener.prepare_optimization()

            # Set up snapshot callback if requested
            snapshot_callback = None
            collector = None
            if snapshot_path is not None:
                from ..animation import SnapshotCollector

                collector = SnapshotCollector(every_n=snapshot_every)
                snapshot_callback = collector

            # Run optimization
            uv = flattener.run(snapshot_callback=snapshot_callback)

            # Save result
            flattener.save_result(uv, output_path)

            # Save snapshots if requested
            if collector is not None and collector.n_snapshots > 0:
                collector.save(
                    snapshot_path,
                    vertices_3d=flattener.vertices,
                    faces=flattener.faces,
                    orig_indices=flattener.orig_indices,
                )

            return output_path

        finally:
            restore_logging(original_stdout, log_file)
