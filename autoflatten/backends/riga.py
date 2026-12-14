"""RIGA backend (Rapid Injective Geodesic-ARAP flattening).

This module provides the RIGA backend for cortical surface flattening,
combining multiscale exact-fine-geodesic SMACOF unfolding, guarded equiareal
Sobolev polishing, Garanzha subpatch untangling, and fine multi-hop Sobolev
L-BFGS optimization on CPU.
"""

from dataclasses import fields
import warnings
from typing import Optional

from .base import FlattenBackend
from ..flatten.threading import configure_threading


def _check_riga_available() -> bool:
    """Check if RIGA dependencies are available."""
    import logging

    logger = logging.getLogger(__name__)

    missing = []
    for module in ["numpy", "scipy", "igl", "numba"]:
        try:
            __import__(module)
        except ImportError as e:
            missing.append(f"{module}: {e}")

    if missing:
        logger.debug(f"RIGA dependencies unavailable: {'; '.join(missing)}")
        return False
    return True


class RigaBackend(FlattenBackend):
    """RIGA backend for rapid injective cortical surface flattening."""

    @property
    def name(self) -> str:
        return "riga"

    def is_available(self) -> bool:
        """Check if RIGA dependencies are available."""
        return _check_riga_available()

    def get_install_instructions(self) -> str:
        return (
            "RIGA backend requires numpy, scipy, libigl, and numba.\n"
            "Install with: pip install autoflatten"
        )

    def flatten(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        verbose: bool = True,
        config_path: Optional[str] = None,
        fast: bool = False,
        n_jobs: Optional[int] = None,
        snapshot_path: Optional[str] = None,
        snapshot_every: int = 1,
        **kwargs,
    ) -> str:
        """Flatten a cortical surface patch using the RIGA solver.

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
        config_path : str, optional
            Path to JSON configuration file for RIGA
        fast : bool
            Whether to use the faster ``RigaConfig.fast()`` preset
        n_jobs : int, optional
            Number of parallel CPU threads (``-1`` = all available). When None,
            preserves ``n_jobs`` from ``config_path`` or the ``RigaConfig``
            default (``-1``).
        snapshot_path : str, optional
            Path to save intermediate UV snapshots (.npz)
        snapshot_every : int
            Snapshot capture interval in iterations
        **kwargs
            Optional field overrides for :class:`~autoflatten.flatten.RigaConfig`

        Returns
        -------
        str
            Path to the output flat patch file
        """
        from ..flatten import (
            RigaConfig,
            RigaFlattener,
            restore_logging,
            setup_logging,
        )

        if config_path is not None:
            if fast:
                warnings.warn(
                    "Both config_path and fast=True were provided to RigaBackend.flatten; "
                    "ignoring fast=True and using config_path.",
                    UserWarning,
                    stacklevel=2,
                )
            config = RigaConfig.from_json_file(config_path)
        elif fast:
            config = RigaConfig.fast()
        else:
            config = RigaConfig()

        valid_fields = {f.name for f in fields(RigaConfig)}
        unknown_keys = []
        for key, value in kwargs.items():
            if key in valid_fields:
                if value is not None:
                    setattr(config, key, value)
            else:
                unknown_keys.append(key)
        if unknown_keys:
            warnings.warn(
                f"Ignoring unknown RigaConfig option(s): {', '.join(sorted(unknown_keys))}",
                UserWarning,
                stacklevel=2,
            )

        config.verbose = verbose
        if n_jobs is not None:
            config.n_jobs = n_jobs
        configure_threading(config.n_jobs)

        original_stdout, log_file = setup_logging(output_path, verbose=verbose)
        try:
            if verbose:
                print("Running riga backend")
                print(f"  Input patch: {patch_path}")
                print(f"  Base surface: {surface_path}")
                print(f"  Output: {output_path}")
                print(
                    f"  Preset: {'fast' if fast and config_path is None else 'default'} "
                    f"(coarse_faces={config.coarse_target_faces}, "
                    f"fine_k_ring={config.fine_k_ring}, "
                    f"stage3_iters={config.stage3_iters})"
                )

            flattener = RigaFlattener(config)
            flattener.load_data(patch_path, surface_path)

            snapshot_callback = None
            collector = None
            if snapshot_path is not None:
                from ..animation import SnapshotCollector

                collector = SnapshotCollector(every_n=snapshot_every)
                snapshot_callback = collector

            uv = flattener.run(snapshot_callback=snapshot_callback)
            flattener.save_result(uv, output_path)

            if collector is not None and collector.n_snapshots > 0:
                verts_3d = (
                    flattener.fiducial_vertices
                    if flattener.fiducial_vertices is not None
                    else flattener.vertices
                )
                collector.save(
                    snapshot_path,
                    vertices_3d=verts_3d,
                    faces=flattener.faces,
                    orig_indices=flattener.orig_indices,
                )

            return output_path
        finally:
            restore_logging(original_stdout, log_file)
