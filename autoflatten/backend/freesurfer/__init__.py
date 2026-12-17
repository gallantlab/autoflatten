"""FreeSurfer ``mris_flatten`` backend.

Provides :class:`FreeSurferBackend`, :class:`FreeSurferConfig`, environment
validation/setup helpers from :mod:`._environment`, and the isolated subprocess
runner :func:`run_mris_flatten` from :mod:`.solver`. This package is strictly
JAX-free and decoupled from ``autoflatten.project``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..base import FlattenBackend
from ._environment import (
    check_freesurfer_environment,
    is_freesurfer_available,
    setup_freesurfer,
)
from .config import FreeSurferConfig
from .solver import run_mris_flatten

if TYPE_CHECKING:
    import numpy as np

__all__ = [
    "FreeSurferBackend",
    "FreeSurferConfig",
    "check_freesurfer_environment",
    "is_freesurfer_available",
    "run_mris_flatten",
    "setup_freesurfer",
]


def _infer_hemisphere_from_patch(patch_path: str) -> str:
    """Infer cortical hemisphere identifier from a FreeSurfer patch filename.

    Parameters
    ----------
    patch_path : str
        Path to the input FreeSurfer patch file. Its basename must start with
        ``"lh."`` or ``"rh."``.

    Returns
    -------
    str
        Hemisphere code, either ``"lh"`` or ``"rh"``.

    Raises
    ------
    ValueError
        If the patch filename does not start with ``"lh."`` or ``"rh."``.
    """
    patch_name = Path(patch_path).name
    if patch_name.startswith("lh."):
        return "lh"
    if patch_name.startswith("rh."):
        return "rh"
    raise ValueError(f"Cannot determine hemisphere from patch filename: {patch_name}")


def _resolve_subject_id(
    surface_path: str,
    *,
    subject: str | None,
    config_subject: str | None,
) -> str:
    """Resolve the FreeSurfer subject ID from explicit options or surface path.

    Parameters
    ----------
    surface_path : str
        Path to the base surface file (typically
        ``<SUBJECTS_DIR>/<subject>/surf/<hemi>.<surface>``).
    subject : str or None
        Explicit subject identifier passed to :meth:`FlattenBackend.flatten`.
    config_subject : str or None
        Fallback subject identifier stored on :class:`FreeSurferConfig`.

    Returns
    -------
    str
        Resolved FreeSurfer subject identifier.

    Raises
    ------
    ValueError
        If neither ``subject`` nor ``config_subject`` is truthy and
        ``surface_path`` does not reside inside a ``surf`` directory.
    """
    resolved_subject = subject or config_subject
    if resolved_subject:
        return resolved_subject
    surface_path_obj = Path(surface_path).resolve()
    if surface_path_obj.parent.name == "surf":
        return surface_path_obj.parent.parent.name
    raise ValueError(
        f"Cannot infer subject from surface path: {surface_path}. "
        "Please provide --subject or set config.subject."
    )


def _resolve_thread_count(n_jobs: int) -> int:
    """Resolve the ``mris_flatten -threads`` worker count from ``n_jobs``.

    Parameters
    ----------
    n_jobs : int
        Requested thread count. Values less than or equal to ``0`` (such as
        ``-1``) expand to ``os.cpu_count() or 1``.

    Returns
    -------
    int
        Positive integer thread count forwarded to ``mris_flatten``.
    """
    return (os.cpu_count() or 1) if n_jobs <= 0 else int(n_jobs)


class FreeSurferBackend(FlattenBackend):
    """FreeSurfer ``mris_flatten`` wrapper backend.

    Attributes
    ----------
    name : str
        Canonical backend identifier (``"freesurfer"``).
    label : str
        Human-readable backend display label (``"FreeSurfer (mris_flatten)"``).
    badge_tone : str
        UI badge color token (``"amber"``).
    config_class : type[FreeSurferConfig]
        Paired typed configuration dataclass.
    supports_in_memory : bool
        ``False`` because ``mris_flatten`` operates only on FreeSurfer patch
        files on disk.
    default_snapshot_every : int
        Default snapshot capture stride (``1``), unused by this subprocess
        wrapper backend.

    Notes
    -----
    Executes FreeSurfer's ``mris_flatten`` binary in a temporary isolated
    ``SUBJECTS_DIR`` populated with read-only symlinks to the subject's original
    surface files so the source directory is never modified.
    """

    name = "freesurfer"
    label = "FreeSurfer (mris_flatten)"
    badge_tone = "amber"
    config_class = FreeSurferConfig
    supports_in_memory = False
    default_snapshot_every = 1

    def is_available(self) -> bool:
        """Check whether FreeSurfer CLI executables are available on ``PATH``.

        Returns
        -------
        bool
            ``True`` if ``mri_info --version`` executes without launching errors,
            ``False`` otherwise.
        """
        return is_freesurfer_available()

    def get_install_instructions(self) -> str:
        """Return installation and environment setup instructions for FreeSurfer.

        Returns
        -------
        str
            Multi-line guidance noting the FreeSurfer 7.0+ requirement and
            required ``FREESURFER_HOME`` and ``SUBJECTS_DIR`` variables.
        """
        return (
            "FreeSurfer backend requires FreeSurfer 7.0+ to be installed.\n"
            "Visit https://surfer.nmr.mgh.harvard.edu/ for installation instructions.\n"
            "Ensure FREESURFER_HOME and SUBJECTS_DIR environment variables are set."
        )

    def validate_environment(self) -> None:
        """Validate that the local FreeSurfer environment is ready for execution.

        Returns
        -------
        None
            Completes without error when all environment checks succeed.

        Raises
        ------
        RuntimeError
            If ``FREESURFER_HOME``, ``SUBJECTS_DIR``, ``mris_flatten``, or the
            FreeSurfer 7.0+ version check fails.

        Notes
        -----
        Delegates to :func:`check_freesurfer_environment` with ``verbose=True``
        and includes :meth:`get_install_instructions` in the error message.
        """
        ok, _ = check_freesurfer_environment(verbose=True)
        if not ok:
            raise RuntimeError(
                "FreeSurfer environment is not properly set up.\n"
                f"{self.get_install_instructions()}"
            )

    def _flatten_file(
        self,
        patch_path: str,
        surface_path: str,
        output_path: str,
        config: FreeSurferConfig,
        *,
        subject: str | None = None,
        snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
        snapshot_min_interval_s: float = 0.0,
        should_cancel: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Flatten a cortical patch file on disk via ``mris_flatten``.

        Parameters
        ----------
        patch_path : str
            Path to the input FreeSurfer 3D patch file.
        surface_path : str
            Path to the base surface file used to infer the subject ID when
            ``subject`` and ``config.subject`` are unset.
        output_path : str
            Destination file path for the flattened ``.flat.patch.3d`` output.
        config : FreeSurferConfig
            Resolved FreeSurfer configuration instance.
        subject : str or None, default=None
            Optional explicit subject identifier overriding ``config.subject``.
        snapshot_callback : Callable or None, default=None
            Accepted for :class:`~autoflatten.backend.base.FlattenBackend`
            interface compatibility; ignored by this external subprocess wrapper.
        snapshot_min_interval_s : float, default=0.0
            Minimum snapshot callback interval in seconds; ignored by this
            subprocess wrapper.
        should_cancel : Callable or None, default=None
            Optional cancellation predicate; ignored by this subprocess wrapper.

        Returns
        -------
        dict[str, Any]
            Empty dictionary ``{}``, as QC metrics are computed from the saved
            flat patch by :meth:`FlattenBackend.flatten`.

        Raises
        ------
        ValueError
            If the hemisphere cannot be determined from ``patch_path``, the
            subject ID cannot be resolved, or ``SUBJECTS_DIR`` is unset.
        FileNotFoundError
            If ``patch_path`` or the subject's ``surf`` directory does not exist.
        RuntimeError
            If ``mris_flatten`` fails or does not produce the expected output
            file.

        Notes
        -----
        Resolves the hemisphere, subject ID, and OpenMP thread count, prints
        resolved run parameters when ``config.verbose`` is ``True``, and
        invokes :func:`run_mris_flatten`.
        """
        hemi = _infer_hemisphere_from_patch(patch_path)
        resolved_subject = _resolve_subject_id(
            surface_path,
            subject=subject,
            config_subject=config.subject,
        )

        output_path_obj = Path(output_path)
        output_dir = str(output_path_obj.parent)
        output_name = output_path_obj.name
        threads = _resolve_thread_count(config.n_jobs)

        if config.verbose:
            print(f"  Subject: {resolved_subject}")
            print(f"  Hemisphere: {hemi}")
            print(
                f"  mris_flatten params: threads={threads}, "
                f"distances={config.distances}, "
                f"n={config.n_iterations}, seed={config.seed}"
            )

        run_mris_flatten(
            subject=resolved_subject,
            hemi=hemi,
            patch_file=patch_path,
            output_dir=output_dir,
            output_name=output_name,
            seed=config.seed,
            threads=threads,
            distances=tuple(config.distances),
            n=config.n_iterations,
            dilate=config.dilate,
            passes=config.passes,
            tol=config.tol,
            overwrite=config.overwrite,
            debug=config.debug,
        )
        return {}
