"""FreeSurfer ``mris_flatten`` backend."""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..base import FlattenBackend
from .config import FreeSurferConfig
from .solver import (
    check_freesurfer_environment,
    is_freesurfer_available,
    run_mris_flatten,
    setup_freesurfer,
)


class FreeSurferBackend(FlattenBackend):
    """FreeSurfer ``mris_flatten`` wrapper backend."""

    name = "freesurfer"
    label = "FreeSurfer (mris_flatten)"
    badge_tone = "amber"
    config_class = FreeSurferConfig
    supports_in_memory = False
    default_snapshot_every = 1

    def is_available(self) -> bool:
        return is_freesurfer_available()

    def get_install_instructions(self) -> str:
        return (
            "FreeSurfer backend requires FreeSurfer 7.0+ to be installed.\n"
            "Visit https://surfer.nmr.mgh.harvard.edu/ for installation instructions.\n"
            "Ensure FREESURFER_HOME and SUBJECTS_DIR environment variables are set."
        )

    def validate_environment(self) -> None:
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
        patch_name = Path(patch_path).name
        if patch_name.startswith("lh."):
            hemi = "lh"
        elif patch_name.startswith("rh."):
            hemi = "rh"
        else:
            raise ValueError(
                f"Cannot determine hemisphere from patch filename: {patch_name}"
            )

        resolved_subject = subject or config.subject
        if resolved_subject is None:
            surface_path_obj = Path(surface_path).resolve()
            if surface_path_obj.parent.name == "surf":
                resolved_subject = surface_path_obj.parent.parent.name
            else:
                raise ValueError(
                    f"Cannot infer subject from surface path: {surface_path}. "
                    "Please provide --subject or set config.subject."
                )

        output_path_obj = Path(output_path)
        output_dir = str(output_path_obj.parent)
        output_name = output_path_obj.name
        threads = (os.cpu_count() or 1) if config.n_jobs <= 0 else int(config.n_jobs)

        if config.verbose:
            print(f"  Subject: {resolved_subject}")
            print(f"  Hemisphere: {hemi}")
            print(
                f"  mris_flatten params: threads={threads}, distances={config.distances}, "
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


__all__ = [
    "FreeSurferBackend",
    "FreeSurferConfig",
    "check_freesurfer_environment",
    "is_freesurfer_available",
    "run_mris_flatten",
    "setup_freesurfer",
]
