"""Top-level functional flattening API dispatching through ``autoflatten.backend``."""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .backend import (
    BackendConfig,
    FlattenResult,
    MeshFlattenResult,
    get_backend,
    get_default_backend,
)
from .io import find_base_surface


def _default_output_path(patch_path: str | Path) -> str:
    p = os.fspath(patch_path)
    if p.endswith(".patch.3d"):
        return p[: -len(".patch.3d")] + ".flat.patch.3d"
    return f"{p}.flat.patch.3d"


def flatten(
    patch_path: str | Path,
    surface_path: str | Path | None = None,
    output_path: str | Path | None = None,
    *,
    backend: str | None = None,
    config: BackendConfig | str | Path | Mapping[str, Any] | None = None,
    preset: str = "default",
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    overwrite: bool | None = None,
    save_metrics: bool | None = None,
    snapshot_path: str | None = None,
    snapshot_every: int | None = None,
    subject: str | None = None,
    snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
) -> FlattenResult:
    """Flatten a ``.patch.3d`` surface patch using any registered backend.

    Parameters
    ----------
    patch_path : str or Path
        Input FreeSurfer 3D patch file.
    surface_path : str or Path, optional
        Base surface file (e.g., ``lh.fiducial``). Auto-detected via
        :func:`~autoflatten.io.find_base_surface` if omitted.
    output_path : str or Path, optional
        Output ``.flat.patch.3d`` path. Defaults to replacing ``.patch.3d``
        with ``.flat.patch.3d``.
    backend : str, optional
        Backend name (``'pyflatten'``, ``'pyflatten_c2f'``, ``'riga'``,
        ``'freesurfer'``). Defaults to the active backend.
    config : BackendConfig, str, Path, or Mapping, optional
        Typed config, JSON path, or partial dictionary of config overrides.
    preset : str, default='default'
        Named parameter preset for the selected backend.
    overrides : Mapping or Sequence of str, optional
        Extra field overrides (including dotted paths / ``KEY=VALUE`` strings).
    """
    patch_str = os.fspath(patch_path)
    if surface_path is None:
        surface_str = find_base_surface(patch_str)
        if surface_str is None:
            raise FileNotFoundError(
                f"Could not auto-detect base surface for {patch_str}; "
                "pass surface_path explicitly."
            )
    else:
        surface_str = os.fspath(surface_path)

    out_str = (
        os.fspath(output_path)
        if output_path is not None
        else _default_output_path(patch_str)
    )

    backend_obj = get_backend(backend) if backend is not None else get_default_backend()
    return backend_obj.flatten(
        patch_str,
        surface_str,
        out_str,
        config=config,
        preset=preset,
        overrides=overrides,
        n_jobs=n_jobs,
        verbose=verbose,
        overwrite=overwrite,
        save_metrics=save_metrics,
        snapshot_path=snapshot_path,
        snapshot_every=snapshot_every,
        subject=subject,
        snapshot_callback=snapshot_callback,
        snapshot_min_interval_s=snapshot_min_interval_s,
        should_cancel=should_cancel,
    )


def flatten_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    backend: str | None = None,
    config: BackendConfig | str | Path | Mapping[str, Any] | None = None,
    preset: str = "default",
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    n_jobs: int | None = None,
    verbose: bool | None = None,
    ref_vertices: np.ndarray | None = None,
    uv_init: np.ndarray | None = None,
    snapshot_callback: Callable[[np.ndarray, dict[str, Any]], None] | None = None,
    snapshot_min_interval_s: float = 0.0,
    should_cancel: Callable[[], bool] | None = None,
) -> MeshFlattenResult:
    """Flatten an in-memory disk-topology triangle mesh using any in-memory backend."""
    backend_obj = get_backend(backend) if backend is not None else get_default_backend()
    return backend_obj.flatten_mesh(
        vertices,
        faces,
        config=config,
        preset=preset,
        overrides=overrides,
        n_jobs=n_jobs,
        verbose=verbose,
        ref_vertices=ref_vertices,
        uv_init=uv_init,
        snapshot_callback=snapshot_callback,
        snapshot_min_interval_s=snapshot_min_interval_s,
        should_cancel=should_cancel,
    )


__all__ = ["flatten", "flatten_mesh"]


class _FlattenModule(types.ModuleType):
    """Module subclass allowing ``autoflatten.flatten(...)`` while preserving module identity."""

    def __call__(self, *args: Any, **kwargs: Any) -> FlattenResult:
        return flatten(*args, **kwargs)


sys.modules[__name__].__class__ = _FlattenModule
