"""Unified flattening backend registry and Himalaya-style submodule exports.

Available backends:
    - ``pyflatten``: Single-scale JAX-accelerated FreeSurfer-style optimization (default)
    - ``pyflatten_c2f``: Coarse-to-fine multigrid JAX-accelerated optimization
    - ``riga``: Multiscale second-order Geodesic-ARAP CPU solver (zero flips, JAX-free)
    - ``freesurfer``: FreeSurfer ``mris_flatten`` wrapper

Example
-------
>>> from autoflatten.backend import freesurfer, pyflatten, pyflatten_c2f, riga
>>> from autoflatten.backend import get_backend, set_backend, available_backends
>>> backend = get_backend("riga")
>>> result = backend.flatten(patch_path, surface_path, output_path)
"""

from __future__ import annotations

from typing import Optional

from . import freesurfer, pyflatten, pyflatten_c2f, riga
from .base import (
    BackendConfig,
    FlattenBackend,
    FlattenCancelledError,
    FlattenResult,
    MeshFlattenResult,
)
from .freesurfer import FreeSurferBackend, FreeSurferConfig
from .pyflatten import PyflattenBackend, PyflattenConfig
from .pyflatten_c2f import PyflattenC2FBackend, PyflattenC2FConfig
from .riga import RigaBackend, RigaConfig

_BACKENDS: dict[str, type[FlattenBackend]] = {
    "pyflatten": PyflattenBackend,
    "pyflatten_c2f": PyflattenC2FBackend,
    "riga": RigaBackend,
    "freesurfer": FreeSurferBackend,
}

DEFAULT_BACKEND = "pyflatten"
_CURRENT_BACKEND = DEFAULT_BACKEND


def normalize_backend_name(name: str) -> str:
    """Normalize backend aliases (e.g. ``'pyflatten-c2f'`` -> ``'pyflatten_c2f'``)."""
    return name.strip().lower().replace("-", "_")


def registered_backends() -> list[str]:
    """Return canonical names of all registered flattening backends."""
    return list(_BACKENDS.keys())


def available_backends() -> list[str]:
    """Return names of registered backends whose dependencies are available."""
    available = []
    for name, backend_cls in _BACKENDS.items():
        if backend_cls().is_available():
            available.append(name)
    return available


def get_backend_class(name: str) -> type[FlattenBackend]:
    """Return the backend class registered under ``name``."""
    canonical = normalize_backend_name(name)
    if canonical not in _BACKENDS:
        raise ValueError(
            f"Unknown backend: {name!r}. Available backends: {list(_BACKENDS.keys())}"
        )
    return _BACKENDS[canonical]


def get_backend(name: Optional[str] = None) -> FlattenBackend:
    """Instantiate and return a flattening backend by name.

    If ``name`` is None, uses the active module default set via :func:`set_backend`
    (initially ``'pyflatten'``).
    """
    target = _CURRENT_BACKEND if name is None else name
    backend_cls = get_backend_class(target)
    backend = backend_cls()
    backend.validate_environment()
    return backend


def set_backend(name: str) -> FlattenBackend:
    """Set the default backend used when ``get_backend(None)`` is called."""
    global _CURRENT_BACKEND
    backend = get_backend(name)
    _CURRENT_BACKEND = backend.name
    return backend


def get_default_backend() -> FlattenBackend:
    """Return the active default backend, falling back through available backends."""
    try:
        return get_backend(_CURRENT_BACKEND)
    except RuntimeError:
        pass

    for fallback_name in ("pyflatten", "pyflatten_c2f", "riga", "freesurfer"):
        if fallback_name == normalize_backend_name(_CURRENT_BACKEND):
            continue
        backend = _BACKENDS[fallback_name]()
        if backend.is_available():
            print(
                f"Warning: backend '{_CURRENT_BACKEND}' unavailable, "
                f"falling back to '{fallback_name}'."
            )
            return backend

    raise RuntimeError(
        "No flattening backends available.\n"
        "Install autoflatten dependencies: pip install autoflatten\n"
        "Or install FreeSurfer: https://surfer.nmr.mgh.harvard.edu/"
    )


def get_backend_metadata(name: Optional[str]) -> dict[str, str]:
    """Return display metadata (``name``, ``label``, ``badge_tone``) for a backend."""
    if not name:
        return {"name": "unknown", "label": "unknown", "badge_tone": "neutral"}
    canonical = normalize_backend_name(name)
    if canonical == "projection":
        return {
            "name": "projection",
            "label": "Projection only",
            "badge_tone": "sky",
        }
    if canonical in _BACKENDS:
        cls = _BACKENDS[canonical]
        return {
            "name": cls.name,
            "label": cls.label,
            "badge_tone": cls.badge_tone,
        }
    return {"name": name, "label": name, "badge_tone": "neutral"}


__all__ = [
    "BackendConfig",
    "DEFAULT_BACKEND",
    "FlattenBackend",
    "FlattenCancelledError",
    "FlattenResult",
    "FreeSurferBackend",
    "FreeSurferConfig",
    "MeshFlattenResult",
    "PyflattenBackend",
    "PyflattenC2FBackend",
    "PyflattenC2FConfig",
    "PyflattenConfig",
    "RigaBackend",
    "RigaConfig",
    "available_backends",
    "freesurfer",
    "get_backend",
    "get_backend_class",
    "get_backend_metadata",
    "get_default_backend",
    "normalize_backend_name",
    "pyflatten",
    "pyflatten_c2f",
    "registered_backends",
    "riga",
    "set_backend",
]
