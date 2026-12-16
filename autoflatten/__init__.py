"""Automatic Surface Flattening Pipeline."""

from __future__ import annotations

import importlib

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

from .backend import (
    available_backends,
    get_backend,
    registered_backends,
    set_backend,
)
from . import flatten
from .flatten import flatten_mesh
from .project import ProjectionConfig, ProjectionResult, project_hemisphere

__all__ = [
    "ProjectionConfig",
    "ProjectionResult",
    "__version__",
    "available_backends",
    "flatten",
    "flatten_mesh",
    "get_backend",
    "gui",
    "project_hemisphere",
    "registered_backends",
    "set_backend",
]


def __getattr__(name: str):
    if name == "gui":
        return importlib.import_module("autoflatten.gui")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
