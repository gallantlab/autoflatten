"""Automatic Surface Flattening Pipeline"""

import importlib

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"

__all__ = ["__version__", "gui"]


def __getattr__(name: str):
    if name == "gui":
        return importlib.import_module("autoflatten.gui")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
