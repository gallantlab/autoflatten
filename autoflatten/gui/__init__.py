"""Real-time interactive cortical surface cutting and flattening web GUI."""

from __future__ import annotations

from autoflatten.gui.engine import RealtimeFlattenEngine

__all__ = ["RealtimeFlattenEngine", "make_app", "run_gui_server"]


def make_app(*args, **kwargs):
    """Create the Tornado web + WebSocket application."""
    from autoflatten.gui.server import make_app as _make_app

    return _make_app(*args, **kwargs)


def run_gui_server(*args, **kwargs):
    """Launch the interactive cut-and-flatten web server."""
    from autoflatten.gui.server import run_gui_server as _run_gui_server

    return _run_gui_server(*args, **kwargs)
