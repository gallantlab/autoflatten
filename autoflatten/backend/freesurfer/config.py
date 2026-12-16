"""Configuration for the FreeSurfer ``mris_flatten`` backend."""

from __future__ import annotations

from dataclasses import dataclass

from ..base import BackendConfig


@dataclass
class FreeSurferConfig(BackendConfig):
    """Typed configuration for FreeSurfer ``mris_flatten``.

    Attributes
    ----------
    subject : str or None
        FreeSurfer subject ID. If None, inferred from ``surface_path``.
    seed : int or None
        Random seed passed via ``-seed``.
    distances : tuple[int, int]
        Distance parameters ``(dist1, dist2)`` passed via ``-distances``.
    n_iterations : int
        Maximum iterations passed via ``-n``.
    dilate : int
        Number of dilations passed via ``-dilate``.
    passes : int
        Number of passes passed via ``-p``.
    tol : float
        Convergence tolerance passed via ``-tol``.
    debug : bool
        If True, preserve temporary isolated ``SUBJECTS_DIR``.
    """

    subject: str | None = None
    seed: int | None = 0
    distances: tuple[int, int] = (15, 80)
    n_iterations: int = 200
    dilate: int = 1
    passes: int = 1
    tol: float = 0.005
    debug: bool = False

    @classmethod
    def _presets(cls):
        return {
            "default": cls,
            "fast": lambda: cls(distances=(10, 40), n_iterations=100),
        }
