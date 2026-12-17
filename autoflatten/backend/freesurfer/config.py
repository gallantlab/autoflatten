"""Configuration for the FreeSurfer ``mris_flatten`` backend.

Defines :class:`FreeSurferConfig`, a typed dataclass encapsulating command-line
hyperparameters and temporary workspace options for FreeSurfer's
``mris_flatten`` executable, together with ``"default"`` and ``"fast"`` presets.
This module is strictly JAX-free and decoupled from ``autoflatten.project``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..base import BackendConfig

_DEFAULT_SEED = 0
_DEFAULT_DISTANCES: tuple[int, int] = (15, 80)
_FAST_DISTANCES: tuple[int, int] = (10, 40)
_DEFAULT_N_ITERATIONS = 200
_FAST_N_ITERATIONS = 100
_DEFAULT_DILATE = 1
_DEFAULT_PASSES = 1
_DEFAULT_TOL = 0.005

__all__ = ["FreeSurferConfig"]


@dataclass
class FreeSurferConfig(BackendConfig):
    """Typed configuration for FreeSurfer ``mris_flatten``.

    Attributes
    ----------
    subject : str or None, default=None
        FreeSurfer subject identifier used to locate ``$SUBJECTS_DIR/<subject>/surf``.
        If ``None``, the subject ID is inferred from ``surface_path`` when it
        resides inside a ``.../surf/`` directory.
    seed : int or None, default=0
        Random seed passed via ``-seed``. If ``None``, ``-seed`` is omitted from
        the ``mris_flatten`` command line.
    distances : tuple[int, int], default=(15, 80)
        Distance sampling parameters ``(dist1, dist2)`` passed via
        ``-distances``, controlling connected-ring and random distant neighbor
        samples per vertex.
    n_iterations : int, default=200
        Maximum number of optimization iterations per smoothing scale passed via
        ``-n``.
    dilate : int, default=1
        Number of initial patch dilation passes passed via ``-dilate``.
    passes : int, default=1
        Number of outer flattening passes passed via ``-p``.
    tol : float, default=0.005
        Relative energy convergence tolerance passed via ``-tol``.
    debug : bool, default=False
        If ``True``, retain the temporary isolated ``SUBJECTS_DIR`` created
        during flattening for inspection instead of removing it.

    Notes
    -----
    Shared execution, logging, and metrics-sidecar options (``n_jobs``,
    ``verbose``, ``overwrite``, ``save_metrics``, ``snapshot_path``, and
    ``snapshot_every``) are inherited from
    :class:`~autoflatten.backend.base.BackendConfig`.

    Two named presets are supported via :meth:`from_preset`:

    - ``"default"``: Standard ``mris_flatten`` parameters
      (``distances=(15, 80)``, ``n_iterations=200``, ``dilate=1``,
      ``passes=1``, ``tol=0.005``, ``seed=0``).
    - ``"fast"``: Reduced neighborhood sampling and iteration budget
      (``distances=(10, 40)``, ``n_iterations=100``) for quicker runs.
    """

    subject: str | None = None
    seed: int | None = _DEFAULT_SEED
    distances: tuple[int, int] = _DEFAULT_DISTANCES
    n_iterations: int = _DEFAULT_N_ITERATIONS
    dilate: int = _DEFAULT_DILATE
    passes: int = _DEFAULT_PASSES
    tol: float = _DEFAULT_TOL
    debug: bool = False

    @classmethod
    def _presets(cls) -> dict[str, Callable[[], FreeSurferConfig]]:
        """Return mapping of preset names to zero-argument factories.

        Returns
        -------
        dict[str, Callable[[], FreeSurferConfig]]
            Mapping from ``"default"`` and ``"fast"`` preset keys to
            zero-argument factories returning :class:`FreeSurferConfig`
            instances.

        Notes
        -----
        ``"default"`` instantiates :class:`FreeSurferConfig` with standard
        ``mris_flatten`` defaults, while ``"fast"`` sets
        ``distances=(10, 40)`` and ``n_iterations=100``.
        """
        return {
            "default": cls,
            "fast": lambda: cls(
                distances=_FAST_DISTANCES,
                n_iterations=_FAST_N_ITERATIONS,
            ),
        }
