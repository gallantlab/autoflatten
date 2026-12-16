"""Configuration for automatic cortical cut projection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
DEFAULT_TEMPLATE_DIR = HERE / "default_templates"

fsaverage_cut_template = DEFAULT_TEMPLATE_DIR / "fsaverage_cuts_template.json"


@dataclass
class ProjectionConfig:
    """Configuration for projecting fsaverage cuts onto a subject surface.

    Attributes
    ----------
    template_file : str or Path or None
        Path to custom JSON template file defining cuts. When None, uses
        ``fsaverage_cuts_template.json``.
    refine_geodesic : bool
        Whether to refine projected cuts using geodesic shortest paths.
    overwrite : bool
        Whether to overwrite an existing ``.patch.3d`` output file.
    verbose : bool
        Whether to print progress messages.
    """

    template_file: str | Path | None = None
    refine_geodesic: bool = False
    overwrite: bool = False
    verbose: bool = True
