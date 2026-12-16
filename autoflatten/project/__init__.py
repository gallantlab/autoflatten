"""Automatic cortical cut projection module.

Maps template cuts from fsaverage to individual subject surfaces via
``sphere.reg`` KDTree nearest-neighbor lookup, ensures topological continuity,
optionally refines cuts with geodesic shortest paths, fills holes, and writes
FreeSurfer ``.patch.3d`` files.
"""

from .config import DEFAULT_TEMPLATE_DIR, ProjectionConfig, fsaverage_cut_template
from .cuts import (
    _build_surface_csr,
    _shortest_path_csr,
    ensure_continuous_cuts,
    fill_holes_in_patch,
    map_cuts_to_subject,
    refine_cuts_with_geodesic,
)
from .runner import ProjectionResult, project_hemisphere
from .template import (
    classify_cuts_anatomically,
    classify_vertices_by_degree,
    create_surface_graphs,
    find_connected_components,
    find_removed_vertices,
    get_surface_data,
    identify_medial_wall_border,
    identify_surface_components,
    merge_small_components,
)

__all__ = [
    "DEFAULT_TEMPLATE_DIR",
    "ProjectionConfig",
    "ProjectionResult",
    "_build_surface_csr",
    "_shortest_path_csr",
    "classify_cuts_anatomically",
    "classify_vertices_by_degree",
    "create_surface_graphs",
    "ensure_continuous_cuts",
    "fill_holes_in_patch",
    "find_connected_components",
    "find_removed_vertices",
    "fsaverage_cut_template",
    "get_surface_data",
    "identify_medial_wall_border",
    "identify_surface_components",
    "map_cuts_to_subject",
    "merge_small_components",
    "project_hemisphere",
    "refine_cuts_with_geodesic",
]
