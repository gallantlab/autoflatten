"""Automatic cortical cut projection module.

Maps template cuts from fsaverage to individual subject surfaces via
``sphere.reg`` KDTree nearest-neighbor lookup, ensures topological continuity,
optionally refines cuts with geodesic shortest paths, fills holes, and writes
FreeSurfer ``.patch.3d`` files.
"""

from .config import (
    DEFAULT_TEMPLATE_DIR,
    ProjectionConfig,
    find_fsaverage_dir,
    fsaverage_cut_template,
    get_config_dir,
    get_parcellations_dir,
    get_templates_dir,
    list_templates,
    patch_output_stem,
    resolve_template_path,
    sanitize_patch_name,
    sanitize_template_name,
    save_template_json,
)
from .cuts import (
    _build_surface_csr,
    _shortest_path_csr,
    ensure_continuous_cuts,
    fill_holes_in_patch,
    map_cuts_to_subject,
    map_label_surface,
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
    "find_fsaverage_dir",
    "find_removed_vertices",
    "fsaverage_cut_template",
    "get_config_dir",
    "get_parcellations_dir",
    "get_surface_data",
    "get_templates_dir",
    "identify_medial_wall_border",
    "identify_surface_components",
    "list_templates",
    "map_cuts_to_subject",
    "map_label_surface",
    "merge_small_components",
    "patch_output_stem",
    "project_hemisphere",
    "refine_cuts_with_geodesic",
    "resolve_template_path",
    "sanitize_patch_name",
    "sanitize_template_name",
    "save_template_json",
]
