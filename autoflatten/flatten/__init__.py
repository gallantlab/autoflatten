"""Surface flattening module.

This module provides cortical surface flattening solvers:
    - SurfaceFlattener (pyflatten): JAX-accelerated FreeSurfer-style optimization
    - RigaFlattener (riga): Multiscale second-order Geodesic-ARAP CPU solver

Main classes and functions:
    - SurfaceFlattener, FlattenConfig: pyflatten solver and configuration
    - RigaFlattener, RigaConfig: RIGA solver and configuration
    - setup_logging, restore_logging: Logging utilities

Example:
    >>> from autoflatten.flatten import SurfaceFlattener, FlattenConfig
    >>> config = FlattenConfig()
    >>> flattener = SurfaceFlattener(config)
    >>> flattener.load_data("lh.cortex.patch.3d", "lh.fiducial")
    >>> flattener.compute_kring_distances()
    >>> flattener.prepare_optimization()
    >>> uv = flattener.run()
    >>> flattener.save_result(uv, "lh.flat.patch.3d")
"""

import importlib

from .mesh_utils import (
    TopologyError,
    freesurfer_projection,
    remove_isolated_vertices,
    validate_topology,
)

# Import logging utilities from the shared module
from ..logging import restore_logging, setup_logging

from .config import (
    CoarseToFineConfig,
    DistanceOptimalScaleConfig,
    FinalNegativeAreaRemovalConfig,
    FlattenConfig,
    KRingConfig,
    ConvergenceConfig,
    LineSearchConfig,
    PhaseConfig,
    NegativeAreaRemovalConfig,
    SpringSmoothingConfig,
    get_kring_cache_filename,
)

from .distance import (
    compute_kring_geodesic_distances,
    compute_kring_geodesic_distances_angular,
    build_mesh_graph,
    get_k_ring,
    get_k_ring_fast,
    GRAPH_DISTANCE_CORRECTION,
)

from .init import (
    coarse_to_fine_init,
    flipfree_init,
    prolongate_intrinsic_numba,
    scale_to_area,
)

from .riga import (
    RigaCancelledError,
    RigaConfig,
    RigaFlattener,
    align_to_freesurfer_orientation_ccw,
    count_flipped_triangles_np,
    warmup_riga_numba,
)

# JAX-dependent symbols are lazily loaded on access so JAX-free backends (RIGA)
# can import ``autoflatten.flatten`` without importing JAX/XLA.
_LAZY_SUBMODULES = {
    "SurfaceFlattener": ".algorithm",
    "align_to_freesurfer_orientation": ".algorithm",
    "count_flipped_triangles": ".algorithm",
    "compute_2d_areas": ".energy",
    "compute_3d_surface_area": ".energy",
    "compute_metric_energy": ".energy",
    "compute_undirected_metric_energy": ".energy",
    "compute_area_energy_fs_v6": ".energy",
    "prepare_metric_data": ".energy",
    "prepare_smoothing_data": ".energy",
    "prepare_undirected_metric_edges": ".energy",
    "smooth_gradient": ".energy",
    "compute_spring_displacement": ".energy",
    "get_vertices_with_negative_area": ".energy",
}


def __getattr__(name: str):
    submod_name = _LAZY_SUBMODULES.get(name)
    if submod_name is not None:
        mod = importlib.import_module(submod_name, __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Main class
    "SurfaceFlattener",
    "RigaFlattener",
    "RigaCancelledError",
    "TopologyError",
    # Configuration
    "FlattenConfig",
    "RigaConfig",
    "warmup_riga_numba",
    "CoarseToFineConfig",
    "DistanceOptimalScaleConfig",
    "KRingConfig",
    "ConvergenceConfig",
    "LineSearchConfig",
    "PhaseConfig",
    "NegativeAreaRemovalConfig",
    "FinalNegativeAreaRemovalConfig",
    "SpringSmoothingConfig",
    "get_kring_cache_filename",
    # Logging
    "setup_logging",
    "restore_logging",
    # Mesh utilities
    "count_flipped_triangles",
    "count_flipped_triangles_np",
    "freesurfer_projection",
    "align_to_freesurfer_orientation",
    "align_to_freesurfer_orientation_ccw",
    "remove_isolated_vertices",
    "validate_topology",
    # Distance computation
    "compute_kring_geodesic_distances",
    "compute_kring_geodesic_distances_angular",
    "build_mesh_graph",
    "get_k_ring",
    "get_k_ring_fast",
    "GRAPH_DISTANCE_CORRECTION",
    # Energy functions
    "compute_2d_areas",
    "compute_3d_surface_area",
    "compute_metric_energy",
    "compute_undirected_metric_energy",
    "compute_area_energy_fs_v6",
    "prepare_metric_data",
    "prepare_smoothing_data",
    "prepare_undirected_metric_edges",
    "smooth_gradient",
    "compute_spring_displacement",
    "get_vertices_with_negative_area",
    # Flip-free and coarse-to-fine initialization
    "flipfree_init",
    "scale_to_area",
    "prolongate_intrinsic_numba",
    "coarse_to_fine_init",
]
