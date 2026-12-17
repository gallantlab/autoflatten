"""
Tests for the flatten module (pyflatten algorithm).
"""

import os
import tempfile

import numpy as np

from autoflatten.backend.pyflatten.config import (
    PyflattenConfig as FlattenConfig,
    KRingConfig,
    PhaseConfig,
    ConvergenceConfig,
    LineSearchConfig,
    NegativeAreaRemovalConfig,
    SpringSmoothingConfig,
    FinalNegativeAreaRemovalConfig,
    get_kring_cache_filename,
)
from autoflatten.backend.pyflatten import count_flipped_triangles
from autoflatten.backend.pyflatten_c2f import (
    CoarseToFineConfig,
    PyflattenC2FConfig,
    coarse_to_fine_init,
    prolongate_intrinsic_numba,
    run_c2f_flattener,
)
from autoflatten.mesh import (
    TopologyError,
    count_boundary_loops,
    remove_small_components,
    scale_to_area,
)
from autoflatten.backend.pyflatten.solver import _apply_area_preserving_scale
from autoflatten.backend.pyflatten.energy import (
    compute_3d_surface_area,
    compute_3d_surface_area_jax,
    compute_2d_areas,
)
import jax.numpy as jnp

import pytest


class TestKRingConfig:
    """Tests for KRingConfig dataclass."""

    def test_default_values(self):
        """Test default values for KRingConfig."""
        config = KRingConfig()
        assert config.k_ring == 7
        assert config.n_neighbors_per_ring == 12

    def test_custom_values(self):
        """Test custom values for KRingConfig."""
        config = KRingConfig(k_ring=15, n_neighbors_per_ring=25)
        assert config.k_ring == 15
        assert config.n_neighbors_per_ring == 25


class TestConvergenceConfig:
    """Tests for ConvergenceConfig dataclass."""

    def test_default_values(self):
        """Test default values for ConvergenceConfig."""
        config = ConvergenceConfig()
        assert config.base_tol == 0.2
        assert config.max_small == 50000
        assert config.total_small == 15000

    def test_custom_values(self):
        """Test custom values for ConvergenceConfig."""
        config = ConvergenceConfig(base_tol=0.5, max_small=10000, total_small=5000)
        assert config.base_tol == 0.5
        assert config.max_small == 10000
        assert config.total_small == 5000


class TestLineSearchConfig:
    """Tests for LineSearchConfig dataclass."""

    def test_default_values(self):
        """Test default values for LineSearchConfig."""
        config = LineSearchConfig()
        assert config.n_coarse_steps == 15
        assert config.max_mm == 1000.0
        assert config.min_mm == 0.001


class TestPhaseConfig:
    """Tests for PhaseConfig dataclass."""

    def test_default_values(self):
        """Test default values for PhaseConfig (requires name)."""
        config = PhaseConfig(name="test")
        assert config.name == "test"
        assert config.l_nlarea == 1.0
        assert config.l_dist == 1.0
        assert config.enabled is True
        assert config.iters_per_level == 40  # FreeSurfer default
        assert config.base_tol is None
        assert len(config.smoothing_schedule) == 7

    def test_custom_phase(self):
        """Test custom phase configuration."""
        config = PhaseConfig(
            name="test_phase",
            l_nlarea=1.0,
            l_dist=0.1,
            enabled=True,
            iters_per_level=100,
            base_tol=0.5,
        )
        assert config.name == "test_phase"
        assert config.l_nlarea == 1.0
        assert config.l_dist == 0.1
        assert config.iters_per_level == 100
        assert config.base_tol == 0.5


class TestNegativeAreaRemovalConfig:
    """Tests for NegativeAreaRemovalConfig dataclass."""

    def test_default_values(self):
        """Test default values for NegativeAreaRemovalConfig."""
        config = NegativeAreaRemovalConfig()
        # Off by default: the default flip-free (Tutte) init starts with zero
        # flipped triangles, so the initial NAR phase is moot.
        assert config.enabled is False
        assert config.base_averages == 1024  # FreeSurfer default
        assert config.min_area_pct == 0.5
        # FreeSurfer always runs all ratios in the l_dist_ratios list
        assert config.l_nlarea == 1.0  # Fixed area weight
        assert config.l_dist_ratios == [
            1e-6,
            1e-5,
            1e-3,
            1e-2,
            1e-1,
        ]  # FreeSurfer ratios (all 5 always run)
        assert config.iters_per_level == 30  # FreeSurfer default
        assert config.base_tol == 0.5
        # scale_area is disabled by default (FreeSurfer has this step commented out)
        assert config.scale_area is False


class TestSpringSmoothing:
    """Tests for SpringSmoothingConfig dataclass."""

    def test_default_values(self):
        """Test default values for SpringSmoothingConfig."""
        config = SpringSmoothingConfig()
        assert config.enabled is True
        assert config.n_iterations == 5
        assert config.dt == 0.5
        assert config.max_step_mm == 1.0


class TestFlattenConfig:
    """Tests for FlattenConfig dataclass."""

    def test_default_values(self):
        """Test default values for FlattenConfig."""
        config = FlattenConfig()
        assert isinstance(config.kring, KRingConfig)
        assert isinstance(config.negative_area_removal, NegativeAreaRemovalConfig)
        assert isinstance(config.spring_smoothing, SpringSmoothingConfig)
        assert config.verbose is True
        assert len(config.phases) == 3  # 3 FreeSurfer-style epochs
        # Shipped defaults: flip-free (Tutte) init makes the initial NAR phase moot,
        # but the later final NAR phase is a different, unrelated step and stays on.
        assert config.init_method == "tutte"
        assert config.negative_area_removal.enabled is False
        assert config.final_negative_area_removal.enabled is True

    def test_default_phases(self):
        """Test that default phases are created correctly (FreeSurfer 3-epoch structure)."""
        config = FlattenConfig()
        phase_names = [p.name for p in config.phases]
        assert "epoch_1" in phase_names
        assert "epoch_2" in phase_names
        assert "epoch_3" in phase_names
        # Check FreeSurfer-style weights
        epoch_1 = config.phases[0]
        assert epoch_1.l_nlarea == 1.0
        assert epoch_1.l_dist == 0.1
        epoch_3 = config.phases[2]
        assert epoch_3.l_nlarea == 0.1
        assert epoch_3.l_dist == 1.0

    def test_to_dict(self):
        """Test conversion to dictionary."""
        config = FlattenConfig()
        d = config.to_dict()
        assert isinstance(d, dict)
        assert "kring" in d
        assert "phases" in d
        assert "negative_area_removal" in d
        assert "spring_smoothing" in d

    def test_from_dict(self):
        """Test creation from dictionary."""
        d = {
            "kring": {"k_ring": 15, "n_neighbors_per_ring": 20},
            "verbose": False,
            # Need to provide phases with required fields or use default
            "phases": [
                {"name": "test_phase", "l_nlarea": 1.0, "l_dist": 0.1},
            ],
        }
        config = FlattenConfig.from_dict(d)
        assert config.kring.k_ring == 15
        assert config.kring.n_neighbors_per_ring == 20
        assert config.verbose is False
        assert config.phases[0].l_nlarea == 1.0
        assert config.phases[0].l_dist == 0.1

    def test_json_roundtrip(self):
        """Test JSON save/load roundtrip."""
        config = FlattenConfig()
        config.kring.k_ring = 25
        config.verbose = False

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            # Write JSON using to_json method
            with open(temp_path, "w") as f:
                f.write(config.to_json())
            loaded = FlattenConfig.from_json_file(temp_path)
            assert loaded.kring.k_ring == 25
            assert loaded.verbose is False
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_to_dict_includes_init_method(self):
        """init_method changes behavior, so it must round-trip through to_dict."""
        config = FlattenConfig(init_method="lscm")
        d = config.to_dict()
        assert d["init_method"] == "lscm"

    def test_from_dict_loads_init_method(self):
        """Test that from_dict correctly loads init_method."""
        config = FlattenConfig.from_dict({"init_method": "freesurfer"})
        assert config.init_method == "freesurfer"

    def test_from_dict_defaults_init_method_to_tutte(self):
        """A dict without init_method should still yield the shipped default."""
        config = FlattenConfig.from_dict({})
        assert config.init_method == "tutte"

    def test_json_roundtrip_preserves_init_method(self):
        """Test JSON save/load roundtrip preserves a non-default init_method."""
        config = FlattenConfig(init_method="lscm")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            with open(temp_path, "w") as f:
                f.write(config.to_json())
            loaded = FlattenConfig.from_json_file(temp_path)
            assert loaded.init_method == "lscm"
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestGetKringCacheFilename:
    """Tests for get_kring_cache_filename function."""

    def test_basic_filename(self):
        """Test basic cache filename generation."""
        output_path = "/path/to/output.patch.3d"
        kring = KRingConfig(k_ring=20, n_neighbors_per_ring=30)
        result = get_kring_cache_filename(output_path, kring)
        assert "k20_n30" in result
        assert result.endswith(".npz")

    def test_different_params(self):
        """Test that different params produce different filenames."""
        output_path = "/path/to/output.patch.3d"
        kring1 = KRingConfig(k_ring=20, n_neighbors_per_ring=30)
        kring2 = KRingConfig(k_ring=25, n_neighbors_per_ring=40)
        result1 = get_kring_cache_filename(output_path, kring1)
        result2 = get_kring_cache_filename(output_path, kring2)
        assert result1 != result2
        assert "k20" in result1
        assert "k25" in result2


class TestFlippedTriangles:
    """Tests for flipped triangle counting."""

    def test_no_flipped_triangles(self):
        """Test mesh with no flipped triangles."""
        # Counter-clockwise triangles (normal orientation)
        uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
                [1.5, 1.0],
            ]
        )
        faces = np.array(
            [
                [0, 1, 2],  # Counter-clockwise
                [1, 3, 2],  # Counter-clockwise
            ]
        )
        n_flipped = count_flipped_triangles(uv, faces)
        assert n_flipped == 0

    def test_one_flipped_triangle(self):
        """Test mesh with one flipped triangle."""
        uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
                [0.5, -1.0],
            ]
        )
        faces = np.array(
            [
                [0, 1, 2],  # Counter-clockwise (normal)
                [0, 2, 1],  # Clockwise (flipped - reversed order)
            ]
        )
        n_flipped = count_flipped_triangles(uv, faces)
        assert n_flipped == 1

    def test_all_flipped_triangles(self):
        """Test mesh with all triangles flipped."""
        # Clockwise triangles
        uv = np.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
            ]
        )
        faces = np.array(
            [
                [0, 2, 1],  # Clockwise (flipped)
            ]
        )
        n_flipped = count_flipped_triangles(uv, faces)
        assert n_flipped == 1


class TestRemoveSmallComponents:
    """Tests for remove_small_components function."""

    def _make_triangle_mesh(self, offset=0):
        """Create a single triangle mesh with optional vertex offset."""
        vertices = np.array(
            [
                [0.0 + offset, 0.0, 0.0],
                [1.0 + offset, 0.0, 0.0],
                [0.5 + offset, 1.0, 0.0],
            ]
        )
        faces = np.array([[0, 1, 2]])
        return vertices, faces

    def _make_quad_mesh(self, offset=0):
        """Create a quad (2 triangles, 4 vertices) mesh."""
        vertices = np.array(
            [
                [0.0 + offset, 0.0, 0.0],
                [1.0 + offset, 0.0, 0.0],
                [1.0 + offset, 1.0, 0.0],
                [0.0 + offset, 1.0, 0.0],
            ]
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        return vertices, faces

    def test_single_component_no_removal(self):
        """Test that single component mesh is returned unchanged."""
        vertices, faces = self._make_quad_mesh()
        new_verts, new_faces, indices = remove_small_components(vertices, faces)

        assert len(new_verts) == len(vertices)
        assert len(new_faces) == len(faces)
        np.testing.assert_array_equal(indices, np.arange(len(vertices)))

    def test_removes_small_component_keeps_largest(self):
        """Test removal of small components while keeping the largest."""
        # Create main mesh (4 vertices)
        main_verts, main_faces = self._make_quad_mesh(offset=0)

        # Create isolated triangle (3 vertices, offset by 10)
        small_verts, small_faces = self._make_triangle_mesh(offset=10)
        small_faces = small_faces + len(main_verts)  # Adjust indices

        # Combine meshes
        vertices = np.vstack([main_verts, small_verts])
        faces = np.vstack([main_faces, small_faces])

        # Remove small components (threshold=20 by default, triangle has 3 verts)
        new_verts, new_faces, indices = remove_small_components(vertices, faces)

        # Should have removed the triangle, kept the quad
        assert len(new_verts) == 4
        assert len(new_faces) == 2
        np.testing.assert_array_equal(indices, np.arange(4))

    def test_correct_vertex_face_reindexing(self):
        """Test that vertex/face indices are correctly remapped after removal."""
        # Create isolated triangle first (vertices 0, 1, 2)
        small_verts, small_faces = self._make_triangle_mesh(offset=0)

        # Create main mesh after (vertices 3, 4, 5, 6)
        main_verts, main_faces = self._make_quad_mesh(offset=10)
        main_faces = main_faces + len(small_verts)

        # Combine: small component first, then main
        vertices = np.vstack([small_verts, main_verts])
        faces = np.vstack([small_faces, main_faces])

        new_verts, new_faces, indices = remove_small_components(vertices, faces)

        # Should keep only the quad (4 vertices)
        assert len(new_verts) == 4
        assert len(new_faces) == 2
        # Original indices were 3, 4, 5, 6
        np.testing.assert_array_equal(indices, np.array([3, 4, 5, 6]))
        # Faces should be reindexed to 0, 1, 2, 3
        assert new_faces.max() == 3
        assert new_faces.min() == 0

    def test_warns_for_medium_sized_component(self, caplog):
        """Test that warning is logged for medium-sized secondary component."""
        import logging

        # Create main mesh (100 vertices to make it clearly largest)
        # Create a strip of connected triangles
        n_main = 50
        main_verts = []
        main_faces = []
        for i in range(n_main):
            main_verts.extend(
                [
                    [float(i), 0.0, 0.0],
                    [float(i) + 0.5, 1.0, 0.0],
                ]
            )
        main_verts = np.array(main_verts)
        for i in range(n_main - 1):
            main_faces.append([2 * i, 2 * i + 1, 2 * i + 2])
            main_faces.append([2 * i + 1, 2 * i + 3, 2 * i + 2])
        main_faces = np.array(main_faces)

        # Create medium-sized component (30 vertices - above 20, below 100)
        n_medium = 15
        medium_verts = []
        medium_faces = []
        offset = 100
        for i in range(n_medium):
            medium_verts.extend(
                [
                    [float(i) + offset, 0.0, 0.0],
                    [float(i) + offset + 0.5, 1.0, 0.0],
                ]
            )
        medium_verts = np.array(medium_verts)
        base_idx = len(main_verts)
        for i in range(n_medium - 1):
            medium_faces.append(
                [base_idx + 2 * i, base_idx + 2 * i + 1, base_idx + 2 * i + 2]
            )
            medium_faces.append(
                [base_idx + 2 * i + 1, base_idx + 2 * i + 3, base_idx + 2 * i + 2]
            )
        medium_faces = np.array(medium_faces)

        vertices = np.vstack([main_verts, medium_verts])
        faces = np.vstack([main_faces, medium_faces])

        # Should warn about medium component (30 > 20 threshold)
        with caplog.at_level(logging.WARNING):
            new_verts, new_faces, indices = remove_small_components(
                vertices, faces, max_small_component_size=20, warn_medium_threshold=100
            )

        # Medium component not removed (too big), warning logged
        assert (
            "secondary" in caplog.text.lower()
        ), "Expected warning about secondary component"
        assert len(new_verts) == len(vertices), "Medium component should not be removed"

    def test_raises_topology_error_for_large_secondary(self):
        """Test that TopologyError is raised for large secondary component."""
        # Create two similarly-sized components
        main_verts, main_faces = self._make_quad_mesh(offset=0)

        # Create another quad as second component (same size)
        second_verts, second_faces = self._make_quad_mesh(offset=10)
        second_faces = second_faces + len(main_verts)

        vertices = np.vstack([main_verts, second_verts])
        faces = np.vstack([main_faces, second_faces])

        # With very low threshold, should raise TopologyError
        with pytest.raises(TopologyError) as exc_info:
            remove_small_components(
                vertices, faces, max_small_component_size=1, warn_medium_threshold=2
            )
        assert "too large" in str(exc_info.value).lower()

    def test_never_removes_largest_even_if_small(self):
        """Test that largest component is never removed even if below threshold."""
        # Create just one small triangle (3 vertices)
        vertices, faces = self._make_triangle_mesh()

        # Even with threshold=20 (which would include 3-vertex component),
        # the largest should never be removed
        new_verts, new_faces, indices = remove_small_components(
            vertices, faces, max_small_component_size=20
        )

        assert len(new_verts) == 3
        assert len(new_faces) == 1


class TestCountBoundaryLoops:
    """Tests for count_boundary_loops function."""

    def test_single_triangle(self):
        """A single triangle has 1 boundary loop with 3 vertices."""
        faces = np.array([[0, 1, 2]])
        n_loops, loops = count_boundary_loops(faces)
        assert n_loops == 1
        assert len(loops[0]) == 3

    def test_two_triangles_sharing_edge(self):
        """Two triangles sharing an edge have 1 boundary loop with 4 vertices."""
        faces = np.array([[0, 1, 2], [1, 3, 2]])
        n_loops, loops = count_boundary_loops(faces)
        assert n_loops == 1
        assert len(loops[0]) == 4

    def test_triangle_strip(self):
        """A strip of triangles has a single boundary loop."""
        # Create a strip: 3 triangles in a row
        # 0---1---3---5
        # |\ | \ | \ |
        # | \|  \|  \|
        # 2---4---6---7
        faces = np.array(
            [
                [0, 1, 2],
                [1, 4, 2],
                [1, 3, 4],
                [3, 6, 4],
                [3, 5, 6],
                [5, 7, 6],
            ]
        )
        n_loops, loops = count_boundary_loops(faces)
        assert n_loops == 1
        # Boundary should contain all outer vertices: 0, 2, 4, 6, 7, 5, 3, 1 (or some order)
        assert len(loops[0]) == 8

    def test_ring_with_hole(self):
        """A ring mesh (annulus) has 2 boundary loops."""
        # Create an annulus: outer ring and inner ring
        # Outer vertices: 0, 1, 2, 3 (square)
        # Inner vertices: 4, 5, 6, 7 (smaller square)
        # Triangulate the ring: connect outer[i] -> outer[i+1] -> inner[i+1]
        # and outer[i] -> inner[i+1] -> inner[i]
        faces = np.array(
            [
                # Top edge
                [0, 1, 5],
                [0, 5, 4],
                # Right edge
                [1, 2, 6],
                [1, 6, 5],
                # Bottom edge
                [2, 3, 7],
                [2, 7, 6],
                # Left edge
                [3, 0, 4],
                [3, 4, 7],
            ]
        )
        n_loops, loops = count_boundary_loops(faces)
        assert n_loops == 2
        # One loop should have 4 vertices (inner), one should have 4 (outer)
        loop_sizes = sorted([len(loop) for loop in loops])
        assert loop_sizes == [4, 4]

    def test_empty_faces(self):
        """Empty faces array returns 0 loops."""
        faces = np.array([]).reshape(0, 3).astype(int)
        n_loops, loops = count_boundary_loops(faces)
        assert n_loops == 0
        assert loops == []


class TestCompute3DSurfaceArea:
    """Tests for compute_3d_surface_area functions."""

    def test_single_triangle(self):
        """Test area of a single triangle."""
        # Right triangle with legs of length 1
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        faces = np.array([[0, 1, 2]])
        area = compute_3d_surface_area(vertices, faces)
        assert np.isclose(area, 0.5)  # Area = 0.5 * base * height = 0.5

    def test_unit_square(self):
        """Test area of unit square (two triangles)."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        area = compute_3d_surface_area(vertices, faces)
        assert np.isclose(area, 1.0)  # Unit square

    def test_equilateral_triangle(self):
        """Test area of equilateral triangle with side length 2."""
        # Equilateral triangle with side length 2
        # Area = (sqrt(3)/4) * side^2 = sqrt(3)
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],
                [1.0, np.sqrt(3), 0.0],
            ]
        )
        faces = np.array([[0, 1, 2]])
        area = compute_3d_surface_area(vertices, faces)
        expected = np.sqrt(3)  # ≈ 1.732
        assert np.isclose(area, expected, rtol=1e-5)

    def test_3d_surface(self):
        """Test area of a 3D surface (not flat)."""
        # Triangle tilted in 3D space
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0],
            ]
        )
        faces = np.array([[0, 1, 2]])
        area = compute_3d_surface_area(vertices, faces)
        # Cross product of edges: (1,0,0) x (0,1,1) = (0,-1,1)
        # |cross| = sqrt(0 + 1 + 1) = sqrt(2)
        # Area = 0.5 * sqrt(2)
        assert np.isclose(area, 0.5 * np.sqrt(2))

    def test_jax_version_matches(self):
        """Test that JIT version matches wrapper."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.5, 1.0, 0.5],
            ]
        )
        faces = np.array([[0, 1, 2]])
        area_wrapper = compute_3d_surface_area(vertices, faces)
        area_jax = float(
            compute_3d_surface_area_jax(jnp.asarray(vertices), jnp.asarray(faces))
        )
        assert np.isclose(area_wrapper, area_jax)

    def test_degenerate_triangle(self):
        """Test degenerate triangle (collinear points)."""
        vertices = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [2.0, 0.0, 0.0],  # Collinear with first two
            ]
        )
        faces = np.array([[0, 1, 2]])
        area = compute_3d_surface_area(vertices, faces)
        assert np.isclose(area, 0.0)


class TestCompute2DAreas:
    """Tests for compute_2d_areas function."""

    def test_single_ccw_triangle(self):
        """Test single counter-clockwise (correct) triangle."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        faces = jnp.array([[0, 1, 2]])
        total_area, neg_area = compute_2d_areas(uv, faces)
        assert np.isclose(float(total_area), 0.5)
        assert np.isclose(float(neg_area), 0.0)

    def test_single_cw_triangle(self):
        """Test single clockwise (flipped) triangle."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        )
        # Reversed winding: 0, 2, 1 instead of 0, 1, 2
        faces = jnp.array([[0, 2, 1]])
        total_area, neg_area = compute_2d_areas(uv, faces)
        assert np.isclose(float(total_area), -0.5)
        assert np.isclose(float(neg_area), 0.5)

    def test_mixed_orientation(self):
        """Test mesh with one CCW and one CW triangle."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
                [1.5, 1.0],
            ]
        )
        # First triangle CCW (positive), second triangle CW (negative)
        # Triangle [1, 2, 3]: v0=(1,0), v1=(0.5,1), v2=(1.5,1)
        # cross = (0.5-1)*(1-0) - (1.5-1)*(1-0) = -0.5 - 0.5 = -1.0 → negative
        faces = jnp.array(
            [
                [0, 1, 2],  # CCW - area = 0.5
                [1, 2, 3],  # CW - area = -0.5
            ]
        )
        total_area, neg_area = compute_2d_areas(uv, faces)
        # Total area: 0.5 - 0.5 = 0
        assert np.isclose(float(total_area), 0.0)
        # Negative area: |second triangle| = 0.5
        assert np.isclose(float(neg_area), 0.5)

    def test_total_plus_neg_equals_positive_area_sum(self):
        """Test that total_area + neg_area = sum of positive areas.

        The formula total_area + neg_area gives the sum of positive
        (non-flipped) triangle areas, which is used in FreeSurfer's
        area-preserving scaling to normalize by "useful" area.
        """
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
            ]
        )
        # Test with CCW (positive) triangle
        faces_ccw = jnp.array([[0, 1, 2]])
        total_ccw, neg_ccw = compute_2d_areas(uv, faces_ccw)

        # CCW: total=0.5, neg=0, total+neg=0.5 (positive area)
        assert np.isclose(float(total_ccw), 0.5)
        assert np.isclose(float(neg_ccw), 0.0)
        assert np.isclose(float(total_ccw + neg_ccw), 0.5)

        # Test with CW (negative/flipped) triangle
        faces_cw = jnp.array([[0, 2, 1]])
        total_cw, neg_cw = compute_2d_areas(uv, faces_cw)

        # CW: total=-0.5, neg=0.5, total+neg=0 (no positive area)
        assert np.isclose(float(total_cw), -0.5)
        assert np.isclose(float(neg_cw), 0.5)
        assert np.isclose(float(total_cw + neg_cw), 0.0)

    def test_unit_square(self):
        """Test unit square (two triangles, both positive)."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        )
        faces = jnp.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        total_area, neg_area = compute_2d_areas(uv, faces)
        assert np.isclose(float(total_area), 1.0)
        assert np.isclose(float(neg_area), 0.0)

    def test_degenerate_triangle(self):
        """Test degenerate (zero area) triangle."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [2.0, 0.0],  # Collinear
            ]
        )
        faces = jnp.array([[0, 1, 2]])
        total_area, neg_area = compute_2d_areas(uv, faces)
        assert np.isclose(float(total_area), 0.0)
        assert np.isclose(float(neg_area), 0.0)


class TestInitialScaleConfig:
    """Tests for initial_scale config parameter."""

    def test_default_value(self):
        """Test that default initial_scale is 3.0."""
        config = FlattenConfig()
        assert config.initial_scale == 3.0

    def test_custom_value(self):
        """Test setting custom initial_scale value."""
        config = FlattenConfig(initial_scale=5.0)
        assert config.initial_scale == 5.0

    def test_to_dict_includes_initial_scale(self):
        """Test that to_dict includes initial_scale."""
        config = FlattenConfig(initial_scale=4.0)
        d = config.to_dict()
        assert "initial_scale" in d
        assert d["initial_scale"] == 4.0

    def test_from_dict_loads_initial_scale(self):
        """Test that from_dict correctly loads initial_scale."""
        d = {
            "initial_scale": 2.5,
            "phases": [{"name": "test", "l_nlarea": 1.0, "l_dist": 1.0}],
        }
        config = FlattenConfig.from_dict(d)
        assert config.initial_scale == 2.5

    def test_json_roundtrip(self):
        """Test JSON roundtrip preserves initial_scale."""
        config = FlattenConfig(initial_scale=6.0)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            with open(temp_path, "w") as f:
                f.write(config.to_json())
            loaded = FlattenConfig.from_json_file(temp_path)
            assert loaded.initial_scale == 6.0
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestApplyAreaPreservingScale:
    """Tests for _apply_area_preserving_scale function."""

    def test_preserves_target_area(self):
        """Test that scaling achieves target area."""
        # Create a simple unit square
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [1.0, 1.0],
                [0.0, 1.0],
            ]
        )
        faces = jnp.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        orig_area = 4.0  # Target area = 4 (double the current)

        scaled_uv = _apply_area_preserving_scale(uv, faces, orig_area)

        # Compute new area
        total_area, _ = compute_2d_areas(scaled_uv, faces)
        assert np.isclose(float(total_area), orig_area, rtol=1e-5)

    def test_scaling_is_centered(self):
        """Test that scaling preserves centroid."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 2.0],
                [0.0, 2.0],
            ]
        )
        faces = jnp.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        orig_area = 16.0  # Target: scale up

        original_centroid = jnp.mean(uv, axis=0)
        scaled_uv = _apply_area_preserving_scale(uv, faces, orig_area)
        scaled_centroid = jnp.mean(scaled_uv, axis=0)

        assert np.allclose(original_centroid, scaled_centroid, atol=1e-5)

    def test_scale_down(self):
        """Test scaling down (target area < current area)."""
        uv = jnp.array(
            [
                [0.0, 0.0],
                [2.0, 0.0],
                [2.0, 2.0],
                [0.0, 2.0],
            ]
        )
        faces = jnp.array(
            [
                [0, 1, 2],
                [0, 2, 3],
            ]
        )
        # Current area = 4, target = 1
        orig_area = 1.0

        scaled_uv = _apply_area_preserving_scale(uv, faces, orig_area)
        total_area, _ = compute_2d_areas(scaled_uv, faces)
        assert np.isclose(float(total_area), orig_area, rtol=1e-5)

    def test_handles_negative_area_triangles(self):
        """Test handling of mesh with flipped triangles."""
        # Create mesh with one flipped triangle
        uv = jnp.array(
            [
                [0.0, 0.0],
                [1.0, 0.0],
                [0.5, 1.0],
                [1.5, 0.5],
            ]
        )
        # First triangle CCW, second CW (flipped)
        faces = jnp.array(
            [
                [0, 1, 2],  # CCW
                [1, 2, 3],  # Could be either orientation
            ]
        )
        orig_area = 2.0

        # Should not raise, should handle gracefully
        scaled_uv = _apply_area_preserving_scale(uv, faces, orig_area)
        assert scaled_uv.shape == uv.shape

    def test_division_by_zero_protection(self):
        """Test that degenerate case doesn't cause division by zero."""
        # Degenerate mesh: all vertices at same point
        uv = jnp.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        )
        faces = jnp.array([[0, 1, 2]])
        orig_area = 1.0

        # Should not raise - epsilon protection should kick in
        scaled_uv = _apply_area_preserving_scale(uv, faces, orig_area)
        assert not jnp.any(jnp.isnan(scaled_uv))
        assert not jnp.any(jnp.isinf(scaled_uv))


class TestFinalNegativeAreaRemovalConfig:
    """Tests for FinalNegativeAreaRemovalConfig dataclass."""

    def test_default_values(self):
        """Test default values match FreeSurfer defaults."""
        config = FinalNegativeAreaRemovalConfig()
        assert config.enabled is True
        assert config.base_averages == 32  # Capped in FreeSurfer
        assert config.l_nlarea == 1.0
        # Uses full ratio schedule like initial NAR
        assert config.l_dist_ratios == [1e-6, 1e-5, 1e-3, 1e-2, 1e-1]
        assert config.base_tol == 0.01  # Tighter than initial
        assert config.iters_per_level == 30

    def test_custom_values(self):
        """Test custom values for FinalNegativeAreaRemovalConfig."""
        config = FinalNegativeAreaRemovalConfig(
            enabled=False,
            base_averages=16,
            l_nlarea=2.0,
            l_dist_ratios=[1e-4, 1e-3, 1e-2],
            base_tol=0.005,
            iters_per_level=50,
        )
        assert config.enabled is False
        assert config.base_averages == 16
        assert config.l_nlarea == 2.0
        assert config.l_dist_ratios == [1e-4, 1e-3, 1e-2]
        assert config.base_tol == 0.005
        assert config.iters_per_level == 50

    def test_disabled_by_default_is_false(self):
        """Verify final NAR is enabled by default (unlike scale_area)."""
        config = FinalNegativeAreaRemovalConfig()
        assert config.enabled is True


class TestFinalNegativeAreaRemovalSerialization:
    """Tests for FinalNegativeAreaRemovalConfig serialization in FlattenConfig."""

    def test_to_dict_includes_final_nar(self):
        """Test that to_dict includes final_negative_area_removal."""
        config = FlattenConfig()
        d = config.to_dict()
        assert "final_negative_area_removal" in d
        assert d["final_negative_area_removal"]["enabled"] is True
        assert d["final_negative_area_removal"]["base_averages"] == 32
        assert d["final_negative_area_removal"]["l_dist_ratios"] == [
            1e-6,
            1e-5,
            1e-3,
            1e-2,
            1e-1,
        ]

    def test_from_dict_loads_final_nar(self):
        """Test that from_dict correctly loads final_negative_area_removal."""
        d = {
            "final_negative_area_removal": {
                "enabled": False,
                "base_averages": 16,
                "l_nlarea": 0.5,
                "l_dist_ratios": [1e-4, 1e-3],
                "base_tol": 0.02,
                "iters_per_level": 20,
            }
        }
        config = FlattenConfig.from_dict(d)
        assert config.final_negative_area_removal.enabled is False
        assert config.final_negative_area_removal.base_averages == 16
        assert config.final_negative_area_removal.l_nlarea == 0.5
        assert config.final_negative_area_removal.l_dist_ratios == [1e-4, 1e-3]
        assert config.final_negative_area_removal.base_tol == 0.02
        assert config.final_negative_area_removal.iters_per_level == 20

    def test_json_roundtrip_preserves_final_nar(self):
        """Test JSON roundtrip preserves final_negative_area_removal settings."""
        config = FlattenConfig()
        config.final_negative_area_removal.enabled = False
        config.final_negative_area_removal.base_averages = 64
        config.final_negative_area_removal.l_dist_ratios = [1e-5, 1e-4, 1e-3]

        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            temp_path = f.name

        try:
            with open(temp_path, "w") as f:
                f.write(config.to_json())
            loaded = FlattenConfig.from_json_file(temp_path)
            assert loaded.final_negative_area_removal.enabled is False
            assert loaded.final_negative_area_removal.base_averages == 64
            assert loaded.final_negative_area_removal.l_dist_ratios == [
                1e-5,
                1e-4,
                1e-3,
            ]
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestBoundaryVertexPreservation:
    """Tests for boundary vertex preservation through SurfaceFlattener."""

    def test_is_border_preserved_through_save_result(self):
        """
        Test that border vertex flags are preserved from input patch to output.

        This is a regression test for the bug where is_border was discarded
        during SurfaceFlattener.load_data() and not passed to write_patch().
        """
        import nibabel.freesurfer.io as fsio
        from autoflatten.io import write_patch, read_patch
        from autoflatten.backend.pyflatten import (
            SurfaceFlattener,
            PyflattenConfig as FlattenConfig,
        )

        # Create a simple mesh: a strip of triangles
        # Vertices form a grid:
        #   0---2---4---6
        #   |\ | \ | \ |
        #   | \|  \|  \|
        #   1---3---5---7
        n_cols = 4
        vertices = []
        for i in range(n_cols):
            vertices.append([float(i), 0.0, 0.0])  # Top row
            vertices.append([float(i), 1.0, 0.0])  # Bottom row
        vertices = np.array(vertices, dtype=np.float32)

        # Create faces (counter-clockwise winding)
        faces = []
        for i in range(n_cols - 1):
            top_left = 2 * i
            top_right = 2 * i + 2
            bot_left = 2 * i + 1
            bot_right = 2 * i + 3
            faces.append([top_left, bot_left, top_right])
            faces.append([bot_left, bot_right, top_right])
        faces = np.array(faces, dtype=np.int32)

        n_vertices = len(vertices)
        original_indices = np.arange(n_vertices, dtype=np.int32)

        # Mark boundary vertices (outer edges of the strip)
        is_border = np.zeros(n_vertices, dtype=bool)
        is_border[0] = True  # First vertex
        is_border[1] = True  # Second vertex
        is_border[-2] = True  # Second-to-last vertex
        is_border[-1] = True  # Last vertex

        with tempfile.TemporaryDirectory() as temp_dir:
            # Write surface file using nibabel
            surface_path = os.path.join(temp_dir, "test.smoothwm")
            fsio.write_geometry(surface_path, vertices, faces)

            # Write patch file with border vertices
            patch_path = os.path.join(temp_dir, "test.patch.3d")
            write_patch(patch_path, vertices, original_indices, is_border)

            # Load through SurfaceFlattener
            config = FlattenConfig(verbose=False)
            flattener = SurfaceFlattener(config)
            flattener.load_data(patch_path, surface_path)

            # Verify is_border was stored
            assert hasattr(
                flattener, "is_border"
            ), "SurfaceFlattener should have is_border attribute"
            assert flattener.is_border is not None, "is_border should not be None"

            # Create output UV (just use XY coordinates as simple "flat" result)
            uv = flattener.vertices[:, :2]

            # Save result
            output_path = os.path.join(temp_dir, "test.flat.patch.3d")
            flattener.save_result(uv, output_path)

            # Read back the output patch
            _, read_indices, read_is_border = read_patch(output_path)

            # Verify border vertices are preserved
            # Note: vertices may be reordered/filtered, so we need to check
            # that the border status matches for corresponding original indices
            for i, orig_idx in enumerate(flattener.orig_indices):
                expected_border = is_border[orig_idx]
                actual_border = read_is_border[i]
                assert actual_border == expected_border, (
                    f"Border status mismatch for original vertex {orig_idx}: "
                    f"expected {expected_border}, got {actual_border}"
                )

            # Also verify at least some border vertices exist in output
            n_border_out = np.sum(read_is_border)
            n_border_in = np.sum(flattener.is_border)
            assert n_border_out == n_border_in, (
                f"Number of border vertices mismatch: input had {n_border_in}, "
                f"output has {n_border_out}"
            )


# =============================================================================
# Tier 2: Energy Function Tests
# =============================================================================


class TestPrepareMetricData:
    """Tests for prepare_metric_data function."""

    def test_padding_with_variable_neighbors(self):
        """Test padding arrays with different neighbor counts."""
        from autoflatten.backend.pyflatten.energy import prepare_metric_data

        # Vertex 0 has 2 neighbors, vertex 1 has 3 neighbors
        k_rings = [np.array([1, 2]), np.array([0, 2, 3])]
        target_distances = [np.array([1.0, 1.0]), np.array([1.0, 1.0, 1.414])]

        neighbors, targets, mask = prepare_metric_data(k_rings, target_distances)

        # Should be padded to max_neighbors=3
        assert neighbors.shape == (2, 3)
        assert targets.shape == (2, 3)
        assert mask.shape == (2, 3)

        # Check mask is correct
        assert mask[0, 0] and mask[0, 1] and not mask[0, 2]
        assert mask[1, 0] and mask[1, 1] and mask[1, 2]

    def test_single_vertex_single_neighbor(self):
        """Test with minimal case."""
        from autoflatten.backend.pyflatten.energy import prepare_metric_data

        k_rings = [np.array([1])]
        target_distances = [np.array([1.0])]

        neighbors, targets, mask = prepare_metric_data(k_rings, target_distances)

        assert neighbors.shape == (1, 1)
        assert neighbors[0, 0] == 1
        assert targets[0, 0] == 1.0
        assert mask[0, 0]


class TestGetVerticesWithNegativeArea:
    """Tests for get_vertices_with_negative_area function."""

    def test_no_negative_area(self, simple_quad_uv):
        """Test mesh with no flipped triangles."""
        from autoflatten.backend.pyflatten.energy import get_vertices_with_negative_area

        uv = jnp.array(simple_quad_uv)
        faces = jnp.array([[0, 1, 2], [1, 3, 2]])

        has_neg = get_vertices_with_negative_area(uv, faces)

        assert not any(has_neg)

    def test_detects_flipped_triangle(self):
        """Test detection of vertices in flipped triangles."""
        from autoflatten.backend.pyflatten.energy import get_vertices_with_negative_area

        uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        # Second triangle is CW (flipped)
        faces = jnp.array([[0, 1, 2], [1, 2, 3]])

        has_neg = get_vertices_with_negative_area(uv, faces)

        # Vertices 1, 2, 3 are in the flipped triangle
        assert not has_neg[0]  # Only in CCW triangle
        assert has_neg[1]  # In both
        assert has_neg[2]  # In both
        assert has_neg[3]  # Only in CW triangle


class TestPrepareSmoothingData:
    """Tests for prepare_smoothing_data function."""

    def test_adjacency_from_quad_mesh(self, simple_quad_mesh):
        """Test 1-ring adjacency construction."""
        from autoflatten.backend.pyflatten.energy import prepare_smoothing_data

        vertices, faces = simple_quad_mesh

        neighbors, mask, counts = prepare_smoothing_data(faces, len(vertices))

        assert neighbors.shape[0] == 4
        assert mask.shape[0] == 4
        assert len(counts) == 4

        # Each vertex should have 2-3 neighbors in a quad
        assert all(c >= 3 for c in counts)  # counts = degree + 1

    def test_triangle_adjacency(self):
        """Test adjacency for single triangle."""
        from autoflatten.backend.pyflatten.energy import prepare_smoothing_data

        faces = np.array([[0, 1, 2]])

        neighbors, mask, counts = prepare_smoothing_data(faces, 3)

        # Each vertex has 2 neighbors
        assert all(counts == 3)  # 2 neighbors + 1
        assert np.sum(mask) == 6  # 3 vertices * 2 neighbors each


class TestSmoothGradientOnce:
    """Tests for smooth_gradient_once function."""

    def test_averaging_effect(self):
        """Test that smoothing averages gradients."""
        from autoflatten.backend.pyflatten.energy import smooth_gradient_once

        # 3 vertices in a line: 0 -- 1 -- 2
        grad = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]])

        # Vertex 1 is connected to 0 and 2
        neighbors = jnp.array([[1, 0], [0, 2], [1, 0]])  # padding with 0
        mask = jnp.array([[True, False], [True, True], [True, False]])
        counts = jnp.array([2, 3, 2])  # degree + 1

        smoothed = smooth_gradient_once(grad, neighbors, mask, counts)

        # Vertex 1's gradient should decrease (averaged with zeros)
        assert float(smoothed[1, 0]) < 1.0
        # Vertex 0 should increase (averaged with vertex 1)
        assert float(smoothed[0, 0]) > 0.0


# =============================================================================
# Tier 2: Distance Function Tests
# =============================================================================


class TestBuildMeshGraph:
    """Tests for build_mesh_graph function."""

    def test_csr_matrix_construction(self, simple_quad_mesh):
        """Test sparse matrix construction."""
        from autoflatten.distance import build_mesh_graph

        vertices, faces = simple_quad_mesh
        graph = build_mesh_graph(vertices, faces)

        # Should be 4x4 sparse matrix
        assert graph.shape == (4, 4)

        # Should be symmetric
        assert (graph != graph.T).nnz == 0

    def test_edge_weights_from_geometry(self):
        """Test that edge weights match geometric distances."""
        from autoflatten.distance import build_mesh_graph

        # Right triangle with known edge lengths
        vertices = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        faces = np.array([[0, 1, 2]])

        graph = build_mesh_graph(vertices, faces)

        # Edge 0-1 should be length 3
        assert np.isclose(graph[0, 1], 3.0)
        # Edge 0-2 should be length 4
        assert np.isclose(graph[0, 2], 4.0)
        # Edge 1-2 should be length 5 (hypotenuse)
        assert np.isclose(graph[1, 2], 5.0)


class TestGetKRing:
    """Tests for get_k_ring function."""

    def test_1_ring_on_quad(self, simple_quad_mesh):
        """Test 1-ring on simple quad with specific neighbor verification.

        Quad mesh layout:
            2---3
            |\\  |
            | \\ |
            |  \\|
            0---1

        Faces: [0,1,2] and [1,3,2]
        """
        from autoflatten.distance import get_k_ring

        vertices, faces = simple_quad_mesh
        k_rings = get_k_ring(faces, len(vertices), k=1)

        assert len(k_rings) == 4, f"Expected 4 vertices, got {len(k_rings)}"

        # Verify specific adjacencies based on mesh topology
        # Vertex 0: adjacent to 1 (shared edge) and 2 (shared edge)
        assert set(k_rings[0]) == {
            1,
            2,
        }, f"Vertex 0 should be adjacent to {{1, 2}}, got {set(k_rings[0])}"
        # Vertex 1: adjacent to 0, 2 (from face [0,1,2]) and 3 (from face [1,3,2])
        assert set(k_rings[1]) == {
            0,
            2,
            3,
        }, f"Vertex 1 should be adjacent to {{0, 2, 3}}, got {set(k_rings[1])}"
        # Vertex 2: adjacent to 0, 1 (from face [0,1,2]) and 3 (from face [1,3,2])
        assert set(k_rings[2]) == {
            0,
            1,
            3,
        }, f"Vertex 2 should be adjacent to {{0, 1, 3}}, got {set(k_rings[2])}"
        # Vertex 3: adjacent to 1 and 2 (from face [1,3,2])
        assert set(k_rings[3]) == {
            1,
            2,
        }, f"Vertex 3 should be adjacent to {{1, 2}}, got {set(k_rings[3])}"

    def test_2_ring_includes_more_vertices(self, triangle_strip_mesh):
        """Test that 2-ring includes more vertices than 1-ring."""
        from autoflatten.distance import get_k_ring

        vertices, faces = triangle_strip_mesh

        k_rings_1 = get_k_ring(faces, len(vertices), k=1)
        k_rings_2 = get_k_ring(faces, len(vertices), k=2)

        # 2-ring should have at least as many vertices as 1-ring
        for kr1, kr2 in zip(k_rings_1, k_rings_2):
            assert len(kr2) >= len(kr1)


class TestSelectAngularSamples:
    """Tests for select_angular_samples function."""

    def test_returns_all_if_fewer_than_n_samples(self):
        """Test that all points are returned if fewer than n_samples."""
        from autoflatten.distance import select_angular_samples

        angles = np.array([0.0, np.pi / 2, np.pi])
        selected = select_angular_samples(angles, n_samples=8)

        assert len(selected) == 3
        assert set(selected) == {0, 1, 2}

    def test_uniform_sampling(self):
        """Test angular sampling with uniform distribution."""
        from autoflatten.distance import select_angular_samples

        # 16 uniformly distributed angles
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        selected = select_angular_samples(angles, n_samples=8)

        # With uniform distribution, should get exactly 8 samples
        assert (
            len(selected) == 8
        ), f"Expected 8 samples from 16 uniform angles, got {len(selected)}"
        # Selected indices should be valid
        assert all(
            0 <= idx < 16 for idx in selected
        ), f"Selected indices out of range: {selected}"
        # No duplicates
        assert len(set(selected)) == len(
            selected
        ), f"Selected indices contain duplicates: {selected}"

    def test_empty_input(self):
        """Test with empty input returns empty array of correct type."""
        from autoflatten.distance import select_angular_samples

        angles = np.array([])
        selected = select_angular_samples(angles, n_samples=8)

        assert isinstance(
            selected, np.ndarray
        ), f"Expected ndarray, got {type(selected)}"
        assert len(selected) == 0, f"Expected empty array, got {len(selected)} elements"


class TestAngularKernelParity:
    """The parallel Numba k-ring kernel must match the NumPy/serial path bit-for-bit."""

    def test_njit_sampler_matches_numpy(self):
        from autoflatten.distance import (
            _select_angular_samples_njit,
            select_angular_samples,
        )

        rng = np.random.default_rng(0)
        for n_samples in (6, 8):
            for m in (0, 1, 5, 6, 7, 20, 100):
                angles = rng.uniform(-np.pi, np.pi, size=m)
                exp = select_angular_samples(angles, n_samples=n_samples)
                got = _select_angular_samples_njit(angles, n_samples)
                assert np.array_equal(
                    np.asarray(exp), np.asarray(got)
                ), f"m={m} n={n_samples}: {exp} vs {got}"

    def _small_mesh(self):
        # A subdivided plane with a little z-relief so tangent frames are nontrivial.
        n = 12
        xs, ys = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
        zs = 0.05 * np.sin(4 * xs) * np.cos(4 * ys)
        verts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1).astype(
            np.float64
        )
        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                a = i * n + j
                b = a + 1
                c = a + n
                d = c + 1
                faces.append([a, b, d])
                faces.append([a, d, c])
        return verts, np.asarray(faces, dtype=np.int64)

    def test_numba_kernel_matches_reference(self):
        """Kernel == the original serial loop over the SAME (discovery-order) rings.

        The ``use_numba=False`` fallback sorts each ring, so it intentionally differs; the
        meaningful guarantee is that the parallel kernel reproduces the original numba
        production path (``get_rings_by_level_fast`` + serial sampling) bit-for-bit.
        """
        from autoflatten.distance import (
            GRAPH_DISTANCE_CORRECTION,
            _limited_dijkstra_numba,
            build_mesh_graph,
            compute_kring_geodesic_distances_angular as ang,
            compute_vertex_normals,
            get_rings_by_level_fast,
            project_to_tangent_plane,
            select_angular_samples,
        )

        verts, faces = self._small_mesh()
        k, nspr = 4, 6
        kr_n, td_n = ang(verts, faces, k, n_samples_per_ring=nspr, use_numba=True)

        # Reference: the original numba-path loop (discovery-order rings).
        graph = build_mesh_graph(verts, faces)
        rings = get_rings_by_level_fast(faces, verts.shape[0], k)
        normals = compute_vertex_normals(verts.astype(np.float64), faces)
        for v in range(verts.shape[0]):
            nb = []
            for level in range(k):
                ring = rings[v][level]
                if len(ring) == 0:
                    continue
                xy = project_to_tangent_plane(verts[v], normals[v], verts[ring])
                ang_ = np.arctan2(xy[:, 1], xy[:, 0])
                idx = select_angular_samples(ang_, nspr)
                if len(idx) > 0:
                    nb.extend(ring[idx])
            nb = np.array(nb, dtype=np.int64)
            d = (
                _limited_dijkstra_numba(
                    graph.indptr,
                    graph.indices,
                    graph.data,
                    v,
                    nb,
                    GRAPH_DISTANCE_CORRECTION,
                )
                if len(nb) > 0
                else np.array([])
            )
            assert np.array_equal(np.asarray(kr_n[v]), nb), v
            assert np.array_equal(np.asarray(td_n[v], dtype=np.float64), d), v


class TestThreadConfig:
    """Tests for set_num_threads and get_num_threads."""

    def test_set_get_num_threads(self):
        """Test setting and getting thread count."""
        from autoflatten.distance import set_num_threads, get_num_threads

        original = get_num_threads()

        try:
            set_num_threads(2)
            assert get_num_threads() == 2
        finally:
            # Restore original
            set_num_threads(original)


# =============================================================================
# Tier 2: Algorithm Utility Tests
# =============================================================================


class TestValidateTopology:
    """Tests for validate_topology function."""

    def test_valid_disk_topology(self, simple_quad_mesh):
        """Test that a quad mesh has valid disk topology (Euler characteristic 1)."""
        from autoflatten.mesh import validate_topology

        vertices, faces = simple_quad_mesh

        # Should return 1 (Euler characteristic for disk topology)
        result = validate_topology(vertices, faces)
        assert result == 1

    def test_single_triangle_is_valid(self):
        """Test that a single triangle is valid (Euler characteristic 1)."""
        from autoflatten.mesh import validate_topology

        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]])

        # Should return 1 (Euler characteristic for disk topology)
        result = validate_topology(vertices, faces)
        assert result == 1


# =============================================================================
# Tier 3: Area Energy Function Tests
# =============================================================================


class TestComputeAreaEnergyFsV6:
    """Tests for compute_area_energy_fs_v6 (log-softplus area energy)."""

    def test_low_energy_on_positive_areas(self):
        """Test that positive areas give low energy."""
        from autoflatten.backend.pyflatten.energy import compute_area_energy_fs_v6

        # CCW triangles (positive areas)
        uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        faces = jnp.array([[0, 1, 2], [0, 2, 3]])

        energy = compute_area_energy_fs_v6(uv, faces)

        # Energy should be low for positive areas
        assert float(energy) < 1.0

    def test_high_energy_on_negative_areas(self):
        """Test that negative (flipped) areas give high energy."""
        from autoflatten.backend.pyflatten.energy import compute_area_energy_fs_v6

        # CW triangle (negative area)
        uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
        faces_good = jnp.array([[0, 1, 2]])  # CCW
        faces_bad = jnp.array([[0, 2, 1]])  # CW

        energy_good = compute_area_energy_fs_v6(uv, faces_good)
        energy_bad = compute_area_energy_fs_v6(uv, faces_bad)

        assert float(energy_bad) > float(energy_good)

    def test_linear_penalty_for_very_negative_areas(self):
        """Test that log-softplus gives linear penalty for large negative areas."""
        from autoflatten.backend.pyflatten.energy import compute_area_energy_fs_v6

        # Large negative area (scaled up triangle, flipped)
        uv_small = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
        uv_large = jnp.array([[0.0, 0.0], [10.0, 0.0], [5.0, 10.0]])
        faces = jnp.array([[0, 2, 1]])  # CW (flipped)

        energy_small = compute_area_energy_fs_v6(uv_small, faces)
        energy_large = compute_area_energy_fs_v6(uv_large, faces)

        # Larger negative area should have higher energy
        assert float(energy_large) > float(energy_small)


# =============================================================================
# Tier 3: Distance Function Tests
# =============================================================================


class TestGetRingsByLevel:
    """Tests for get_rings_by_level and get_rings_by_level_fast functions."""

    def test_rings_separated_by_level(self, simple_quad_mesh):
        """Test that rings are correctly separated by level."""
        from autoflatten.distance import get_rings_by_level

        vertices, faces = simple_quad_mesh
        n_vertices = len(vertices)

        rings = get_rings_by_level(faces, n_vertices, k=2)

        # Each vertex should have k=2 levels
        assert len(rings) == n_vertices
        for v_rings in rings:
            assert len(v_rings) == 2

    def test_1_ring_contains_direct_neighbors(self, simple_quad_mesh):
        """Test that level 0 (1-ring) contains only direct neighbors."""
        from autoflatten.distance import get_rings_by_level
        import igl

        vertices, faces = simple_quad_mesh
        n_vertices = len(vertices)

        rings = get_rings_by_level(faces, n_vertices, k=1)

        # Compare with igl adjacency list
        adj = igl.adjacency_list(faces.astype(np.int64))

        for v in range(n_vertices):
            ring_0 = set(rings[v][0])
            adj_set = set(adj[v])
            assert ring_0 == adj_set

    def test_2_ring_excludes_1_ring_vertices(self, triangle_strip_mesh):
        """Test that level 1 (2-ring) doesn't include 1-ring vertices."""
        from autoflatten.distance import get_rings_by_level

        vertices, faces = triangle_strip_mesh
        n_vertices = len(vertices)

        rings = get_rings_by_level(faces, n_vertices, k=2)

        for v in range(n_vertices):
            ring_0 = set(rings[v][0])
            ring_1 = set(rings[v][1])
            # No overlap between levels
            assert ring_0.isdisjoint(ring_1)

    def test_fast_version_matches_slow(self, simple_quad_mesh):
        """Test that Numba-accelerated version matches pure Python."""
        from autoflatten.distance import (
            get_rings_by_level,
            get_rings_by_level_fast,
        )

        vertices, faces = simple_quad_mesh
        n_vertices = len(vertices)

        rings_slow = get_rings_by_level(faces, n_vertices, k=2)
        rings_fast = get_rings_by_level_fast(faces, n_vertices, k=2)

        for v in range(n_vertices):
            for level in range(2):
                slow_set = set(rings_slow[v][level])
                fast_set = set(rings_fast[v][level])
                assert slow_set == fast_set


class TestProjectToTangentPlane:
    """Tests for project_to_tangent_plane function."""

    def test_projects_to_2d(self):
        """Test that projection produces correct 2D coordinates."""
        from autoflatten.distance import project_to_tangent_plane

        center = np.array([0.0, 0.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])  # z-axis normal
        neighbors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])

        xy = project_to_tangent_plane(center, normal, neighbors)

        assert xy.shape == (3, 2), f"Expected shape (3, 2), got {xy.shape}"

        # With z-axis normal, points in xy-plane project to themselves
        # Check that distances from origin are preserved
        expected_distances = np.array([1.0, 1.0, 1.0])
        actual_distances = np.linalg.norm(xy, axis=1)
        np.testing.assert_allclose(
            actual_distances,
            expected_distances,
            rtol=1e-5,
            err_msg="Projection should preserve distances for coplanar points",
        )

    def test_preserves_distances_on_plane(self):
        """Test that distances are approximately preserved for coplanar points."""
        from autoflatten.distance import project_to_tangent_plane

        center = np.array([0.0, 0.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])

        # Points on the xy-plane
        neighbors = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, 1.0, 0.0]])

        xy = project_to_tangent_plane(center, normal, neighbors)

        # Check distances from origin
        dist_3d = np.linalg.norm(neighbors, axis=1)
        dist_2d = np.linalg.norm(xy, axis=1)

        np.testing.assert_allclose(dist_2d, dist_3d, rtol=1e-5)

    def test_handles_different_normal_orientations(self):
        """Test projection with normals in different directions."""
        from autoflatten.distance import project_to_tangent_plane

        center = np.array([0.0, 0.0, 0.0])
        neighbors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

        # X-axis normal
        normal_x = np.array([1.0, 0.0, 0.0])
        xy_x = project_to_tangent_plane(center, normal_x, neighbors)
        assert xy_x.shape == (2, 2)

        # Y-axis normal
        normal_y = np.array([0.0, 1.0, 0.0])
        xy_y = project_to_tangent_plane(center, normal_y, neighbors)
        assert xy_y.shape == (2, 2)

    def test_single_neighbor(self):
        """Test with a single neighbor."""
        from autoflatten.distance import project_to_tangent_plane

        center = np.array([0.0, 0.0, 0.0])
        normal = np.array([0.0, 0.0, 1.0])
        neighbors = np.array([[1.0, 0.0, 0.0]])

        xy = project_to_tangent_plane(center, normal, neighbors)

        assert xy.shape == (1, 2)
        assert np.isclose(np.linalg.norm(xy[0]), 1.0)


class TestComputeVertexNormals:
    """Tests for compute_vertex_normals function."""

    def test_unit_normals(self, simple_quad_mesh):
        """Test that vertex normals are unit vectors."""
        from autoflatten.distance import compute_vertex_normals

        vertices, faces = simple_quad_mesh

        normals = compute_vertex_normals(vertices.astype(np.float64), faces)

        norms = np.linalg.norm(normals, axis=1)
        np.testing.assert_allclose(norms, 1.0, rtol=1e-5)

    def test_flat_surface_has_uniform_normals(self, simple_quad_mesh):
        """Test that a flat surface has uniform normals."""
        from autoflatten.distance import compute_vertex_normals

        vertices, faces = simple_quad_mesh

        normals = compute_vertex_normals(vertices.astype(np.float64), faces)

        # All normals should be parallel (same direction)
        # Check that all normals are close to the first one
        for i in range(1, len(normals)):
            dot = np.dot(normals[0], normals[i])
            assert np.isclose(abs(dot), 1.0, rtol=1e-5)


# =============================================================================
# Additional Tests: _limited_dijkstra (Python fallback)
# =============================================================================


class TestLimitedDijkstra:
    """Tests for _limited_dijkstra Python fallback function."""

    def test_computes_correct_distances(self, simple_quad_mesh):
        """Test that Dijkstra computes correct shortest path distances."""
        from autoflatten.distance import _limited_dijkstra, build_mesh_graph

        vertices, faces = simple_quad_mesh
        graph = build_mesh_graph(vertices, faces)

        # From vertex 0, find distances to vertices 1, 2, 3
        k_ring = np.array([1, 2, 3])
        distances = _limited_dijkstra(0, k_ring, graph, correction=1.0)

        assert len(distances) == 3, f"Expected 3 distances, got {len(distances)}"

        # Vertex 0 is at (0,0,0), vertex 1 at (1,0,0), vertex 2 at (0,1,0)
        # Direct distance 0->1 = 1.0, 0->2 = 1.0
        assert np.isclose(
            distances[0], 1.0, rtol=1e-5
        ), f"Distance to vertex 1 should be 1.0, got {distances[0]}"
        assert np.isclose(
            distances[1], 1.0, rtol=1e-5
        ), f"Distance to vertex 2 should be 1.0, got {distances[1]}"

    def test_empty_k_ring_returns_empty(self, simple_quad_mesh):
        """Test that empty k_ring returns empty array."""
        from autoflatten.distance import _limited_dijkstra, build_mesh_graph

        vertices, faces = simple_quad_mesh
        graph = build_mesh_graph(vertices, faces)

        k_ring = np.array([], dtype=np.int64)
        distances = _limited_dijkstra(0, k_ring, graph, correction=1.0)

        assert (
            len(distances) == 0
        ), f"Expected empty array, got {len(distances)} elements"

    def test_correction_factor_applied(self, simple_quad_mesh):
        """Test that correction factor is applied as a divisor.

        The correction factor divides the raw graph distance: result = dist / correction.
        This is used to convert graph distances to geodesic estimates.
        """
        from autoflatten.distance import _limited_dijkstra, build_mesh_graph

        vertices, faces = simple_quad_mesh
        graph = build_mesh_graph(vertices, faces)

        k_ring = np.array([1])

        # Without correction (correction=1.0)
        dist_no_corr = _limited_dijkstra(0, k_ring, graph, correction=1.0)
        # With correction factor of 2.0 (divides distance by 2)
        dist_with_corr = _limited_dijkstra(0, k_ring, graph, correction=2.0)

        # Correction is a divisor: result = dist / correction
        expected = dist_no_corr[0] / 2.0
        assert np.isclose(
            dist_with_corr[0], expected, rtol=1e-5
        ), f"Expected corrected distance {expected}, got {dist_with_corr[0]}"


# =============================================================================
# Additional Tests: Invalid Input Handling
# =============================================================================


class TestInvalidInputHandling:
    """Tests for proper handling of invalid or edge-case inputs."""

    def test_prepare_metric_data_empty_input_raises(self):
        """Test prepare_metric_data raises ValueError on empty k_rings list.

        Empty input is invalid because max() fails on empty sequence.
        This is expected behavior - the algorithm needs at least one vertex.
        """
        from autoflatten.backend.pyflatten.energy import prepare_metric_data

        k_rings = []
        target_distances = []

        # Error message varies by Python version:
        # - Python 3.10: "max() arg is an empty sequence"
        # - Python 3.12: "max() iterable argument is empty"
        with pytest.raises(ValueError, match="empty"):
            prepare_metric_data(k_rings, target_distances)

    def test_build_mesh_graph_single_triangle(self):
        """Test building graph from single triangle mesh."""
        from autoflatten.distance import build_mesh_graph

        vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]])
        faces = np.array([[0, 1, 2]])

        graph = build_mesh_graph(vertices, faces)

        assert graph.shape == (3, 3), f"Expected (3,3) graph, got {graph.shape}"
        # Each vertex should be connected to 2 others
        assert graph.nnz == 6, (  # 3 edges * 2 (symmetric)
            f"Expected 6 non-zero entries (symmetric), got {graph.nnz}"
        )

    def test_count_boundary_loops_no_shared_edges(self):
        """Test boundary counting with two separate triangles (no shared edges)."""
        # Two separate triangles (not connected)
        faces = np.array([[0, 1, 2], [3, 4, 5]])

        n_loops, loops = count_boundary_loops(faces)

        # Each triangle has its own boundary loop
        assert n_loops == 2, f"Expected 2 boundary loops, got {n_loops}"

    def test_get_vertices_with_negative_area_empty_faces(self):
        """Test negative area detection with empty faces array."""
        from autoflatten.backend.pyflatten.energy import get_vertices_with_negative_area

        uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])
        faces = jnp.array([]).reshape(0, 3).astype(jnp.int32)

        has_neg = get_vertices_with_negative_area(uv, faces)

        # No faces means no negative areas
        assert not any(has_neg), "Expected no negative area flags with empty faces"

    def test_compute_2d_areas_single_face(self):
        """Test 2D area computation with single face."""
        uv = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        faces = jnp.array([[0, 1, 2]])

        total_area, neg_area = compute_2d_areas(uv, faces)

        assert np.isclose(
            float(total_area), 0.5
        ), f"Expected area 0.5 for unit right triangle, got {float(total_area)}"
        assert np.isclose(
            float(neg_area), 0.0
        ), f"Expected no negative area for CCW triangle, got {float(neg_area)}"


# =============================================================================
# Tests Using mesh_with_flipped_triangle Fixture
# =============================================================================


class TestFlippedTriangleMesh:
    """Tests using the mesh_with_flipped_triangle fixture.

    These tests verify behavior when a mesh contains triangles with
    incorrect winding order (CW instead of CCW), which results in
    negative signed area in 2D projections.
    """

    def test_negative_area_detection(self, mesh_with_flipped_triangle):
        """Test that get_vertices_with_negative_area detects flipped triangle."""
        from autoflatten.backend.pyflatten.energy import get_vertices_with_negative_area

        vertices, faces = mesh_with_flipped_triangle
        # Use XY coordinates as UV
        uv = jnp.array(vertices[:, :2])
        faces_jax = jnp.array(faces)

        has_neg = get_vertices_with_negative_area(uv, faces_jax)

        # Vertices 1, 2, 3 are in the flipped triangle [1, 2, 3]
        # Vertex 0 is only in the CCW triangle [0, 1, 2]
        assert not has_neg[0], "Vertex 0 should not be flagged (only in CCW triangle)"
        assert has_neg[1], "Vertex 1 should be flagged (in flipped triangle)"
        assert has_neg[2], "Vertex 2 should be flagged (in flipped triangle)"
        assert has_neg[3], "Vertex 3 should be flagged (in flipped triangle)"

    def test_compute_2d_areas_with_flip(self, mesh_with_flipped_triangle):
        """Test that compute_2d_areas reports negative area for flipped triangle."""
        vertices, faces = mesh_with_flipped_triangle
        uv = jnp.array(vertices[:, :2])
        faces_jax = jnp.array(faces)

        total_area, neg_area = compute_2d_areas(uv, faces_jax)

        # One triangle has positive area (~0.5), one has negative (~0.5)
        # Total absolute area should be ~1.0, negative area should be ~0.5
        assert (
            float(neg_area) > 0.4
        ), f"Expected significant negative area from flipped triangle, got {float(neg_area)}"

    def test_area_energy_higher_with_flip(
        self, mesh_with_flipped_triangle, simple_quad_mesh
    ):
        """Test that area energy is higher for mesh with flipped triangle."""
        from autoflatten.backend.pyflatten.energy import compute_area_energy_fs_v6

        # Good mesh (no flips)
        vertices_good, faces_good = simple_quad_mesh
        uv_good = jnp.array(vertices_good[:, :2])
        faces_good_jax = jnp.array(faces_good)

        # Bad mesh (one flip)
        vertices_bad, faces_bad = mesh_with_flipped_triangle
        uv_bad = jnp.array(vertices_bad[:, :2])
        faces_bad_jax = jnp.array(faces_bad)

        energy_good = compute_area_energy_fs_v6(uv_good, faces_good_jax)
        energy_bad = compute_area_energy_fs_v6(uv_bad, faces_bad_jax)

        assert float(energy_bad) > float(energy_good), (
            f"Flipped mesh should have higher area energy: "
            f"good={float(energy_good):.4f}, bad={float(energy_bad):.4f}"
        )

    def test_build_mesh_graph_with_flip(self, mesh_with_flipped_triangle):
        """Test that build_mesh_graph works correctly regardless of winding."""
        from autoflatten.distance import build_mesh_graph

        vertices, faces = mesh_with_flipped_triangle
        graph = build_mesh_graph(vertices, faces)

        # Graph should be 4x4 symmetric matrix
        assert graph.shape == (4, 4)
        assert (graph != graph.T).nnz == 0, "Graph should be symmetric"

        # All edges should have positive weights (distances)
        assert (graph.data > 0).all(), "All edge weights should be positive"


# =============================================================================
# Tests Using mesh_with_isolated_vertex Fixture
# =============================================================================


class TestIsolatedVertexMesh:
    """Tests using the mesh_with_isolated_vertex fixture.

    These tests verify behavior when a mesh contains vertices that are
    not connected to any faces, which can occur in real data after
    certain mesh operations.
    """

    def test_k_ring_connected_vertices(self, mesh_with_isolated_vertex):
        """Test k-ring for connected vertices in mesh with isolated vertex.

        Note: get_k_ring uses igl.adjacency_list which only includes vertices
        that appear in faces. For meshes with isolated vertices, only query
        k-rings for connected vertices (indices 0 to n_faces_vertices-1).
        """
        from autoflatten.distance import get_k_ring

        vertices, faces = mesh_with_isolated_vertex
        # Only get k-rings for vertices that appear in faces (0, 1, 2)
        n_connected = 3  # Vertices 0, 1, 2 are in the single triangle
        k_rings = get_k_ring(faces, n_connected, k=1)

        # Each vertex in the triangle has 2 neighbors
        assert len(k_rings[0]) == 2, "Vertex 0 should have 2 neighbors"
        assert len(k_rings[1]) == 2, "Vertex 1 should have 2 neighbors"
        assert len(k_rings[2]) == 2, "Vertex 2 should have 2 neighbors"

    def test_build_mesh_graph_isolated_vertex(self, mesh_with_isolated_vertex):
        """Test that build_mesh_graph handles isolated vertices correctly."""
        from autoflatten.distance import build_mesh_graph

        vertices, faces = mesh_with_isolated_vertex
        graph = build_mesh_graph(vertices, faces)

        # Graph should be 4x4 (includes isolated vertex)
        assert graph.shape == (4, 4)

        # Isolated vertex (index 3) should have no edges
        assert graph[3, :].nnz == 0, "Isolated vertex should have no outgoing edges"
        assert graph[:, 3].nnz == 0, "Isolated vertex should have no incoming edges"

        # Connected vertices should have edges
        assert graph[0, 1] > 0, "Edge 0-1 should exist"
        assert graph[0, 2] > 0, "Edge 0-2 should exist"
        assert graph[1, 2] > 0, "Edge 1-2 should exist"

    def test_prepare_smoothing_data_isolated_vertex(self, mesh_with_isolated_vertex):
        """Test that prepare_smoothing_data handles isolated vertices."""
        from autoflatten.backend.pyflatten.energy import prepare_smoothing_data

        vertices, faces = mesh_with_isolated_vertex

        neighbors, mask, counts = prepare_smoothing_data(faces, len(vertices))

        # Isolated vertex should have count=1 (degree 0 + 1)
        assert (
            counts[3] == 1
        ), f"Isolated vertex should have count=1 (degree+1), got {counts[3]}"

        # Isolated vertex should have all-False mask (no valid neighbors)
        assert not mask[
            3
        ].any(), "Isolated vertex should have no valid neighbors in mask"

    def test_get_vertices_with_negative_area_ignores_isolated(
        self, mesh_with_isolated_vertex
    ):
        """Test that negative area detection ignores isolated vertices."""
        from autoflatten.backend.pyflatten.energy import get_vertices_with_negative_area

        vertices, faces = mesh_with_isolated_vertex
        uv = jnp.array(vertices[:, :2])
        faces_jax = jnp.array(faces)

        has_neg = get_vertices_with_negative_area(uv, faces_jax)

        # No triangles are flipped, so no vertices should be flagged
        assert not any(has_neg[:3]), "Connected vertices should not be flagged"
        # Isolated vertex is not in any face, so should not be flagged
        assert not has_neg[3], "Isolated vertex should not be flagged"

    def test_compute_2d_areas_ignores_isolated(self, mesh_with_isolated_vertex):
        """Test that 2D area computation ignores isolated vertices."""
        vertices, faces = mesh_with_isolated_vertex
        uv = jnp.array(vertices[:, :2])
        faces_jax = jnp.array(faces)

        total_area, neg_area = compute_2d_areas(uv, faces_jax)

        # Single CCW triangle with vertices at (0,0), (1,0), (0.5, 1)
        # Area = 0.5 * |1 * 1 - 0 * 0.5| = 0.5
        assert np.isclose(
            float(total_area), 0.5, atol=0.01
        ), f"Expected area ~0.5 for single triangle, got {float(total_area)}"
        assert np.isclose(
            float(neg_area), 0.0
        ), f"Expected no negative area, got {float(neg_area)}"


def _grid_patch(n=8):
    """A planar n x n triangulated grid patch: (V,3) vertices, (F,3) faces."""
    xs, ys = np.meshgrid(np.arange(n), np.arange(n))
    verts = np.c_[xs.ravel(), ys.ravel(), np.zeros(n * n)].astype(float)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a = i * n + j
            b = i * n + j + 1
            c = (i + 1) * n + j
            d = (i + 1) * n + j + 1
            faces += [[a, b, c], [b, d, c]]
    return verts, np.array(faces, dtype=np.int64)


class TestPerfFidelityAdditions:
    """Performance + metric-fidelity additions: parallel k-ring kernel parity,
    distance-optimal output scale, orientation alignment, vectorized distortion."""

    def test_numba_kernel_matches_pure_python(self):
        """Non-angular k-ring distance kernel (numba heap) == pure-Python reference."""
        from autoflatten.distance import compute_kring_geodesic_distances

        verts, faces = _grid_patch(8)
        nb_n, nb_d = compute_kring_geodesic_distances(verts, faces, k=3, use_numba=True)
        py_n, py_d = compute_kring_geodesic_distances(
            verts, faces, k=3, use_numba=False
        )
        assert len(nb_n) == len(py_n) == len(verts)
        for i in range(len(verts)):
            a = dict(zip(np.asarray(nb_n[i]).tolist(), np.asarray(nb_d[i]).tolist()))
            b = dict(zip(np.asarray(py_n[i]).tolist(), np.asarray(py_d[i]).tolist()))
            assert set(a) == set(b)
            for key in a:
                assert a[key] == pytest.approx(b[key], abs=1e-9)

    def test_distance_optimal_scale_recovers_known_scale(self):
        """Optimal scale ~1 when the flat map is already isometric; larger when shrunk."""
        from autoflatten.distance import distance_optimal_scale

        verts, faces = _grid_patch(10)
        uv = verts[:, :2].copy()  # flat map isometric to the (planar) patch
        s = distance_optimal_scale(verts, faces, uv, n_sources=20, seed=0)
        assert s == pytest.approx(1.0, abs=0.05)
        # a flat map shrunk by half needs a larger scale to match the geodesics
        s_shrunk = distance_optimal_scale(verts, faces, uv * 0.5, n_sources=20, seed=0)
        assert s_shrunk > s

    def test_distance_optimal_scale_degenerate_returns_one(self):
        """Empty patch returns a safe 1.0 (no crash)."""
        from autoflatten.distance import distance_optimal_scale

        s = distance_optimal_scale(
            np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2))
        )
        assert s == 1.0

    def test_align_orientation_is_isometry(self):
        """Alignment is a pure rotation/reflection: recenters, preserves pairwise distances."""
        from autoflatten.mesh import align_to_freesurfer_orientation

        verts, faces = _grid_patch(8)
        rot = np.array([[0.6, -0.8], [0.8, 0.6]])
        uv = verts[:, :2] @ rot + np.array([3.0, -2.0])
        aligned = align_to_freesurfer_orientation(uv, verts, faces)
        assert np.allclose(aligned.mean(axis=0), 0.0, atol=1e-9)

        def pdist(x):
            d = x[:, None, :] - x[None, :, :]
            return np.sqrt((d**2).sum(-1))

        # orthogonal transform => all pairwise distances unchanged (no scale/shear)
        assert np.allclose(pdist(aligned), pdist(uv), atol=1e-6)

    def test_flip_count_invariant_to_alignment(self):
        """The minority-sign (flipped) triangle count is invariant under alignment --
        this is why run() measures the final flip count before the (possibly reflecting)
        alignment, so a flip-free map is never reported as fully flipped."""
        from autoflatten.mesh import align_to_freesurfer_orientation

        verts, faces = _grid_patch(6)
        uv = verts[:, :2].copy()
        aligned = align_to_freesurfer_orientation(uv, verts, faces)

        def signed_areas(x):
            a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
            return 0.5 * (
                (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
            )

        def minority(s):
            return int(min((s > 0).sum(), (s < 0).sum()))

        assert minority(signed_areas(uv)) == minority(signed_areas(aligned))

    def test_compute_kring_distortion_signed_and_optscale(self):
        """Vectorized distortion: magnitude, signed, and optimal-scale paths all run."""
        from autoflatten.viz import compute_kring_distortion

        verts, faces = _grid_patch(8)
        xy = verts[:, :2].copy()
        orig = np.arange(len(verts))
        vd, md = compute_kring_distortion(xy, verts, faces, orig, k=2, verbose=False)
        assert vd.shape == (len(verts),)
        assert md >= 0.0
        vds, _ = compute_kring_distortion(
            xy, verts, faces, orig, k=2, signed=True, verbose=False
        )
        assert vds.shape == (len(verts),)
        out = compute_kring_distortion(
            xy,
            verts,
            faces,
            orig,
            k=2,
            optimal_scale=True,
            return_opt_scale=True,
            verbose=False,
        )
        assert len(out) == 3
        assert out[2] > 0.0


# =============================================================================
# Flip-free (Tutte/LSCM) initialization
# =============================================================================


def _disk_mesh(n: int = 12):
    """A flat triangle-fan disk: center vertex + ``n`` boundary vertices on a circle."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rim = np.column_stack([np.cos(ang), np.sin(ang), np.zeros(n)])
    vertices = np.vstack([[0.0, 0.0, 0.0], rim])
    faces = np.array([[0, 1 + i, 1 + (i + 1) % n] for i in range(n)], dtype=np.int64)
    return vertices, faces


def _signed_areas(uv, faces):
    v0, v1, v2 = uv[faces[:, 0]], uv[faces[:, 1]], uv[faces[:, 2]]
    return 0.5 * (
        (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
        - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    )


class TestFlipfreeInit:
    """Tests for ``autoflatten.flatten.init.flipfree_init`` / ``scale_to_area``."""

    def test_tutte_init_is_flip_free(self):
        from autoflatten.backend.pyflatten.init import flipfree_init

        vertices, faces = _disk_mesh()
        uv = flipfree_init(vertices, faces, method="tutte")
        areas = _signed_areas(uv, faces)
        # All triangles share one orientation -> zero flips (Tutte guarantee).
        assert np.all(areas > 0) or np.all(areas < 0)

    def test_scale_to_area_matches_target(self):
        from autoflatten.mesh import scale_to_area

        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)  # area 1
        faces = np.array([[0, 1, 2], [0, 2, 3]])
        scaled = scale_to_area(uv, faces, target_area=9.0)
        assert np.abs(_signed_areas(scaled, faces)).sum() == pytest.approx(9.0)

    def test_unknown_method_raises(self):
        from autoflatten.backend.pyflatten.init import flipfree_init

        vertices, faces = _disk_mesh()
        with pytest.raises(ValueError, match="Unknown init method"):
            flipfree_init(vertices, faces, method="bogus")

    def test_no_boundary_loop_raises(self):
        """A closed mesh (no boundary loop) is not a disk and cannot be Tutte-mapped."""
        from autoflatten.backend.pyflatten.init import flipfree_init

        # Tetrahedron: a closed surface, so igl.boundary_loop returns empty.
        vertices = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64
        )
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)
        with pytest.raises(ValueError, match="No boundary loop"):
            flipfree_init(vertices, faces, method="tutte")


class TestSurfaceFlattenerInitialProjectionDispatch:
    """Tests for ``SurfaceFlattener.initial_projection`` dispatch on ``init_method``."""

    def _flattener_with_disk(self, init_method):
        from autoflatten.backend.pyflatten import (
            SurfaceFlattener,
            PyflattenConfig as FlattenConfig,
        )
        from autoflatten.backend.pyflatten.energy import compute_3d_surface_area

        config = FlattenConfig(verbose=False, init_method=init_method)
        flattener = SurfaceFlattener(config)
        vertices, faces = _disk_mesh()
        # Bypass load_data (which needs real patch/surface files on disk): the
        # dispatch under test only reads self.vertices/self.faces/self.orig_area.
        flattener.vertices = vertices
        flattener.faces = faces
        flattener.orig_area = compute_3d_surface_area(vertices, faces)
        return flattener

    def test_tutte_dispatch_is_flip_free(self):
        flattener = self._flattener_with_disk("tutte")
        uv = flattener.initial_projection()
        n_flipped = int(count_flipped_triangles(uv, flattener.faces))
        assert n_flipped == 0

    def test_freesurfer_dispatch_takes_legacy_path(self):
        flattener = self._flattener_with_disk("freesurfer")
        uv = flattener.initial_projection()
        # Legacy path applies config.initial_scale about the projection's centroid;
        # just check it runs and returns a (V, 2) array distinct from the flip-free path.
        assert uv.shape == (flattener.vertices.shape[0], 2)

    def test_unknown_init_method_raises(self):
        flattener = self._flattener_with_disk("tutte")
        flattener.config.init_method = "bogus"
        with pytest.raises(ValueError, match="Unknown init_method"):
            flattener.initial_projection()

    def test_raises_runtime_error_when_orig_area_missing(self):
        from autoflatten.backend.pyflatten import (
            SurfaceFlattener,
            PyflattenConfig as FlattenConfig,
        )

        config = FlattenConfig(verbose=False, init_method="tutte")
        flattener = SurfaceFlattener(config)
        vertices, faces = _disk_mesh()
        flattener.vertices = vertices
        flattener.faces = faces
        # orig_area left at its __init__ default of None (load_data not called).
        with pytest.raises(RuntimeError, match="load_data"):
            flattener.initial_projection()


class TestChunkedKRingParity:
    """Parity tests for chunked Numba k-ring kernels and padded outputs."""

    def test_get_rings_by_level_numba_chunk_parity(self):
        from autoflatten.distance import (
            _build_adj_csr,
            _get_rings_by_level_numba,
            get_rings_by_level,
        )

        verts, faces = _grid_patch(8)
        n_v = len(verts)
        k = 3
        adj_flat, adj_offsets = _build_adj_csr(faces, n_v)
        py_rings = get_rings_by_level(faces, n_v, k)

        for n_chunks in (1, 4):
            rings_flat, level_offsets = _get_rings_by_level_numba(
                adj_flat, adj_offsets, k, n_chunks
            )
            for v in range(n_v):
                for lvl in range(k):
                    got = np.sort(
                        rings_flat[level_offsets[v, lvl] : level_offsets[v, lvl + 1]]
                    )
                    np.testing.assert_array_equal(got, py_rings[v][lvl])

    def test_return_padded_matches_prepare_metric_data(self):
        from autoflatten.distance import (
            compute_kring_geodesic_distances,
            compute_kring_geodesic_distances_angular,
        )
        from autoflatten.backend.pyflatten.energy import prepare_metric_data

        verts, faces = _grid_patch(8)

        nb_list, d_list = compute_kring_geodesic_distances(
            verts, faces, k=3, use_numba=True
        )
        nb_pad, d_pad, m_pad, tot = compute_kring_geodesic_distances(
            verts, faces, k=3, use_numba=True, return_padded=True
        )
        exp_nb, exp_d, exp_m = prepare_metric_data(nb_list, d_list)
        assert tot == int(exp_m.sum())
        np.testing.assert_array_equal(m_pad, exp_m)
        np.testing.assert_array_equal(nb_pad[m_pad], exp_nb[exp_m])
        np.testing.assert_allclose(d_pad[m_pad], exp_d[exp_m], rtol=1e-12, atol=1e-12)

        ang_nb_list, ang_d_list = compute_kring_geodesic_distances_angular(
            verts, faces, k=3, n_samples_per_ring=6, use_numba=True
        )
        ang_nb_pad, ang_d_pad, ang_m_pad, ang_tot = (
            compute_kring_geodesic_distances_angular(
                verts,
                faces,
                k=3,
                n_samples_per_ring=6,
                use_numba=True,
                return_padded=True,
            )
        )
        exp_ang_nb, exp_ang_d, exp_ang_m = prepare_metric_data(ang_nb_list, ang_d_list)
        assert ang_tot == int(exp_ang_m.sum())
        np.testing.assert_array_equal(ang_m_pad, exp_ang_m)
        np.testing.assert_array_equal(ang_nb_pad[ang_m_pad], exp_ang_nb[exp_ang_m])
        np.testing.assert_allclose(
            ang_d_pad[ang_m_pad], exp_ang_d[exp_ang_m], rtol=1e-12, atol=1e-12
        )


class TestUndirectedMetricEdgesParity:
    """Parity tests for deduplicated undirected metric energy, grad, and %err."""

    def test_energy_grad_and_error_parity(self):
        import jax
        from autoflatten.backend.pyflatten.solver import _compute_distance_error_jit
        from autoflatten.backend.pyflatten.energy import (
            compute_metric_energy,
            prepare_undirected_metric_edges,
        )

        # Include a one-way pair (0->1), a symmetric pair (1<->2), a masked slot,
        # and a zero-target edge (3->4).
        neighbors = np.array(
            [
                [1, 3, 0],
                [2, 0, 0],
                [1, 0, 0],
                [4, 0, 0],
                [0, 0, 0],
            ],
            dtype=np.int32,
        )
        targets = np.array(
            [
                [1.2, 0.9, 0.0],
                [0.8, 0.0, 0.0],
                [0.8, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        mask = np.array(
            [
                [True, True, False],
                [True, False, False],
                [True, False, False],
                [True, False, False],
                [False, False, False],
            ],
            dtype=bool,
        )
        uv = jnp.array(
            [[0.0, 0.0], [1.0, 0.2], [1.9, 0.5], [0.4, 1.1], [0.9, 1.3]],
            dtype=jnp.float32,
        )

        eu, ev, et, ew, err_w, tot_err = prepare_undirected_metric_edges(
            neighbors, targets, mask
        )
        eu_j, ev_j = jnp.asarray(eu), jnp.asarray(ev)
        et_j, ew_j = jnp.asarray(et), jnp.asarray(ew)
        err_w_j = jnp.asarray(err_w)

        def undir_jd(u):
            diff = u[ev_j] - u[eu_j]
            dists = jnp.sqrt(jnp.sum(diff * diff, axis=1) + 1e-12)
            return jnp.sum(ew_j * (dists - et_j) ** 2)

        nbr_j, tgt_j, msk_j = (
            jnp.asarray(neighbors),
            jnp.asarray(targets),
            jnp.asarray(mask),
        )
        e_pad, g_pad = jax.value_and_grad(compute_metric_energy)(
            uv, nbr_j, tgt_j, msk_j
        )
        e_und, g_und = jax.value_and_grad(undir_jd)(uv)

        assert float(e_und) == pytest.approx(float(e_pad), rel=1e-6, abs=1e-6)
        np.testing.assert_allclose(g_und, g_pad, rtol=1e-6, atol=1e-6)

        diff = uv[ev_j] - uv[eu_j]
        dists = jnp.sqrt(jnp.sum(diff * diff, axis=1))
        pct_und = 100.0 * float(jnp.sum(err_w_j * jnp.abs(dists - et_j))) / tot_err
        pct_pad = float(_compute_distance_error_jit(uv, nbr_j, tgt_j, msk_j))
        assert pct_und == pytest.approx(pct_pad, rel=1e-5, abs=1e-5)

    def test_empty_mask_returns_empty_edges(self):
        from autoflatten.backend.pyflatten.energy import prepare_undirected_metric_edges

        neighbors = np.zeros((4, 2), dtype=np.int32)
        targets = np.zeros((4, 2), dtype=np.float32)
        mask = np.zeros((4, 2), dtype=bool)
        eu, ev, et, ew, err_w, tot_err = prepare_undirected_metric_edges(
            neighbors, targets, mask
        )
        assert len(eu) == len(ev) == len(et) == len(ew) == len(err_w) == 0
        assert tot_err == 0.0


class TestCompactGradientSmoothingParity:
    """Parity tests for compact-adjacency gradient smoothing with overflow."""

    def test_compact_matches_padded_across_iters(self):
        from autoflatten.backend.pyflatten.energy import (
            prepare_compact_smoothing_data,
            prepare_smoothing_data,
            smooth_gradient,
            smooth_gradient_compact,
        )

        verts, faces = _grid_patch(8)
        n_v = len(verts)
        s_nb, s_msk, s_cnt = prepare_smoothing_data(faces, n_v)
        # Force cap_degree=3 so degree-6 interior grid vertices spill into overflow
        bn, bm, od, on, cnt = prepare_compact_smoothing_data(faces, n_v, cap_degree=3)
        assert len(od) > 0

        rng = np.random.default_rng(42)
        grad = jnp.asarray(rng.standard_normal((n_v, 2)), dtype=jnp.float32)
        s_nb_j, s_msk_j, s_cnt_j = (
            jnp.asarray(s_nb),
            jnp.asarray(s_msk),
            jnp.asarray(s_cnt),
        )
        bn_j, bm_j, od_j, on_j, cnt_j = (
            jnp.asarray(bn),
            jnp.asarray(bm),
            jnp.asarray(od),
            jnp.asarray(on),
            jnp.asarray(cnt),
        )

        for n_iters in (0, 1, 4, 16):
            ref = smooth_gradient(grad, s_nb_j, s_msk_j, s_cnt_j, n_iters)
            got = smooth_gradient_compact(
                grad, bn_j, bm_j, od_j, on_j, cnt_j, jnp.int32(n_iters)
            )
            np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-6)


class TestOptimalScaleGridParity:
    """Parity tests for exact O(N) _optimal_scale_grid & distance_optimal_scale."""

    def test_optimal_scale_grid_matches_bruteforce(self):
        from autoflatten.distance import _optimal_scale_grid

        rng = np.random.default_rng(123)
        scales = np.linspace(0.85, 1.20, 71)
        for target_scale in (0.7, 0.92, 1.06, 1.35):
            dg = rng.uniform(0.5, 50.0, size=5000)
            d2 = (dg / target_scale) * rng.uniform(0.92, 1.08, size=5000)
            errs = np.array([np.mean(np.abs(s * d2 - dg) / dg) for s in scales])
            expected = float(scales[int(np.argmin(errs))])
            got = _optimal_scale_grid(d2, dg, scales=scales)
            assert got == pytest.approx(expected, abs=1e-12)

    def test_distance_optimal_scale_matches_bruteforce_and_shrink_ratio(self):
        import igl
        from autoflatten.distance import distance_optimal_scale

        verts, faces = _disk_mesh(24)
        uv = verts[:, :2].copy()
        s_orig = distance_optimal_scale(verts, faces, uv, n_sources=25, seed=0)
        s_shrunk = distance_optimal_scale(verts, faces, uv / 1.06, n_sources=25, seed=0)
        assert s_shrunk / s_orig == pytest.approx(1.06, abs=0.01)

        # Verify exact match against explicit 71-scale brute-force evaluation (with radius)
        v_grid, f_grid = _grid_patch(10)
        uv_grid = v_grid[:, :2] / 1.06
        data = igl.HeatGeodesicsData()
        igl.heat_geodesics_precompute(v_grid, f_grid, data)
        rng = np.random.default_rng(0)
        srcs = np.sort(rng.choice(len(v_grid), size=15, replace=False))
        d2_list, dg_list = [], []
        for s in srcs:
            geo = igl.heat_geodesics_solve(data, np.array([s], dtype=np.int64))
            m = (geo > 1e-6) & (geo <= 5.0)
            d2_list.append(
                np.hypot(uv_grid[m, 0] - uv_grid[s, 0], uv_grid[m, 1] - uv_grid[s, 1])
            )
            dg_list.append(geo[m])
        d2_all = np.concatenate(d2_list)
        dg_all = np.concatenate(dg_list)
        scales = np.linspace(0.85, 1.20, 71)
        errs = np.array(
            [np.mean(np.abs(sc * d2_all - dg_all) / dg_all) for sc in scales]
        )
        expected = float(scales[int(np.argmin(errs))])
        got = distance_optimal_scale(
            v_grid, f_grid, uv_grid, n_sources=15, seed=0, radius=5.0
        )
        assert got == pytest.approx(expected, abs=1e-12)


class TestVectorizedPatchIO:
    """Round-trip and edge-case tests for vectorized read_patch/write_patch."""

    def test_roundtrip_mixed_border_none_list_empty_and_uint32(self, tmp_path):
        from autoflatten.io import read_patch, write_patch

        verts_np = np.array(
            [
                [1.5, -2.25, 0.0],
                [3.0, 4.5, -1.25],
                [0.125, 0.25, 0.5],
                [-5.0, 6.0, 7.5],
            ],
            dtype=np.float64,
        )
        orig_idx = np.array([0, 12, 500, 147777], dtype=np.int32)
        is_border = np.array([True, False, True, False], dtype=bool)

        p1 = tmp_path / "mixed.patch.3d"
        write_patch(str(p1), verts_np, orig_idx, is_border)
        rv, ri, rb = read_patch(str(p1))
        np.testing.assert_allclose(rv, verts_np, atol=1e-6)
        np.testing.assert_array_equal(ri, orig_idx)
        np.testing.assert_array_equal(rb, is_border)

        # is_border=None and Python list vertices
        p2 = tmp_path / "list_none.patch.3d"
        write_patch(str(p2), verts_np.tolist(), orig_idx, None)
        rv2, ri2, rb2 = read_patch(str(p2))
        np.testing.assert_allclose(rv2, verts_np, atol=1e-6)
        np.testing.assert_array_equal(ri2, orig_idx)
        assert not np.any(rb2)

        # Empty patch
        p3 = tmp_path / "empty.patch.3d"
        write_patch(
            str(p3),
            np.zeros((0, 3), dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=bool),
        )
        rv3, ri3, rb3 = read_patch(str(p3))
        assert rv3.shape == (0, 3)
        assert ri3.shape == (0,)
        assert rb3.shape == (0,)

        # uint32 original_indices with border vertices must not underflow
        p4 = tmp_path / "uint32.patch.3d"
        write_patch(str(p4), verts_np, orig_idx.astype(np.uint32), is_border)
        rv4, ri4, rb4 = read_patch(str(p4))
        np.testing.assert_allclose(rv4, verts_np, atol=1e-6)
        np.testing.assert_array_equal(ri4, orig_idx)
        np.testing.assert_array_equal(rb4, is_border)


class TestFusedOptimizerAndSurfaceFlattenerEndToEnd:
    """Coverage & parity tests for fused optimizer loops, E2E SurfaceFlattener, and fallbacks."""

    def test_return_padded_pure_python_fallback(self):
        from autoflatten.distance import (
            compute_kring_geodesic_distances,
            compute_kring_geodesic_distances_angular,
        )
        from autoflatten.backend.pyflatten.energy import prepare_metric_data

        verts, faces = _grid_patch(5)

        nb_list, d_list = compute_kring_geodesic_distances(
            verts, faces, k=2, use_numba=False
        )
        nb_pad, d_pad, m_pad, tot = compute_kring_geodesic_distances(
            verts, faces, k=2, use_numba=False, return_padded=True
        )
        exp_nb, exp_d, exp_m = prepare_metric_data(nb_list, d_list)
        assert tot == int(exp_m.sum())
        np.testing.assert_array_equal(m_pad, exp_m)
        np.testing.assert_array_equal(nb_pad[m_pad], exp_nb[exp_m])
        np.testing.assert_allclose(d_pad[m_pad], exp_d[exp_m], rtol=1e-12, atol=1e-12)

        ang_nb_list, ang_d_list = compute_kring_geodesic_distances_angular(
            verts, faces, k=2, n_samples_per_ring=4, use_numba=False
        )
        ang_nb_pad, ang_d_pad, ang_m_pad, ang_tot = (
            compute_kring_geodesic_distances_angular(
                verts,
                faces,
                k=2,
                n_samples_per_ring=4,
                use_numba=False,
                return_padded=True,
            )
        )
        exp_ang_nb, exp_ang_d, exp_ang_m = prepare_metric_data(ang_nb_list, ang_d_list)
        assert ang_tot == int(exp_ang_m.sum())
        np.testing.assert_array_equal(ang_m_pad, exp_ang_m)
        np.testing.assert_array_equal(ang_nb_pad[ang_m_pad], exp_ang_nb[exp_ang_m])
        np.testing.assert_allclose(
            ang_d_pad[ang_m_pad], exp_ang_d[exp_ang_m], rtol=1e-12, atol=1e-12
        )

    def test_empty_faces_guards(self):
        from autoflatten.backend.pyflatten.energy import (
            prepare_compact_smoothing_data,
            prepare_smoothing_data,
        )

        empty_faces = np.zeros((0, 3), dtype=np.int64)
        n_loops, loops = count_boundary_loops(empty_faces)
        assert n_loops == 0
        assert loops == []

        sn, sm, sc = prepare_smoothing_data(empty_faces, 4)
        assert sn.shape == (4, 0)
        assert sm.shape == (4, 0)
        np.testing.assert_array_equal(sc, np.ones(4, dtype=np.int64))

        bn, bm, od, on, cc = prepare_compact_smoothing_data(empty_faces, 4)
        assert bn.shape == (4, 0)
        assert bm.shape == (4, 0)
        assert len(od) == len(on) == 0
        np.testing.assert_array_equal(cc, np.ones(4, dtype=np.float32))

    def _prepare_grid_opt_inputs(self, n=5):
        from autoflatten.distance import (
            compute_kring_geodesic_distances_angular,
        )
        from autoflatten.backend.pyflatten.energy import prepare_smoothing_data

        verts, faces = _grid_patch(n)
        nb, tgt, msk, tot = compute_kring_geodesic_distances_angular(
            verts, faces, k=2, n_samples_per_ring=4, return_padded=True
        )
        s_nb, s_msk, s_cnt = prepare_smoothing_data(faces, len(verts))
        return (
            verts,
            faces,
            jnp.asarray(nb),
            jnp.asarray(tgt.astype(np.float32)),
            jnp.asarray(msk),
            jnp.asarray(faces),
            jnp.asarray(s_nb),
            jnp.asarray(s_msk),
            jnp.asarray(s_cnt),
            tot / len(verts),
        )

    def test_run_smoothed_optimization_single_vs_multi_step_parity(self):
        from autoflatten.backend.pyflatten.solver import run_smoothed_optimization

        (
            verts,
            faces,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            avg_nbrs,
        ) = self._prepare_grid_opt_inputs(5)
        uv_init = verts[:, :2].astype(np.float32) * 0.9

        uv_step = run_smoothed_optimization(
            uv_init,
            lambda_d=1.0,
            lambda_a=1.0,
            smoothing_schedule=[4, 0],
            neighbors_jax=nb_j,
            targets_jax=tgt_j,
            mask_jax=msk_j,
            faces_jax=faces_j,
            smooth_neighbors_jax=snb_j,
            smooth_mask_jax=smsk_j,
            smooth_counts_jax=scnt_j,
            avg_nbrs=avg_nbrs,
            iters_per_level=4,
            print_every=1,
            verbose=True,
            n_coarse_steps=5,
        )
        uv_multi_quiet = run_smoothed_optimization(
            uv_init,
            lambda_d=1.0,
            lambda_a=1.0,
            smoothing_schedule=[4, 0],
            neighbors_jax=nb_j,
            targets_jax=tgt_j,
            mask_jax=msk_j,
            faces_jax=faces_j,
            smooth_neighbors_jax=snb_j,
            smooth_mask_jax=smsk_j,
            smooth_counts_jax=scnt_j,
            avg_nbrs=avg_nbrs,
            iters_per_level=4,
            print_every=10,
            verbose=False,
            n_coarse_steps=5,
        )
        uv_multi_verbose = run_smoothed_optimization(
            uv_init,
            lambda_d=1.0,
            lambda_a=1.0,
            smoothing_schedule=[4, 0],
            neighbors_jax=nb_j,
            targets_jax=tgt_j,
            mask_jax=msk_j,
            faces_jax=faces_j,
            smooth_neighbors_jax=snb_j,
            smooth_mask_jax=smsk_j,
            smooth_counts_jax=scnt_j,
            avg_nbrs=avg_nbrs,
            iters_per_level=4,
            print_every=2,
            verbose=True,
            n_coarse_steps=5,
        )

        uv_multi_zero_print = run_smoothed_optimization(
            uv_init,
            lambda_d=1.0,
            lambda_a=1.0,
            smoothing_schedule=[4, 0],
            neighbors_jax=nb_j,
            targets_jax=tgt_j,
            mask_jax=msk_j,
            faces_jax=faces_j,
            smooth_neighbors_jax=snb_j,
            smooth_mask_jax=smsk_j,
            smooth_counts_jax=scnt_j,
            avg_nbrs=avg_nbrs,
            iters_per_level=4,
            print_every=0,
            verbose=True,
            n_coarse_steps=5,
        )

        assert np.all(np.isfinite(uv_step))
        np.testing.assert_allclose(uv_multi_quiet, uv_step, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(uv_multi_verbose, uv_step, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(uv_multi_zero_print, uv_step, rtol=1e-5, atol=1e-5)

    def test_remove_negative_area_single_vs_multi_step_parity(self):
        from autoflatten.backend.pyflatten.solver import (
            make_energy_functions,
            remove_negative_area,
        )

        (
            verts,
            faces,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            avg_nbrs,
        ) = self._prepare_grid_opt_inputs(5)

        # Swap two interior vertices so multiple triangles start flipped
        uv_flipped = verts[:, :2].astype(np.float32).copy()
        uv_flipped[[6, 7]] = uv_flipped[[7, 6]]

        compute_energies_fn, grad_jd_fn, grad_ja_fn = make_energy_functions(
            nb_j, tgt_j, msk_j, faces_j
        )
        nar_cfg = NegativeAreaRemovalConfig(
            enabled=True,
            base_averages=4,
            min_area_pct=0.5,
            l_nlarea=1.0,
            l_dist_ratios=[1e-4, 1e-2],
            iters_per_level=3,
            base_tol=0.5,
        )

        uv_step = remove_negative_area(
            uv_flipped,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            compute_energies_fn,
            grad_jd_fn,
            grad_ja_fn,
            avg_nbrs,
            nar_cfg,
            n_coarse_steps=5,
            print_every=1,
            verbose=True,
        )
        uv_multi_quiet = remove_negative_area(
            uv_flipped,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            compute_energies_fn,
            grad_jd_fn,
            grad_ja_fn,
            avg_nbrs,
            nar_cfg,
            n_coarse_steps=5,
            print_every=10,
            verbose=False,
        )
        uv_multi_verbose = remove_negative_area(
            uv_flipped,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            compute_energies_fn,
            grad_jd_fn,
            grad_ja_fn,
            avg_nbrs,
            nar_cfg,
            n_coarse_steps=5,
            print_every=2,
            verbose=True,
        )
        uv_scaled = remove_negative_area(
            uv_flipped,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            compute_energies_fn,
            grad_jd_fn,
            grad_ja_fn,
            avg_nbrs,
            nar_cfg,
            n_coarse_steps=5,
            print_every=2,
            verbose=False,
            orig_area=16.0,
        )

        uv_zero_print = remove_negative_area(
            uv_flipped,
            nb_j,
            tgt_j,
            msk_j,
            faces_j,
            snb_j,
            smsk_j,
            scnt_j,
            compute_energies_fn,
            grad_jd_fn,
            grad_ja_fn,
            avg_nbrs,
            nar_cfg,
            n_coarse_steps=5,
            print_every=0,
            verbose=True,
        )

        assert int(count_flipped_triangles(jnp.asarray(uv_step), faces_j)) < int(
            count_flipped_triangles(jnp.asarray(uv_flipped), faces_j)
        )
        np.testing.assert_allclose(uv_multi_quiet, uv_step, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(uv_multi_verbose, uv_step, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(uv_zero_print, uv_step, rtol=1e-5, atol=1e-5)
        assert np.all(np.isfinite(uv_scaled))

    def test_surface_flattener_end_to_end_pipeline(self, tmp_path):
        import nibabel as nib
        from autoflatten.backend.pyflatten import (
            PyflattenConfig as FlattenConfig,
            SurfaceFlattener,
        )
        from autoflatten.io import create_patch_file, read_patch

        verts, faces = _grid_patch(6)
        surf_path = tmp_path / "lh.fiducial"
        patch_path = tmp_path / "lh.autoflatten.patch.3d"
        out_path = tmp_path / "lh.flat.patch.3d"
        cache_path = tmp_path / "kring_cache.npz"

        nib.freesurfer.write_geometry(str(surf_path), verts, faces.astype(np.int32))
        create_patch_file(str(patch_path), verts, faces, {"mwall": [0]})

        cfg = FlattenConfig(verbose=True, print_every=2)
        cfg.kring.k_ring = 2
        cfg.kring.n_neighbors_per_ring = None
        cfg.line_search.n_coarse_steps = 5
        cfg.phases = [
            PhaseConfig(
                name="epoch_1",
                l_nlarea=1.0,
                l_dist=0.5,
                smoothing_schedule=[4, 0],
                iters_per_level=3,
            )
        ]
        cfg.final_negative_area_removal.base_averages = 2
        cfg.final_negative_area_removal.l_dist_ratios = [1e-2]
        cfg.final_negative_area_removal.iters_per_level = 2
        cfg.spring_smoothing.n_iterations = 2
        cfg.distance_optimal_scale.n_sources = 5

        # Exercise n_neighbors_per_ring=None + cache save/reload path
        fl_all = SurfaceFlattener(cfg)
        fl_all.load_data(str(patch_path), str(surf_path))
        fl_all.compute_kring_distances(cache_path=str(cache_path))
        assert cache_path.exists()
        fl_all.compute_kring_distances(cache_path=str(cache_path))

        # Run full pipeline with angular sampling
        cfg.kring.n_neighbors_per_ring = 4
        cfg.verbose = False
        fl = SurfaceFlattener(cfg)
        fl.load_data(str(patch_path), str(surf_path))
        fl.compute_kring_distances()
        fl.prepare_optimization()
        uv = fl.run()
        fl.save_result(uv, str(out_path))

        assert uv.shape == (35, 2)
        assert np.all(np.isfinite(uv))
        out_v, out_idx, out_border = read_patch(str(out_path))
        assert len(out_idx) == 35
        assert out_v.shape == (35, 3)
        assert np.any(out_border)


class TestCoarseToFine:
    """Tests for coarse-to-fine configuration, prolongation, and fallback."""

    def test_config_roundtrip_and_presets(self):
        cfg_d = PyflattenC2FConfig.from_preset("default", verbose=False)
        assert cfg_d.coarse.target_faces == 16000
        assert cfg_d.kring.n_neighbors_per_ring == 12
        assert cfg_d.line_search.n_coarse_steps == 15
        assert cfg_d.distance_optimal_scale.n_sources == 200
        assert cfg_d.final_negative_area_removal.min_area_pct == 0.0
        assert cfg_d.final_negative_area_removal.base_averages == 16
        assert cfg_d.final_negative_area_removal.l_dist_ratios == [
            1e-5,
            1e-3,
            1e-2,
            1e-1,
        ]
        assert [p.name for p in cfg_d.phases] == ["epoch_2", "epoch_3"]

        cfg_f = PyflattenC2FConfig.from_preset("fast", verbose=False)
        assert cfg_f.kring.n_neighbors_per_ring == 6
        assert cfg_f.line_search.n_coarse_steps == 7
        assert cfg_f.distance_optimal_scale.n_sources == 80
        assert cfg_f.final_negative_area_removal.min_area_pct == 0.0
        assert cfg_f.final_negative_area_removal.base_averages == 16
        assert cfg_f.final_negative_area_removal.l_dist_ratios == [
            1e-5,
            1e-3,
            1e-2,
            1e-1,
        ]
        assert [p.name for p in cfg_f.phases] == ["epoch_3"]

        cfg_ov = PyflattenC2FConfig.from_preset(
            "default",
            kring=KRingConfig(k_ring=5, n_neighbors_per_ring=8),
            verbose=False,
        )
        assert cfg_ov.kring.k_ring == 5
        assert cfg_ov.kring.n_neighbors_per_ring == 8

        reloaded = PyflattenC2FConfig.from_json(cfg_d.to_json())
        assert reloaded.coarse == cfg_d.coarse
        assert reloaded.distance_optimal_scale == cfg_d.distance_optimal_scale

        old_dict = cfg_d.to_dict()
        del old_dict["coarse"]
        old_dict["distance_optimal_scale"] = None
        old_dict["print_every"] = None
        legacy = PyflattenC2FConfig.from_dict(old_dict)
        assert legacy.distance_optimal_scale.enabled is True
        assert legacy.print_every == 100

    def test_coarse_to_fine_init_small_mesh_fallback_and_full_path(self):
        # Small mesh falls back cleanly to flipfree_init
        verts_s, faces_s = _grid_patch(6)
        area_s = compute_3d_surface_area(verts_s, faces_s)
        c2f_small = CoarseToFineConfig(target_faces=100)
        uv_s, used_s = coarse_to_fine_init(verts_s, verts_s, faces_s, area_s, c2f_small)
        assert used_s is False
        assert uv_s.shape == (len(verts_s), 2)
        assert np.all(np.isfinite(uv_s))

        # Larger grid (> 1.5 * target_faces) exercises decimation + prolongation
        verts_l, faces_l = _grid_patch(15)
        area_l = compute_3d_surface_area(verts_l, faces_l)
        c2f_run = CoarseToFineConfig(
            target_faces=100,
            coarse_k_ring=2,
            coarse_n_neighbors_per_ring=4,
            coarse_n_coarse_steps=5,
            coarse_max_smooth=4,
            coarse_iters_per_level=5,
            prolongation_jacobi_iters=10,
        )
        uv_l, used_l = coarse_to_fine_init(verts_l, verts_l, faces_l, area_l, c2f_run)
        assert used_l is True
        assert uv_l.shape == (len(verts_l), 2)
        assert np.all(np.isfinite(uv_l))
        # Ensure positive CCW winding guard worked
        v0 = uv_l[faces_l[:, 0]]
        v1 = uv_l[faces_l[:, 1]]
        v2 = uv_l[faces_l[:, 2]]
        signed = 0.5 * (
            (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1])
            - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
        )
        assert float(np.median(signed)) > 0.0

    def test_prolongation_and_distance_scale_edge_cases(self):
        # prolongate_intrinsic_numba handles disconnected vertex & n_jacobi<=4
        adj_flat = np.array([1, 0], dtype=np.int32)
        adj_offsets = np.array([0, 1, 2, 2], dtype=np.int32)
        uv = prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            np.array([0, -1, 99, 0], dtype=np.int64),
            np.array([[2.0, 4.0], [0.0, 0.0], [0.0, 0.0], [9.0, 9.0]]),
            n_fine=3,
            n_jacobi=2,
        )
        assert uv.shape == (3, 2)
        assert np.all(np.isfinite(uv))
        # Disconnected vertex 2 receives valid anchor mean rather than (0, 0)
        np.testing.assert_allclose(uv[2], [2.0, 4.0])
        assert prolongate_intrinsic_numba(
            adj_flat,
            adj_offsets,
            np.array([0], dtype=np.int64),
            np.array([[1.0, 1.0]]),
            n_fine=0,
            n_jacobi=0,
        ).shape == (0, 2)

        # scale_to_area ignores NaN target area cleanly
        verts_s, faces_s = _grid_patch(4)
        uv_raw = verts_s[:, :2].copy()
        np.testing.assert_allclose(scale_to_area(uv_raw, faces_s, float("nan")), uv_raw)

        # distance_optimal_scale guards degenerate meshes (<2 verts or empty faces)
        from autoflatten.distance import distance_optimal_scale

        assert (
            distance_optimal_scale(
                np.zeros((1, 3)), np.empty((0, 3), dtype=np.int64), np.zeros((1, 2))
            )
            == 1.0
        )

    def test_surface_flattener_coarse_to_fine_fallback_preserves_disabled_phases(self):
        import nibabel as nib
        from autoflatten.backend.pyflatten import SurfaceFlattener
        from autoflatten.io import create_patch_file

        verts, faces = _grid_patch(6)
        with tempfile.TemporaryDirectory() as td:
            surf_path = os.path.join(td, "lh.fiducial")
            patch_path = os.path.join(td, "lh.autoflatten.patch.3d")
            nib.freesurfer.write_geometry(surf_path, verts, faces.astype(np.int32))
            create_patch_file(patch_path, verts, faces, {"mwall": [0]})

            cfg = PyflattenC2FConfig.from_preset(
                "default", verbose=True, print_every=None
            )
            cfg.coarse.target_faces = 1000  # triggers small-mesh fallback
            cfg.phases[0].enabled = False  # disable epoch_2
            cfg.final_negative_area_removal.enabled = False
            cfg.spring_smoothing.enabled = False
            cfg.distance_optimal_scale.enabled = False

            fl = SurfaceFlattener(cfg)
            fl.load_data(patch_path, surf_path)
            fl.compute_kring_distances()
            fl.prepare_optimization()

            # Short-circuit _default_phases iters to keep unit test fast
            import unittest.mock as mock

            with (
                pytest.warns(RuntimeWarning, match="fell back"),
                mock.patch(
                    "autoflatten.backend.pyflatten_c2f.solver._default_phases"
                ) as dp,
            ):
                dp.return_value = [
                    PhaseConfig("epoch_1", 1.0, 0.1, [1024, 0], iters_per_level=2),
                    PhaseConfig("epoch_2", 1.0, 1.0, [1024, 0], iters_per_level=2),
                    PhaseConfig("epoch_3", 0.1, 1.0, [1024, 0], iters_per_level=2),
                ]
                uv = run_c2f_flattener(fl, cfg)
                # epoch_2 must remain disabled despite fallback replacing phases
                assert dp.return_value[1].enabled is False
                assert dp.return_value[0].enabled is True
                assert uv.shape == (len(fl.vertices), 2)


class TestHotspotSuppressionAdditions:
    """Tests for topological boundary-degree balance and one-sided stretch stiffening."""

    def test_config_defaults_and_roundtrip(self):
        cfg = FlattenConfig()
        assert cfg.boundary_degree_balance is True
        assert cfg.metric_length_power == 0.0
        assert cfg.stretch_stiffening == 4.0

        cfg_c2f = PyflattenC2FConfig.from_preset("default")
        assert cfg_c2f.boundary_degree_balance is True
        assert cfg_c2f.metric_length_power == 0.0
        assert cfg_c2f.stretch_stiffening == 4.0

        custom = FlattenConfig(
            boundary_degree_balance=False,
            metric_length_power=1.75,
            stretch_stiffening=1.5,
        )
        d = custom.to_dict()
        assert d["boundary_degree_balance"] is False
        assert d["metric_length_power"] == 1.75
        assert d["stretch_stiffening"] == 1.5

        reloaded = FlattenConfig.from_json(custom.to_json())
        assert reloaded.boundary_degree_balance is False
        assert reloaded.metric_length_power == pytest.approx(1.75)
        assert reloaded.stretch_stiffening == pytest.approx(1.5)

        # Legacy dicts without the new keys should load with shipped defaults
        legacy = FlattenConfig.from_dict({})
        assert legacy.boundary_degree_balance is True
        assert legacy.metric_length_power == 0.0
        assert legacy.stretch_stiffening == 4.0

    def test_prepare_undirected_edges_degree_balance_and_length_power(self):
        from autoflatten.distance import compute_kring_geodesic_distances
        from autoflatten.backend.pyflatten.energy import (
            prepare_metric_data,
            prepare_undirected_metric_edges,
        )

        # Build a 5x5 grid so corner/border vertices have fewer 2-ring neighbors than center
        verts, faces = _grid_patch(5)
        k_rings, target_dists = compute_kring_geodesic_distances(
            verts, faces, k=2, use_numba=False
        )
        neighbors, targets, mask = prepare_metric_data(k_rings, target_dists)

        eu0, ev0, et0, ew0, err_w0, tot0 = prepare_undirected_metric_edges(
            neighbors, targets, mask, boundary_degree_balance=False
        )
        eu1, ev1, et1, ew1, err_w1, tot1 = prepare_undirected_metric_edges(
            neighbors, targets, mask, boundary_degree_balance=True
        )
        np.testing.assert_array_equal(eu0, eu1)
        np.testing.assert_array_equal(ev0, ev1)
        # Mean weight and %err denominator/weights are preserved identically
        assert float(np.mean(ew1)) == pytest.approx(float(np.mean(ew0)), rel=1e-5)
        np.testing.assert_array_equal(err_w0, err_w1)
        assert tot1 == pytest.approx(tot0)

        # Corner vertex 0 (under-constrained) receives a relative incident boost vs interior vertex 12
        inc0_raw = float(ew0[(eu0 == 0) | (ev0 == 0)].sum())
        inc12_raw = float(ew0[(eu0 == 12) | (ev0 == 12)].sum())
        inc0_bal = float(ew1[(eu1 == 0) | (ev1 == 0)].sum())
        inc12_bal = float(ew1[(eu1 == 12) | (ev1 == 12)].sum())
        assert (inc0_bal / inc12_bal) > (inc0_raw / inc12_raw)

        # Length power > 0 boosts shorter 1-ring edges relative to longer 2-ring edges
        _, _, et_lp, ew_lp, _, _ = prepare_undirected_metric_edges(
            neighbors,
            targets,
            mask,
            boundary_degree_balance=False,
            metric_length_power=1.5,
        )
        assert float(np.mean(ew_lp)) == pytest.approx(float(np.mean(ew0)), rel=1e-5)
        short_mask = et_lp < np.median(et_lp)
        long_mask = et_lp > np.median(et_lp)
        assert float(np.mean(ew_lp[short_mask] / ew0[short_mask])) > float(
            np.mean(ew_lp[long_mask] / ew0[long_mask])
        )

    def test_one_sided_stretch_stiffening_energy_grad_and_step_parity(self):
        import jax
        from autoflatten.backend.pyflatten.solver import run_smoothed_optimization
        from autoflatten.distance import compute_kring_geodesic_distances
        from autoflatten.backend.pyflatten.energy import (
            compute_undirected_metric_energy,
            prepare_metric_data,
            prepare_undirected_metric_edges,
        )

        verts, faces = _grid_patch(4)
        k_rings, target_dists = compute_kring_geodesic_distances(
            verts, faces, k=1, use_numba=False
        )
        neighbors, targets, mask = prepare_metric_data(k_rings, target_dists)
        eu, ev, et, ew, err_w, tot_err = prepare_undirected_metric_edges(
            neighbors, targets, mask, boundary_degree_balance=True
        )
        eu_j, ev_j = jnp.asarray(eu), jnp.asarray(ev)
        et_j, ew_j = jnp.asarray(et), jnp.asarray(ew)

        # Pure compression (uv shrunk to 0.5x target lengths): b=4.0 equals b=0.0
        uv_comp = jnp.asarray(verts[:, :2] * 0.5, dtype=jnp.float32)
        e_c0, g_c0 = jax.value_and_grad(compute_undirected_metric_energy)(
            uv_comp, eu_j, ev_j, et_j, ew_j, 0.0
        )
        e_c4, g_c4 = jax.value_and_grad(compute_undirected_metric_energy)(
            uv_comp, eu_j, ev_j, et_j, ew_j, 4.0
        )
        assert float(e_c4) == pytest.approx(float(e_c0), rel=1e-6)
        np.testing.assert_allclose(g_c4, g_c0, rtol=1e-6, atol=1e-6)

        # Positive stretch (uv expanded to 1.8x): b=4.0 strictly increases energy and gradient norm
        uv_str = jnp.asarray(verts[:, :2] * 1.8, dtype=jnp.float32)
        e_s0, g_s0 = jax.value_and_grad(compute_undirected_metric_energy)(
            uv_str, eu_j, ev_j, et_j, ew_j, 0.0
        )
        e_s4, g_s4 = jax.value_and_grad(compute_undirected_metric_energy)(
            uv_str, eu_j, ev_j, et_j, ew_j, 4.0
        )
        assert float(e_s4) > float(e_s0) * 1.5
        assert float(jnp.linalg.norm(g_s4)) > float(jnp.linalg.norm(g_s0)) * 1.5

        # Single-step vs multi-step parity inside _FusedOptimizerBundle with b=4.0 + TopDeg
        from autoflatten.backend.pyflatten.solver import _FusedOptimizerBundle
        from autoflatten.backend.pyflatten.energy import (
            prepare_compact_smoothing_data,
            prepare_smoothing_data,
        )

        snb, smsk, scnt = prepare_smoothing_data(faces, len(verts))
        csmooth = tuple(
            jnp.asarray(x)
            for x in prepare_compact_smoothing_data(faces, len(verts), cap_degree=8)
        )
        undir = (eu_j, ev_j, et_j, ew_j, jnp.asarray(err_w), float(tot_err))
        avg_nbrs = float(mask.sum()) / len(verts)

        b1 = _FusedOptimizerBundle(
            jnp.asarray(neighbors),
            jnp.asarray(targets, dtype=jnp.float32),
            jnp.asarray(mask),
            jnp.asarray(faces),
            avg_nbrs=avg_nbrs,
            undirected_edges=undir,
            compact_smooth=csmooth,
            stretch_stiffening=4.0,
        )
        b2 = _FusedOptimizerBundle(
            jnp.asarray(neighbors),
            jnp.asarray(targets, dtype=jnp.float32),
            jnp.asarray(mask),
            jnp.asarray(faces),
            avg_nbrs=avg_nbrs,
            undirected_edges=undir,
            compact_smooth=csmooth,
            stretch_stiffening=4.0,
        )
        uv_step = run_smoothed_optimization(
            np.asarray(uv_str),
            lambda_d=1.0,
            lambda_a=0.1,
            smoothing_schedule=[2, 0],
            neighbors_jax=jnp.asarray(neighbors),
            targets_jax=jnp.asarray(targets, dtype=jnp.float32),
            mask_jax=jnp.asarray(mask),
            faces_jax=jnp.asarray(faces),
            smooth_neighbors_jax=jnp.asarray(snb),
            smooth_mask_jax=jnp.asarray(smsk),
            smooth_counts_jax=jnp.asarray(scnt, dtype=jnp.float32),
            avg_nbrs=avg_nbrs,
            iters_per_level=3,
            print_every=1,
            verbose=False,
            n_coarse_steps=5,
            _optimizer_bundle=b1,
        )
        uv_multi = run_smoothed_optimization(
            np.asarray(uv_str),
            lambda_d=1.0,
            lambda_a=0.1,
            smoothing_schedule=[2, 0],
            neighbors_jax=jnp.asarray(neighbors),
            targets_jax=jnp.asarray(targets, dtype=jnp.float32),
            mask_jax=jnp.asarray(mask),
            faces_jax=jnp.asarray(faces),
            smooth_neighbors_jax=jnp.asarray(snb),
            smooth_mask_jax=jnp.asarray(smsk),
            smooth_counts_jax=jnp.asarray(scnt, dtype=jnp.float32),
            avg_nbrs=avg_nbrs,
            iters_per_level=3,
            print_every=10,
            verbose=False,
            n_coarse_steps=5,
            _optimizer_bundle=b2,
        )
        np.testing.assert_allclose(uv_multi, uv_step, rtol=1e-5, atol=1e-5)
