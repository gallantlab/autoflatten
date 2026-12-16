"""
Tests for the core module.
"""

import networkx as nx
import numpy as np
import pytest

from autoflatten.project.cuts import (
    _build_surface_csr,
    _dijkstra_csr_nb,
    _find_trapped_vertices,
    _shortest_path_csr,
    ensure_continuous_cuts,
    fill_holes_in_patch,
    map_cuts_to_subject,
    map_label_surface,
    refine_cuts_with_geodesic,
)


@pytest.fixture
def mock_surface_data():
    """
    Create mock surface data for testing.

    Returns
    -------
    dict
        Dictionary containing vertices, faces, and vertex dictionary
    """
    # Create a small set of vertices and faces for testing
    # Using a simple mesh structure with two disconnected components
    vertices_inflated = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],  # First component
            [3, 0, 0],
            [4, 0, 0],
            [3, 1, 0],
            [4, 1, 0],  # Second component
        ]
    )

    vertices_fiducial = vertices_inflated.copy()  # Same for simplicity

    # Faces connecting vertices (triangles)
    faces = np.array(
        [
            [0, 1, 2],
            [1, 3, 2],  # First component
            [4, 5, 6],
            [5, 7, 6],  # Second component
        ]
    )

    # Create vertex dictionary with disconnected cuts
    vertex_dict = {
        "mwall": np.array([]),  # Empty medial wall for simplicity
        "cut1": np.array([1, 3]),  # First component vertices
        "cut2": np.array([5, 7]),  # Second component vertices
        "cut3": np.array([]),  # Empty cut
        "cut4": np.array([]),  # Empty cut
        "cut5": np.array([]),  # Empty cut
    }

    return {
        "vertices_inflated": vertices_inflated,
        "vertices_fiducial": vertices_fiducial,
        "faces": faces,
        "vertex_dict": vertex_dict,
    }


def test_ensure_continuous_cuts(mock_surface_data, monkeypatch):
    """
    Test ensure_continuous_cuts function.

    This test verifies that the function correctly identifies
    disconnected cuts and handles them appropriately.
    """

    # Mock load_surface function directly at the module level where it's imported
    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        if surf_type == "inflated":
            return mock_surface_data["vertices_inflated"], mock_surface_data["faces"]
        elif surf_type == "fiducial":
            return mock_surface_data["vertices_fiducial"], mock_surface_data["faces"]
        else:
            raise ValueError(f"Unexpected surface type: {surf_type}")

    # Apply the monkeypatch to the imported function in core.py
    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    # Run the function with the mock data
    vertex_dict = mock_surface_data["vertex_dict"].copy()
    result = ensure_continuous_cuts(vertex_dict, "test_subject", "lh")

    # Verify that the resulting dictionary contains the expected keys
    assert "cut1" in result
    assert "cut2" in result
    assert "cut3" in result
    assert "cut4" in result
    assert "cut5" in result

    # The function identifies each cut as continuous since they are within their
    # own connected components. Therefore, we expect the cuts to stay separate
    # and maintain their original vertices.
    assert np.array_equal(result["cut1"], vertex_dict["cut1"])
    assert np.array_equal(result["cut2"], vertex_dict["cut2"])


@pytest.fixture
def mock_surface_data_with_disconnected_cut():
    """
    Create mock surface data with a single connected component
    and a disconnected cut within it.

    Returns
    -------
    dict
        Dictionary containing vertices, faces, and vertex dictionary
    """
    # Create a connected set of vertices in a 3x3 grid
    vertices_inflated = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [2, 0, 0],  # Row 1
            [0, 1, 0],
            [1, 1, 0],
            [2, 1, 0],  # Row 2
            [0, 2, 0],
            [1, 2, 0],
            [2, 2, 0],  # Row 3
        ]
    )

    vertices_fiducial = vertices_inflated.copy()

    # Faces connecting vertices to form a grid
    faces = np.array(
        [
            # Bottom row of squares, each split into two triangles
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 4],
            [2, 5, 4],
            # Middle row of squares
            [3, 4, 6],
            [4, 7, 6],
            [4, 5, 7],
            [5, 8, 7],
        ]
    )

    # Create a disconnected cut within the same component
    # Vertices 0 and 8 are part of calcarine but have no direct connection
    vertex_dict = {
        "mwall": np.array([]),
        "calcarine": np.array([0, 8]),  # Disconnected vertices in the same component
        "medial1": np.array([]),
        "medial2": np.array([]),
        "medial3": np.array([]),
        "temporal": np.array([]),
    }

    return {
        "vertices_inflated": vertices_inflated,
        "vertices_fiducial": vertices_fiducial,
        "faces": faces,
        "vertex_dict": vertex_dict,
    }


def test_ensure_continuous_cuts_with_disconnected_cut(
    mock_surface_data_with_disconnected_cut, monkeypatch
):
    """
    Test ensure_continuous_cuts function with a disconnected cut in a single component.

    This test verifies that the function correctly adds vertices to make disconnected cuts continuous.
    """

    # Mock load_surface function directly at the module level where it's imported
    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        if surf_type == "inflated":
            return mock_surface_data_with_disconnected_cut[
                "vertices_inflated"
            ], mock_surface_data_with_disconnected_cut["faces"]
        elif surf_type == "fiducial":
            return mock_surface_data_with_disconnected_cut[
                "vertices_fiducial"
            ], mock_surface_data_with_disconnected_cut["faces"]
        else:
            raise ValueError(f"Unexpected surface type: {surf_type}")

    # Apply the monkeypatch to the imported function in core.py
    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    # Run the function with the mock data
    vertex_dict = mock_surface_data_with_disconnected_cut["vertex_dict"].copy()
    original_vertices = len(vertex_dict["calcarine"])
    result = ensure_continuous_cuts(vertex_dict, "test_subject", "lh")

    # Verify the result
    assert "calcarine" in result

    # Check that originally disconnected cut is now connected
    # The resulting cut should include the original vertices plus connecting vertices
    assert len(result["calcarine"]) > original_vertices

    # Create a graph from the mock surface to verify connectivity
    G = nx.Graph()
    vertices_fiducial = mock_surface_data_with_disconnected_cut["vertices_fiducial"]
    faces = mock_surface_data_with_disconnected_cut["faces"]

    # Add edges from faces
    for face in faces:
        for i in range(3):
            v1 = face[i]
            for j in range(i + 1, 3):
                v2 = face[j]
                weight = np.linalg.norm(vertices_fiducial[v1] - vertices_fiducial[v2])
                G.add_edge(v1, v2, weight=weight)

    # Extract the subgraph for the resulting calcarine cut
    subgraph = G.subgraph(result["calcarine"])

    # Check that the original disconnected vertices are now connected
    if len(vertex_dict["calcarine"]) >= 2:
        v1 = vertex_dict["calcarine"][0]
        v2 = vertex_dict["calcarine"][1]

        # Both vertices should be in the resulting cut
        assert v1 in result["calcarine"]
        assert v2 in result["calcarine"]

        # There should be a path between them in the resulting subgraph
        assert nx.has_path(subgraph, v1, v2)


def test_ensure_continuous_cuts_custom_key_and_skips(
    mock_surface_data_with_disconnected_cut, monkeypatch
):
    """Continuity repair applies to any cut key, but skips solid-region/internal keys.

    A custom ``relaxcut`` key (not one of the five shipped anatomical cuts) with two
    disconnected vertices must be connected -- proving the cut list is no longer hardcoded.
    A solid-region ``excluded`` key and an internal ``_hole_fill`` key must be left exactly
    as-is (a 2D removed region is already one blob; repairing it is a meaningless no-op).
    """

    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        d = mock_surface_data_with_disconnected_cut
        if surf_type == "inflated":
            return d["vertices_inflated"], d["faces"]
        elif surf_type == "fiducial":
            return d["vertices_fiducial"], d["faces"]
        raise ValueError(f"Unexpected surface type: {surf_type}")

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    excluded = np.array([2, 6])  # solid-region key: must be untouched
    # Internal bookkeeping key: must be untouched. Disconnected, so it would be
    # repaired if the underscore skip were removed.
    hole = np.array([0, 8])
    vertex_dict = {
        "relaxcut": np.array([0, 8]),  # disconnected custom cut in one component
        "excluded": excluded,
        "_hole_fill": hole,
    }

    result = ensure_continuous_cuts(vertex_dict, "test_subject", "lh")

    # Custom cut was repaired: original endpoints retained + connecting vertices added.
    assert len(result["relaxcut"]) > 2
    assert 0 in result["relaxcut"] and 8 in result["relaxcut"]

    # Solid-region and internal keys were skipped entirely (unchanged).
    np.testing.assert_array_equal(result["excluded"], excluded)
    np.testing.assert_array_equal(result["_hole_fill"], hole)


def test_ensure_continuous_cuts_custom_solid_keys(
    mock_surface_data_with_disconnected_cut, monkeypatch
):
    """A caller-supplied ``solid_keys`` overrides the module default, not just adds to it.

    A disconnected ``myregion`` key is declared solid via ``solid_keys={"myregion"}`` and
    must be left untouched, while a ``relaxcut`` key (not in ``solid_keys``) in the same
    dict is still repaired.
    """

    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        d = mock_surface_data_with_disconnected_cut
        if surf_type == "inflated":
            return d["vertices_inflated"], d["faces"]
        elif surf_type == "fiducial":
            return d["vertices_fiducial"], d["faces"]
        raise ValueError(f"Unexpected surface type: {surf_type}")

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    myregion = np.array([0, 8])  # disconnected, but declared solid: must be untouched
    vertex_dict = {
        "relaxcut": np.array([0, 8]),  # disconnected custom cut: still repaired
        "myregion": myregion,
    }

    result = ensure_continuous_cuts(
        vertex_dict, "test_subject", "lh", solid_keys={"myregion"}
    )

    # relaxcut is not in solid_keys, so it still gets continuity repair.
    assert len(result["relaxcut"]) > 2
    assert 0 in result["relaxcut"] and 8 in result["relaxcut"]

    # myregion is declared solid via solid_keys and must be left exactly as-is.
    np.testing.assert_array_equal(result["myregion"], myregion)


def _fib_sphere(n, radius=100.0, seed=0):
    """Deterministic evenly spread points on a sphere (Fibonacci lattice)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    golden = np.pi * (1 + 5**0.5)
    theta = golden * i
    xyz = np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)],
        axis=1,
    )
    return xyz * radius


def test_map_label_surface_identity_sphere():
    """Identity sphere mapping recovers the exact source label."""
    sphere = _fib_sphere(500)
    label = np.array([3, 7, 42, 128, 499])
    mapped = map_label_surface(sphere, sphere, label)
    assert set(mapped.tolist()) == set(label.tolist())


def test_map_label_surface_empty_label():
    """Mapping an empty label returns an empty int64 array."""
    sphere = _fib_sphere(200)
    mapped = map_label_surface(sphere, sphere, np.array([], dtype=int))
    assert mapped.dtype == np.int64
    assert mapped.size == 0


def test_map_label_surface_union_superset_of_pull_and_push():
    """union(pull, push) equals the exact union of pull-only and push-only passes."""
    from scipy.spatial import cKDTree

    src = _fib_sphere(300)
    trg = _fib_sphere(450)
    label = np.arange(0, 300, 7)

    _, nearest_src = cKDTree(src).query(trg, k=1)
    in_label = np.zeros(len(src), dtype=bool)
    in_label[label] = True
    pull = set(np.nonzero(in_label[nearest_src])[0].tolist())
    _, push_idx = cKDTree(trg).query(src[label], k=1)
    push = set(push_idx.tolist())

    mapped = set(map_label_surface(src, trg, label).tolist())
    assert pull <= mapped and push <= mapped
    assert mapped == (pull | push)


def test_map_cuts_to_subject_kdtree_and_empty_cut():
    """map_cuts_to_subject maps multiple cuts deterministically and preserves empty cuts."""
    src = _fib_sphere(300)
    trg = _fib_sphere(400)
    vertex_dict = {
        "mwall": np.arange(100, 200),
        "cut1": np.arange(0, 300, 5),
        "empty_cut": np.array([], dtype=np.int64),
    }

    res1 = map_cuts_to_subject(
        vertex_dict, "sub-01", "lh", "fsaverage", src_sphere=src, trg_sphere=trg
    )
    res2 = map_cuts_to_subject(
        vertex_dict, "sub-01", "lh", "fsaverage", src_sphere=src, trg_sphere=trg
    )

    assert set(res1.keys()) == {"mwall", "cut1", "empty_cut"}
    np.testing.assert_array_equal(res1["mwall"], res2["mwall"])
    np.testing.assert_array_equal(res1["cut1"], res2["cut1"])
    assert len(res1["mwall"]) > 0
    assert len(res1["cut1"]) > 0
    assert res1["empty_cut"].dtype == np.int64
    assert len(res1["empty_cut"]) == 0


def test_map_cuts_to_subject_resolves_freesurfer_home_and_missing_error(
    tmp_path, monkeypatch
):
    """Finds target in study_dir and fsaverage in FREESURFER_HOME/subjects; errors clearly if missing."""
    import nibabel as nib

    study_dir = tmp_path / "study_subjects"
    fs_home = tmp_path / "freesurfer_home"
    trg_surf = study_dir / "sub-01" / "surf"
    src_surf = fs_home / "subjects" / "fsaverage" / "surf"
    trg_surf.mkdir(parents=True)
    src_surf.mkdir(parents=True)

    sphere_src = _fib_sphere(120)
    sphere_trg = _fib_sphere(160)
    dummy_faces = np.array([[0, 1, 2]], dtype=np.int32)
    nib.freesurfer.write_geometry(
        str(src_surf / "lh.sphere.reg"), sphere_src, dummy_faces
    )
    nib.freesurfer.write_geometry(
        str(trg_surf / "lh.sphere.reg"), sphere_trg, dummy_faces
    )

    monkeypatch.delenv("SUBJECTS_DIR", raising=False)
    monkeypatch.setenv("FREESURFER_HOME", str(fs_home))

    vd = {"mwall": np.array([1, 5, 10]), "cut1": np.array([20, 30])}
    res = map_cuts_to_subject(vd, "sub-01", "lh", subjects_dir=str(study_dir))
    np.testing.assert_array_equal(
        res["mwall"], map_label_surface(sphere_src, sphere_trg, vd["mwall"])
    )
    np.testing.assert_array_equal(
        res["cut1"], map_label_surface(sphere_src, sphere_trg, vd["cut1"])
    )

    # Without FREESURFER_HOME or study_dir/fsaverage, FileNotFoundError lists checked paths
    monkeypatch.delenv("FREESURFER_HOME", raising=False)
    with pytest.raises(FileNotFoundError, match=r"fsaverage.*lh\.sphere\.reg"):
        map_cuts_to_subject(vd, "sub-01", "lh", subjects_dir=str(study_dir))


@pytest.fixture
def mock_grid_surface():
    """
    Create a 5x5 grid surface for testing geodesic refinement.

    Grid layout (vertex indices):
        20 21 22 23 24
        15 16 17 18 19
        10 11 12 13 14
         5  6  7  8  9
         0  1  2  3  4

    Each unit is 1mm apart.
    """
    # Create 5x5 grid of vertices
    vertices = np.array([[x, y, 0] for y in range(5) for x in range(5)], dtype=float)

    # Create triangular faces for the grid
    faces = []
    for y in range(4):
        for x in range(4):
            v0 = y * 5 + x
            v1 = v0 + 1
            v2 = v0 + 5
            v3 = v2 + 1
            faces.append([v0, v1, v2])
            faces.append([v1, v3, v2])
    faces = np.array(faces)

    return {"vertices": vertices, "faces": faces}


def test_refine_cuts_degenerate_endpoints(mock_grid_surface, monkeypatch):
    """
    Test that geodesic refinement handles degenerate cases where
    medial wall border endpoints are too close (<5mm).

    When the two mwall border endpoints are adjacent, the function should
    fall back to using one mwall border endpoint + farthest cut vertex.
    """
    vertices = mock_grid_surface["vertices"]
    faces = mock_grid_surface["faces"]

    # Mock load_surface to return our grid
    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        return vertices, faces

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    # Create a cut that has two adjacent mwall border endpoints
    # mwall is the bottom row (0-4), cut touches mwall at vertices 1 and 2 (adjacent)
    # but extends up to vertex 17
    vertex_dict = {
        "mwall": np.array([0, 1, 2, 3, 4]),  # Bottom row
        "calcarine": np.array([6, 7, 11, 12, 17]),  # Cut: vertices 6,7 border mwall
    }

    result = refine_cuts_with_geodesic(
        vertex_dict, "test_subject", "lh", medial_wall_vertices=vertex_dict["mwall"]
    )

    # The refined cut should have more than 2 vertices
    # (if it had only 2, it means we used the degenerate adjacent endpoints)
    assert len(result["calcarine"]) > 2, (
        f"Refined cut has only {len(result['calcarine'])} vertices - "
        "degenerate endpoints not handled correctly"
    )

    # The refined cut should span a reasonable distance
    cut_vertices = result["calcarine"]
    cut_positions = vertices[cut_vertices]
    max_span = np.max(np.linalg.norm(cut_positions - cut_positions[0], axis=1))
    assert max_span > 2.0, f"Cut span {max_span} is too small"


def test_refine_cuts_no_mwall_border(mock_grid_surface, monkeypatch):
    """
    Test that geodesic refinement handles cuts with no medial wall border vertices.

    When a cut has no vertices adjacent to the medial wall, the function should
    extend the cut to connect to the nearest medial wall border.
    """
    vertices = mock_grid_surface["vertices"]
    faces = mock_grid_surface["faces"]

    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        return vertices, faces

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    # Create a cut that is completely disconnected from mwall
    # mwall is the bottom row (0-4), cut is in the middle of the grid
    vertex_dict = {
        "mwall": np.array([0, 1, 2, 3, 4]),  # Bottom row
        "medial1": np.array([12, 13, 17, 18]),  # Cut in the middle, not touching mwall
    }

    result = refine_cuts_with_geodesic(
        vertex_dict, "test_subject", "lh", medial_wall_vertices=vertex_dict["mwall"]
    )

    # The refined cut should extend to connect to the medial wall
    cut_vertices = result["medial1"]

    # Check that the path includes a vertex near the medial wall border
    # The mwall border vertices are 5, 6, 7, 8, 9 (row above mwall)
    mwall_border = {5, 6, 7, 8, 9}
    has_mwall_connection = any(v in mwall_border for v in cut_vertices)

    assert (
        has_mwall_connection
    ), f"Refined cut {list(cut_vertices)} does not connect to medial wall border"


def test_refine_cuts_does_not_modify_input(mock_grid_surface, monkeypatch):
    """
    Test that refine_cuts_with_geodesic does not modify the input dict.
    """
    vertices = mock_grid_surface["vertices"]
    faces = mock_grid_surface["faces"]

    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        return vertices, faces

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    vertex_dict = {
        "mwall": np.array([0, 1, 2, 3, 4]),
        "calcarine": np.array([6, 7, 11, 12]),
    }
    original_calcarine = vertex_dict["calcarine"].copy()

    result = refine_cuts_with_geodesic(
        vertex_dict, "test_subject", "lh", medial_wall_vertices=vertex_dict["mwall"]
    )

    # Input should be unchanged
    assert np.array_equal(
        vertex_dict["calcarine"], original_calcarine
    ), "Input vertex_dict was modified in-place"

    # Result should be a different object
    assert result is not vertex_dict


# Tests for fill_holes_in_patch


def test_fill_holes_in_patch_no_holes():
    """Test fill_holes_in_patch returns empty set when no holes exist."""
    # Create a simple triangular mesh (disk topology, one boundary loop)
    # Vertices: 0-4 form outer boundary in a pentagon, 5 is center
    #       0
    #      /|\
    #     / 5 \
    #    4     1
    #     \   /
    #      3-2
    # Fan triangulation: [0,1,5], [1,2,5], [2,3,5], [3,4,5], [4,0,5]
    faces = np.array(
        [
            [0, 1, 5],
            [1, 2, 5],
            [2, 3, 5],
            [3, 4, 5],
            [4, 0, 5],
        ]
    )
    excluded_vertices = set()

    result = fill_holes_in_patch(faces, excluded_vertices)

    assert result == set(), "Expected empty set when no holes exist"


def test_fill_holes_in_patch_with_hole():
    """Test fill_holes_in_patch detects and fills a hole."""
    # Create a mesh with a hole (annulus topology, two boundary loops)
    # Outer vertices: 0-5, Inner vertices: 6-8 (the hole)
    faces = np.array(
        [
            # Outer ring connected to inner ring
            [0, 1, 6],
            [1, 7, 6],
            [1, 2, 7],
            [2, 8, 7],
            [2, 3, 8],
            [3, 6, 8],
            [3, 4, 6],
            [4, 0, 6],
        ]
    )
    excluded_vertices = set()

    result = fill_holes_in_patch(faces, excluded_vertices)

    # The inner loop (vertices 6, 7, 8) should be detected as a hole
    # and its boundary vertices should be returned
    assert len(result) > 0, "Expected hole vertices to be filled"


def test_fill_holes_in_patch_all_vertices_excluded():
    """Test fill_holes_in_patch handles case where all vertices are excluded."""
    # Create simple faces
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    # Exclude all vertices - no patch faces remain
    excluded_vertices = {0, 1, 2, 3}

    result = fill_holes_in_patch(faces, excluded_vertices)

    # Should return empty set when no patch faces exist
    assert result == set()


# Tests for _find_trapped_vertices


def test_find_trapped_vertices_no_trapped():
    """Test _find_trapped_vertices returns empty when neighbors are well-connected."""
    # Create a large graph where anchor's neighbors connect to >100 vertices
    G = nx.Graph()
    # Create a 20x20 grid graph (400 vertices)
    for i in range(400):
        row, col = i // 20, i % 20
        if col < 19:
            G.add_edge(i, i + 1)
        if row < 19:
            G.add_edge(i, i + 20)

    # Exclude bottom row (0-19) and anchor at vertex 20
    excluded = set(range(21))  # 0-20 excluded
    mwall_set = set(range(20))  # Bottom row is mwall
    anchor = 20  # First vertex of row 2

    result = _find_trapped_vertices(G, excluded, mwall_set, anchor)

    # Vertex 21 (neighbor of anchor) can reach >100 vertices, so not trapped
    assert result == [], f"Expected no trapped vertices, got {result}"


def test_find_trapped_vertices_with_trapped():
    """Test _find_trapped_vertices identifies trapped vertices correctly."""
    # Create a graph where vertex 10 is nearly isolated
    # (only connected to the mesh through the excluded set)
    G = nx.Graph()
    # Create a small connected region
    G.add_edge(0, 1)
    G.add_edge(1, 2)
    G.add_edge(2, 3)
    G.add_edge(3, 0)  # Square of vertices 0-3
    # Add anchor vertex 4 connected to vertex 1
    G.add_edge(1, 4)
    # Add isolated vertex 10 only connected to anchor
    G.add_edge(4, 10)

    excluded = {0, 1, 2, 3, 4}
    mwall_set = {0, 1, 2, 3}
    anchor = 4

    result = _find_trapped_vertices(G, excluded, mwall_set, anchor)

    # Vertex 10 should be identified as trapped since it's only
    # connected through excluded vertices
    assert 10 in result, f"Expected vertex 10 to be trapped, got {result}"


def test_find_trapped_vertices_no_neighbors():
    """Test _find_trapped_vertices handles anchor with no non-excluded neighbors."""
    G = nx.Graph()
    G.add_edge(0, 1)
    G.add_edge(1, 2)

    excluded = {0, 1, 2}
    mwall_set = {0, 2}
    anchor = 1

    result = _find_trapped_vertices(G, excluded, mwall_set, anchor)

    # No neighbors outside excluded set, should return empty
    assert result == []


def test_fill_holes_in_patch_with_tjunction():
    """Test fill_holes_in_patch handles T-junctions (holes touching main boundary).

    A T-junction occurs when a boundary vertex has >2 neighbors, which happens
    when multiple boundary paths meet at a single vertex. This test creates a mesh
    where the boundary structure naturally has T-junctions due to how the triangles
    connect, and verifies that fill_holes_in_patch correctly identifies and excludes
    these T-junction vertices.

    The H-shaped mesh below creates T-junctions at vertices 4, 5, 6, 8, 9 where
    the horizontal bar meets the vertical bars.
    """
    # Create an H-shaped mesh that naturally has T-junctions in its boundary
    faces = np.array(
        [
            # Left vertical bar
            [0, 1, 4],
            [0, 4, 7],
            [4, 7, 8],
            [1, 4, 8],
            # Right vertical bar
            [2, 3, 6],
            [2, 6, 9],
            [6, 9, 10],
            [3, 6, 10],
            # Horizontal bar connecting left and right
            [4, 5, 8],
            [5, 6, 9],
            [4, 5, 6],
            [5, 8, 9],
        ]
    )

    excluded_vertices = set()

    result = fill_holes_in_patch(faces, excluded_vertices)

    # This mesh has T-junctions at vertices where the horizontal bar meets
    # the vertical bars. The T-junction detection should find and exclude them.
    # Key assertion: T-junction vertices should be detected
    assert (
        len(result) > 0
    ), "Expected T-junction vertices to be detected in H-shaped mesh"
    # The T-junctions are at the connection points
    possible_tjunctions = {4, 5, 6, 8, 9}
    assert (
        result & possible_tjunctions
    ), f"Expected some T-junction vertices from {possible_tjunctions}, got {result}"


def test_fill_holes_in_patch_simple_hole():
    """Test that fill_holes_in_patch detects simple holes without T-junctions.

    This creates a mesh with a simple internal hole (annulus topology) and verifies
    that the hole boundary vertices are correctly identified.
    """
    # Create an annulus mesh (ring shape with hole in center)
    # Outer ring: vertices 0-5
    # Inner ring (hole): vertices 6-8
    faces = np.array(
        [
            # Connect outer to inner ring
            [0, 1, 6],
            [1, 7, 6],
            [1, 2, 7],
            [2, 8, 7],
            [2, 3, 8],
            [3, 6, 8],
            [3, 4, 6],
            [4, 0, 6],
        ]
    )

    excluded_vertices = set()

    result = fill_holes_in_patch(faces, excluded_vertices)

    # The inner ring (vertices 6, 7, 8) should be detected as a hole
    inner_ring = {6, 7, 8}
    assert len(result) > 0, "Expected hole to be detected in annulus mesh"
    # The result should include at least some inner ring vertices
    assert (
        result & inner_ring
    ), f"Expected inner ring vertices {inner_ring} to be in result, got {result}"


def test_build_surface_csr_and_shortest_path_edge_cases():
    """Verify CSR edge deduplication, bounds checks, and Dijkstra paths."""
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 10.0, 0.0],  # long bypass makes 0-2-1 shorter or 0-1 direct
        ],
        dtype=np.float64,
    )
    # Empty faces produce valid zero-edge CSR
    empty_csr = _build_surface_csr(pts, np.empty((0, 3), dtype=np.int64))
    assert empty_csr.shape == (4, 4)
    assert empty_csr.nnz == 0

    # Shared interior edge [0, 1] appears in two faces; must keep 1x distance = 1.0
    faces = np.array([[0, 1, 2], [1, 0, 3], [0, 0, 0]], dtype=np.int64)
    csr = _build_surface_csr(pts, faces)
    assert csr[0, 1] == pytest.approx(1.0)
    assert _shortest_path_csr(csr, 1, 1) == [1]
    assert _shortest_path_csr(csr, 0, 1) == [0, 1]

    # Disconnected node (add isolated vertex 4) returns None
    pts5 = np.vstack([pts, [[5.0, 5.0, 0.0]]])
    csr5 = _build_surface_csr(pts5, faces)
    assert _shortest_path_csr(csr5, 0, 4) is None

    # Bounds checks raise IndexError (never wrap negative or return [src])
    with pytest.raises(IndexError):
        _shortest_path_csr(csr5, -1, 0)
    with pytest.raises(IndexError):
        _shortest_path_csr(csr5, 5, 5)
    with pytest.raises(IndexError):
        _build_surface_csr(pts, np.array([[0, -1, 2]]))

    # Exercise Numba/pure-Python heap growth past initial cap=1024 on a path graph
    n = 1100
    line_edges = np.arange(n - 1, dtype=np.int32)
    pts_line = np.column_stack(
        [np.arange(n, dtype=np.float64), np.zeros((n, 2), dtype=np.float64)]
    )
    line_faces = np.column_stack([line_edges, line_edges + 1, line_edges])
    csr_line = _build_surface_csr(pts_line, line_faces)
    path_raw = _dijkstra_csr_nb(
        csr_line.indptr.astype(np.int32),
        csr_line.indices.astype(np.int32),
        csr_line.data,
        0,
        n - 1,
        n,
    )
    assert path_raw[0] == 0 and path_raw[-1] == n - 1 and len(path_raw) == n


def test_ensure_continuous_cuts_preloaded_partial_and_refine(monkeypatch):
    """Preloaded kwargs avoid duplicate load_surface reads without clobbering."""
    pts = np.array(
        [[x, y, 0.0] for y in range(3) for x in range(3)],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 3],
            [1, 4, 3],
            [1, 2, 4],
            [2, 5, 4],
            [3, 4, 6],
            [4, 7, 6],
            [4, 5, 7],
            [5, 8, 7],
        ],
        dtype=np.int64,
    )
    calls = []

    def mock_load_surface(subject, surf_type, hemi, subjects_dir=None):
        calls.append(surf_type)
        return pts, faces

    monkeypatch.setattr("autoflatten.project.cuts.load_surface", mock_load_surface)

    # Partial kwargs: pts_inflated provided, polys is None -> keeps custom pts_inflated
    custom_pts = pts * 2.0
    vdict = {"mwall": np.array([], dtype=np.int64), "cut1": np.array([0, 8])}
    res = ensure_continuous_cuts(
        vdict, "sub", "lh", pts_inflated=custom_pts, pts_fiducial=pts
    )
    assert len(res["cut1"]) > 2
    assert calls == ["inflated"]

    # Both pts_inflated and polys provided -> zero load_surface calls
    calls.clear()
    res2 = ensure_continuous_cuts(
        vdict, "sub", "lh", pts_inflated=pts, polys=faces, pts_fiducial=pts
    )
    assert np.array_equal(res2["cut1"], res["cut1"])
    assert calls == []

    # Out-of-range cut index raises IndexError
    with pytest.raises(IndexError):
        ensure_continuous_cuts(
            {"cut1": np.array([-1, 0])},
            "sub",
            "lh",
            pts_inflated=pts,
            polys=faces,
            pts_fiducial=pts,
        )

    # refine_cuts_with_geodesic also accepts preloaded arrays without loading
    refined = refine_cuts_with_geodesic(
        {"cut1": np.array([0, 1, 2, 5, 8])},
        "sub",
        "lh",
        pts_inflated=pts,
        polys=faces,
        pts_fiducial=pts,
    )
    assert len(refined["cut1"]) >= 2
    assert calls == []


def test_fill_holes_in_patch_list_and_invalid_faces():
    """fill_holes_in_patch accepts Python lists and rejects negative face indices."""
    faces_list = [[0, 1, 5], [1, 2, 5], [2, 3, 5], [3, 4, 5], [4, 0, 5]]
    assert fill_holes_in_patch(faces_list, {-1, 999}) == set()
    with pytest.raises(ValueError):
        fill_holes_in_patch([[-1, 0, 1]], set())
