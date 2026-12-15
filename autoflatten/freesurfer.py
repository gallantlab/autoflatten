"""Utility functions to interface with FreeSurfer."""

import os
import shlex
import shutil
import stat
import struct
import subprocess
import tempfile

import nibabel as nib
import numpy as np

_PATCH_RECORD_DTYPE = np.dtype([("raw_idx", ">i4"), ("xyz", ">f4", (3,))])


def read_surface(filepath):
    """Read FreeSurfer surface file.

    Low-level function to read a surface file directly by path.

    Parameters
    ----------
    filepath : str
        Path to FreeSurfer surface file (.white, .pial, .inflated, etc.)

    Returns
    -------
    vertices : ndarray of shape (N, 3)
        Vertex coordinates.
    faces : ndarray of shape (F, 3)
        Triangle indices.
    """
    vertices, faces = nib.freesurfer.read_geometry(filepath)
    return vertices, faces


def load_surface(subject, type, hemi, subjects_dir=None):
    """Load FreeSurfer surface information.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier
    type : str
        Type of surface ('white', 'pial', 'inflated', etc.)
    hemi : str
        Hemisphere ('lh' or 'rh')
    subjects_dir : str, optional
        Path to the FreeSurfer subjects directory. If None, uses the
        SUBJECTS_DIR environment variable.

    Returns
    -------
    coords : ndarray
        Array of vertex coordinates with shape (n_vertices, 3)
    faces : ndarray
        Array of face indices with shape (n_faces, 3)
    """
    if subjects_dir is None:
        subjects_dir = os.environ.get("SUBJECTS_DIR")
    if subjects_dir is None:
        raise ValueError("SUBJECTS_DIR environment variable not set")
    subject_surf_dir = os.path.join(subjects_dir, subject, "surf")
    surf_file = os.path.join(subject_surf_dir, f"{hemi}.{type}")
    if not os.path.exists(surf_file):
        raise FileNotFoundError(f"Surface file {surf_file} not found")
    return read_surface(surf_file)


def is_freesurfer_available():
    """
    Check if FreeSurfer is installed and accessible.

    Returns
    -------
    bool
        True if FreeSurfer is available, False otherwise
    """
    try:
        # Try to run a simple FreeSurfer command
        subprocess.run(
            ["mri_info", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


def setup_freesurfer(freesurfer_home=None, subjects_dir=None):
    """
    Set up FreeSurfer environment variables within a Jupyter notebook

    Parameters:
    -----------
    freesurfer_home : str, optional
        Path to FreeSurfer installation directory.
        If None, will try to use existing FREESURFER_HOME or default locations
    subjects_dir : str, optional
        Path to subjects directory. If None, will use existing SUBJECTS_DIR
        or default to $FREESURFER_HOME/subjects

    Returns:
    --------
    bool
        True if setup was successful, False otherwise
    """
    # Try to find FreeSurfer home directory
    if freesurfer_home is None:
        # Check if already set
        freesurfer_home = os.environ.get("FREESURFER_HOME")

        # If not set, try common locations
        if not freesurfer_home:
            common_locations = [
                "/usr/local/freesurfer",
                "/opt/freesurfer",
                "/Applications/freesurfer",
                os.path.expanduser("~/freesurfer"),
            ]

            for loc in common_locations:
                if os.path.exists(loc):
                    freesurfer_home = loc
                    break

    if not freesurfer_home or not os.path.exists(freesurfer_home):
        print(
            "FreeSurfer installation not found. Please specify the path to FreeSurfer."
        )
        return False

    # Set essential FreeSurfer environment variables
    os.environ["FREESURFER_HOME"] = freesurfer_home

    # Handle subjects directory
    if subjects_dir is None:
        # Keep existing SUBJECTS_DIR if set
        subjects_dir = os.environ.get("SUBJECTS_DIR")
        if not subjects_dir:
            # Default to $FREESURFER_HOME/subjects
            subjects_dir = os.path.join(freesurfer_home, "subjects")

    # Ensure the subjects directory exists
    if not os.path.exists(subjects_dir):
        print(
            f"Warning: Subjects directory {subjects_dir} does not exist. Creating it..."
        )
        try:
            os.makedirs(subjects_dir, exist_ok=True)
        except Exception as e:
            print(f"Failed to create subjects directory: {e}")

    os.environ["SUBJECTS_DIR"] = subjects_dir
    print(f"Using subjects directory: {subjects_dir}")

    # Set PATH to include FreeSurfer binaries
    fs_bin = os.path.join(freesurfer_home, "bin")
    current_path = os.environ.get("PATH", "")
    if fs_bin not in current_path:
        os.environ["PATH"] = f"{fs_bin}:{current_path}"

    # FreeSurfer configuration file
    fs_setup = os.path.join(freesurfer_home, "SetUpFreeSurfer.sh")
    if os.path.exists(fs_setup):
        # Get environment variables from the setup script
        try:
            # This command sources the FreeSurfer setup and prints all environment variables
            cmd = f"source {shlex.quote(fs_setup)} && env"
            output = subprocess.check_output(cmd, shell=True, executable="/bin/bash")
            output = output.decode("utf-8")

            # Parse and set environment variables
            for line in output.split("\n"):
                if "=" in line:
                    key, value = line.split("=", 1)
                    # Don't overwrite SUBJECTS_DIR with the one from the script
                    if key != "SUBJECTS_DIR":
                        os.environ[key] = value

            print(f"FreeSurfer environment set up successfully from {fs_setup}")
        except subprocess.CalledProcessError:
            print(f"Failed to source {fs_setup}, continuing with basic setup")

    # Verify setup
    try:
        version = subprocess.check_output(
            ["mri_info", "--version"], stderr=subprocess.STDOUT
        )
        print(f"FreeSurfer setup successful: {version.decode('utf-8').strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("FreeSurfer setup incomplete. Tools may not work correctly.")
        return False


def create_patch_file(filename, vertices, faces, vertex_dict, coords=None):
    """
    Create a FreeSurfer patch file based on vertex and face information

    Parameters
    ----------
    filename : str
        Output filename for the patch
    vertices : array-like
        Array of vertex coordinates with shape (n_vertices, 3)
    faces : array-like
        Array of face indices with shape (n_faces, 3)
    vertex_dict : dict
        Dictionary containing lists of vertex indices for:
        - 'mwall': medial wall vertices to exclude
        - 'calcarine', 'medial1', 'medial2', 'medial3', 'temporal': vertices for cuts to exclude
    coords : array-like, optional
        Alternative coordinates to use (e.g., inflated). If None, uses vertices.

    Returns
    -------
    filename : str
        The filename of the created patch file
    patch_vertices : list
        List of vertices included in the patch file
    """
    if coords is None:
        coords = vertices

    faces = np.asarray(faces)
    n_vertices = len(vertices)

    # Collect all vertices to exclude using a boolean mask for fast lookup
    excluded_mask = np.zeros(n_vertices, dtype=bool)
    for key, verts in vertex_dict.items():
        for v in verts:
            excluded_mask[int(v)] = True

    # Find included faces: faces where no vertex is excluded (vectorized)
    face_excluded = (
        excluded_mask[faces[:, 0]]
        | excluded_mask[faces[:, 1]]
        | excluded_mask[faces[:, 2]]
    )
    included_face_mask = ~face_excluded
    included_faces = faces[included_face_mask]

    # Get unique included vertices
    included_vertex_indices = np.unique(included_faces)

    # Find border vertices: non-excluded vertices in faces that touch excluded vertices
    border_faces = faces[face_excluded]
    border_mask = np.zeros(n_vertices, dtype=bool)
    for col in range(3):
        col_verts = border_faces[:, col]
        border_mask[col_verts[~excluded_mask[col_verts]]] = True

    # Write the patch file using vectorized binary packing
    n_patch = len(included_vertex_indices)
    patch_vertices = [(int(v), coords[v]) for v in included_vertex_indices]

    idx64 = included_vertex_indices.astype(np.int64)
    raw_idx = np.where(border_mask[idx64], -(idx64 + 1), idx64 + 1).astype(">i4")
    records = np.empty(n_patch, dtype=_PATCH_RECORD_DTYPE)
    records["raw_idx"] = raw_idx
    records["xyz"] = np.asarray(coords[idx64], dtype=">f4")

    header = struct.pack(">2i", -1, n_patch)
    with open(filename, "wb") as fp:
        fp.write(header)
        fp.write(records.tobytes())

    n_border = int(border_mask[included_vertex_indices].sum())
    print(f"Created patch file {filename} with {n_patch} vertices")
    print(f"Excluded {int(excluded_mask.sum())} vertices")
    print(f"Marked {n_border} vertices as border vertices")

    return filename, patch_vertices


def create_patch_from_keep(filename, vertices, faces, keep_indices, coords=None):
    """Create a patch file from a positive keep-set (the region to flatten).

    The patch is normally defined by *excluding* vertices (medial wall + cuts). When the
    region to flatten is known directly -- e.g. a single anatomical parcel -- it is clearer
    to specify which vertices to KEEP than to label their complement as a "medial wall".
    This inverts the keep-set to an exclusion set and delegates to :func:`create_patch_file`,
    so, as there, a kept vertex is written only if at least one face has all three of its
    vertices in the keep set; isolated keep vertices are dropped.

    Parameters
    ----------
    filename : str
        Output filename for the patch.
    vertices : array-like
        Array of vertex coordinates with shape ``(n_vertices, 3)``.
    faces : array-like
        Array of face indices with shape ``(n_faces, 3)``.
    keep_indices : array-like of int
        Vertex indices to KEEP in the patch; every other vertex is excluded. Boolean
        masks are rejected; convert them with ``np.flatnonzero`` first.
    coords : array-like, optional
        Alternative coordinates to store (e.g. inflated). If None, uses ``vertices``.

    Returns
    -------
    filename : str
        The filename of the created patch file.
    patch_vertices : list
        List of vertices included in the patch file.

    Raises
    ------
    ValueError
        If ``keep_indices`` is a boolean mask, is empty, or contains an index outside
        ``[0, n_vertices)``.
    """
    n_vertices = len(vertices)
    keep_arr = np.asarray(keep_indices)
    if keep_arr.dtype == bool:
        raise ValueError(
            "keep_indices must be vertex indices, not a boolean mask; "
            "use np.flatnonzero(mask)"
        )
    keep = np.unique(keep_arr.astype(np.int64))
    if keep.size == 0:
        raise ValueError("keep_indices is empty; the patch would have zero vertices")
    if keep[0] < 0 or keep[-1] >= n_vertices:
        raise ValueError(
            f"keep_indices out of range [0, {n_vertices}) "
            f"(got min {int(keep[0])}, max {int(keep[-1])})"
        )
    excluded = np.setdiff1d(np.arange(n_vertices, dtype=np.int64), keep)
    return create_patch_file(filename, vertices, faces, {"excluded": excluded}, coords)


def create_label_file(vertex_ids, subject, hemi, output_file):
    """
    Create a FreeSurfer label file from a list of vertex IDs

    Parameters:
    -----------
    vertex_ids : list or array
        List of vertex IDs to include in the label
    subject : str
        Subject ID (needed for the header)
    hemi : str
        Hemisphere ('lh' or 'rh')
    output_file : str
        Path to output label file
    """
    # Header information
    header = f"#!ascii label  , from subject {subject} {hemi}"

    # FreeSurfer label files contain 5 columns:
    # vertex_id  x  y  z  value
    # We need to get the coordinates for each vertex

    # Get the surface coordinates from the subject's surface file
    coords, polys = load_surface(subject, "inflated", hemi)

    # Create the label data
    vertex_ids = np.asarray(vertex_ids)
    n_vertices = len(vertex_ids)
    label_data = np.zeros((n_vertices, 5))
    label_data[:, 0] = vertex_ids
    label_data[:, 1:4] = coords[vertex_ids]
    label_data[:, 4] = 1.0

    # Write the file
    with open(output_file, "w") as f:
        f.write(header + "\n")
        f.write(str(n_vertices) + "\n")
        np.savetxt(f, label_data, fmt="%d %.6f %.6f %.6f %.6f")

    return output_file


def read_freesurfer_label(label_file):
    """
    Parse a FreeSurfer label file and extract vertex IDs.

    Parameters:
    -----------
    label_file : str
        Path to the FreeSurfer label file

    Returns:
    --------
    vertices : list
        List of vertex IDs (integers) in the label
    """
    vertices = []

    with open(label_file, "r") as f:
        lines = f.readlines()

        # Skip header lines (first line is a comment, second is vertex count)
        # Header format: #!ascii label, from subject subject_name hemi
        # Second line: number of vertices
        header_line_count = 2

        # Get number of vertices from the second line
        num_vertices = int(lines[1].strip())

        # Parse vertex IDs (first column in the data)
        for i in range(header_line_count, len(lines)):
            line = lines[i].strip()
            if line and not line.startswith("#"):  # Skip empty lines and comments
                # Format: vertex_id x y z value
                parts = line.split()
                if len(parts) >= 5:  # Ensure line has all components
                    vertex_id = int(float(parts[0]))
                    vertices.append(vertex_id)

    # Verify we got the expected number of vertices
    if len(vertices) != num_vertices:
        print(f"Warning: Expected {num_vertices} vertices but found {len(vertices)}")

    return np.array(sorted(vertices))


def _build_mris_flatten_cmd(
    seed=None,
    threads=None,
    distances=None,
    n=None,
    dilate=None,
    passes=None,
    tol=None,
    extra_params=None,
):
    """
    Build the command list for mris_flatten.

    Parameters
    ----------
    seed : int
        Random seed value to use with -seed flag
    threads : int
        Number of threads to use
    distances : tuple of int
        Distance parameters as a tuple (distance1, distance2)
    n : int
        Maximum number of iterations to run, used with -n flag
    dilate : int
        Number of dilations to perform, used with -dilate flag
    passes : int
        Number of passes to perform, used with -p flag
    tol : float
        Tolerance, used with -tol flag
    extra_params : dict, optional
        Dictionary of additional parameters to pass to mris_flatten as -key value pairs

    Returns
    -------
    list
        List of command line arguments for mris_flatten
    """
    cmd = ["mris_flatten"]

    # Add mandatory parameters
    if seed is not None:
        cmd.extend(["-seed", str(seed)])
    if threads is not None:
        cmd.extend(["-threads", str(threads)])
    if distances is not None:
        cmd.extend(["-distances", str(distances[0]), str(distances[1])])
    if n is not None:
        cmd.extend(["-n", str(n)])
    if dilate is not None:
        cmd.extend(["-dilate", str(dilate)])
    if passes is not None:
        cmd.extend(["-p", str(passes)])
    if tol is not None:
        cmd.extend(["-tol", str(tol)])

    # Add any extra parameters
    if extra_params:
        for key, value in extra_params.items():
            if value is None:
                cmd.append(f"-{key}")
            elif isinstance(value, bool):
                if value:  # Only add flag if True
                    cmd.append(f"-{key}")
            elif isinstance(value, (list, tuple)):
                cmd.append(f"-{key}")
                cmd.extend([str(v) for v in value])
            else:
                cmd.append(f"-{key}")
                cmd.append(str(value))

    return cmd


def _resolve_subject_dir(subject, subjects_dir=None):
    """
    Resolve the subject's surf directory.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier
    subjects_dir : str, optional
        Path to the FreeSurfer subjects directory. If None, uses the
        SUBJECTS_DIR environment variable.

    Returns
    -------
    str
        Path to the subject's surf directory.

    Raises
    ------
    ValueError
        If the SUBJECTS_DIR environment variable is not set.
    FileNotFoundError
        If the subject's surf directory does not exist.
    """
    if subjects_dir is None:
        subjects_dir = os.environ.get("SUBJECTS_DIR")
    if not subjects_dir:
        raise ValueError("SUBJECTS_DIR environment variable not set")
    surf_dir = os.path.join(subjects_dir, subject, "surf")
    if not os.path.isdir(surf_dir):
        raise FileNotFoundError(f"Subject surf directory not found: {surf_dir}")
    return surf_dir


def _create_temp_surf_directory(subject, surf_dir, temp_root):
    """
    Create a temporary surf directory with symlinks to original FreeSurfer files.

    This allows mris_flatten to run in an isolated environment without modifying
    the original subject directory. Creates the structure:
    {temp_root}/{subject}/surf/ with symlinks to all surface files.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier
    surf_dir : str
        Original subject's surf directory (absolute path)
    temp_root : str
        Temporary directory root (from tempfile.mkdtemp)

    Returns
    -------
    str
        Path to temporary surf directory where mris_flatten should execute

    Raises
    ------
    OSError
        If temporary directory creation fails
    """
    import glob

    # Create temp structure: {temp_root}/{subject}/surf/
    temp_surf_dir = os.path.join(temp_root, subject, "surf")
    os.makedirs(temp_surf_dir, exist_ok=True)

    # Surface file patterns that mris_flatten might need
    # These are common FreeSurfer surface files that should be accessible
    surface_patterns = [
        "*.white",  # White matter surface
        "*.pial",  # Pial surface
        "*.inflated",  # Inflated surface
        "*.sphere",  # Spherical surface
        "*.sphere.reg",  # Registered sphere
        "*.smoothwm",  # Smoothed white matter
        "*.orig",  # Original surface
        "*.jacobian_white",  # Jacobian
        "*.sulc",  # Sulcal depth
        "*.curv",  # Curvature
        "*.thickness",  # Cortical thickness
        "*.area",  # Surface area
        "*.volume",  # Volume
        "*.avg_curv",  # Average curvature
    ]

    # Create symlinks for all existing surface files
    linked_count = 0
    for pattern in surface_patterns:
        for orig_file in glob.glob(os.path.join(surf_dir, pattern)):
            basename = os.path.basename(orig_file)
            link_path = os.path.join(temp_surf_dir, basename)
            if not os.path.exists(link_path):
                try:
                    os.symlink(orig_file, link_path)
                    linked_count += 1
                except OSError as e:
                    print(f"Warning: Failed to create symlink for {basename}: {e}")

    print(f"Created temporary surf directory with {linked_count} symlinked files")
    return temp_surf_dir


def _run_command(cmd, cwd, log_path, env=None):
    """
    Run a command and log its output.

    Parameters
    ----------
    cmd : list
        Command to execute as a list of arguments.
    cwd : str
        Working directory to execute the command in.
    log_path : str
        Path to the log file to write stdout and stderr.
    env : dict, optional
        Environment variables for the subprocess. If None, inherits current environment.

    Returns
    -------
    int
        Return code of the command.
    """
    print(f"Running command: {' '.join(cmd)}")
    if env and "SUBJECTS_DIR" in env:
        print(f"Using temporary SUBJECTS_DIR: {env['SUBJECTS_DIR']}")

    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, env=env)
    with open(log_path, "w") as f:
        f.write(proc.stdout)
        f.write(proc.stderr)
    return proc.returncode


def run_mris_flatten(
    subject,
    hemi,
    patch_file,
    output_dir,
    output_name=None,
    seed=0,
    threads=16,
    distances=(15, 80),
    n=200,
    dilate=1,
    passes=1,
    tol=0.005,
    extra_params=None,
    overwrite=False,
    debug=False,
):
    """
    Run mris_flatten on a patch file to create a flattened surface.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier
    hemi : str
        Hemisphere ('lh' or 'rh')
    patch_file : str
        Path to the input patch file. Must exist.
    output_dir : str
        Directory to save the final output flat patch file and its log.
    output_name : str, optional
        Base name for the output flat patch file (e.g., 'lh.myflat.patch.3d').
        If None, a default name based on parameters will be generated.
    seed : int, optional
        Random seed value to use with -seed flag (default 0).
    threads : int, optional
        Number of threads to use (default 16).
    distances : tuple of int, optional
        Distance parameters as a tuple (distance1, distance2) (default: (15, 80)).
    n : int, optional
        Maximum number of iterations to run, used with -n flag (default 200).
    dilate : int, optional
        Number of dilations to perform, used with -dilate flag (default 1).
    passes : int, optional
        Number of passes to perform, used with -p flag (default 1).
    tol : float, optional
        Tolerance passed with -tol flag (default 0.005).
    extra_params : dict, optional
        Dictionary of additional parameters to pass to mris_flatten as -key value pairs.
    overwrite : bool, optional
        Whether to overwrite existing output files (default False).
    debug : bool, optional
        If True, preserve the temporary directory for debugging (default False).

    Returns
    -------
    str
        Path to the final output flat surface file in `output_dir`.

    Raises
    ------
    FileNotFoundError
        If the input `patch_file` does not exist or the subject's surf directory cannot be found.
    ValueError
        If the `SUBJECTS_DIR` environment variable is not set.
    RuntimeError
        If the `mris_flatten` command fails.
    """
    # Validate input patch
    if not os.path.isfile(patch_file):
        raise FileNotFoundError(f"Input patch file not found: {patch_file}")

    # Resolve original surf directory (for reading reference files only)
    original_surf_dir = _resolve_subject_dir(subject)
    os.makedirs(output_dir, exist_ok=True)

    # Generate output filename if not provided
    if output_name is None:
        distances_str = f"distances{distances[0]:02d}{distances[1]:02d}"
        output_name = f"{hemi}.autoflatten_{distances_str}_n{n}_dilate{dilate}"
        if passes > 1:
            output_name += f"_passes{passes}"
        output_name += f"_seed{seed}"
        output_name += ".flat.patch.3d"

    final_flat_file = os.path.join(output_dir, output_name)
    final_log_file = os.path.splitext(final_flat_file)[0] + ".log"
    final_out_file = final_flat_file + ".out"

    # Skip or remove existing outputs
    if os.path.exists(final_flat_file):
        if not overwrite:
            print(f"{final_flat_file} exists, skipping (overwrite=False)")
            return final_flat_file
        for f in (final_flat_file, final_log_file, final_out_file):
            if os.path.exists(f):
                os.remove(f)

    # Create temporary directory for isolated execution
    temp_root = tempfile.mkdtemp(prefix="autoflatten_")
    try:
        # Create temporary surf directory with symlinks to original files
        temp_surf_dir = _create_temp_surf_directory(
            subject, original_surf_dir, temp_root
        )

        # Copy patch file to temp surf directory
        patch_basename = os.path.basename(patch_file)
        temp_patch = os.path.join(temp_surf_dir, patch_basename)
        shutil.copy2(patch_file, temp_patch)
        print(f"Copied patch file to temporary location: {temp_patch}")

        # Prepare output file paths in temp directory
        flat_basename = os.path.basename(final_flat_file)
        temp_log = (
            os.path.splitext(os.path.join(temp_surf_dir, flat_basename))[0] + ".log"
        )
        temp_out = os.path.join(temp_surf_dir, flat_basename + ".out")

        # Build mris_flatten command
        cmd = _build_mris_flatten_cmd(
            seed, threads, distances, n, dilate, passes, tol, extra_params
        )
        cmd += [patch_basename, flat_basename]

        # Create custom environment with temporary SUBJECTS_DIR
        env = os.environ.copy()
        env["SUBJECTS_DIR"] = temp_root

        # Run mris_flatten from temp surf directory
        ret = _run_command(cmd, cwd=temp_surf_dir, log_path=temp_log, env=env)

        # Handle failure
        if ret != 0:
            # Copy logs to final output directory for debugging
            if os.path.exists(temp_log):
                shutil.copy2(temp_log, final_log_file)
            if os.path.exists(temp_out):
                shutil.copy2(temp_out, final_out_file)
            raise RuntimeError(f"mris_flatten failed (see {final_log_file})")

        # On success: copy all outputs to final location
        src_flat = os.path.join(temp_surf_dir, flat_basename)
        if not os.path.exists(src_flat):
            raise RuntimeError(
                f"mris_flatten succeeded but output file not found: {src_flat}"
            )

        shutil.copy2(src_flat, final_flat_file)
        shutil.copy2(temp_log, final_log_file)
        if os.path.exists(temp_out):
            shutil.copy2(temp_out, final_out_file)

        print(f"Flattening completed successfully: {final_flat_file}")
        return final_flat_file

    finally:
        # Clean up temporary directory unless debug mode
        if os.path.exists(temp_root):
            if debug:
                print(f"Debug mode: Preserving temporary directory at {temp_root}")
            else:
                try:
                    shutil.rmtree(temp_root)
                    print(f"Cleaned up temporary directory: {temp_root}")
                except Exception as e:
                    print(f"Warning: Failed to clean up {temp_root}: {e}")
                    print("You may need to manually remove it.")


# =============================================================================
# Patch file I/O functions (for pyflatten integration)
# =============================================================================


_MAX_PATCH_VERTICES = 5_000_000
_MAX_ANNOT_BYTES = 128 * 1024 * 1024
_MAX_ANNOT_VERTICES = 5_000_000
_MAX_ANNOT_ENTRIES = 100_000
_MAX_ANNOT_NAME_LEN = 4096


def parse_patch_bytes(raw_bytes, max_vertices=_MAX_PATCH_VERTICES):
    """Parse FreeSurfer binary patch bytes with strict bounds validation.

    Parameters
    ----------
    raw_bytes : bytes or bytearray or memoryview
        Raw binary contents of a FreeSurfer ``.patch.3d`` file.
    max_vertices : int, optional
        Maximum allowed vertex count (default: 5,000,000).

    Returns
    -------
    vertices : ndarray of shape (N, 3)
        Vertex coordinates.
    original_indices : ndarray of shape (N,)
        Original vertex indices in the full surface (0-based).
    is_border : ndarray of shape (N,) of bool
        True for border vertices (on the patch boundary).
    """
    buf = memoryview(raw_bytes)
    if len(buf) < 8:
        raise ValueError(
            f"Truncated patch file: expected at least 8 header bytes, got {len(buf)}."
        )
    header = struct.unpack(">2i", buf[:8])
    if header[0] != -1:
        raise ValueError(f"Invalid patch file header: expected -1, got {header[0]}")
    n_vertices = int(header[1])
    if n_vertices < 0 or n_vertices > int(max_vertices):
        raise ValueError(
            f"Invalid patch vertex count: {n_vertices} "
            f"(expected 0 <= n_vertices <= {int(max_vertices)})."
        )

    expected_size = 16 * n_vertices
    body = buf[8:]
    if len(body) < expected_size:
        raise ValueError(
            f"Truncated patch file: expected {expected_size} bytes of vertex data, "
            f"got {len(body)} bytes ({len(body) // 16} complete vertices "
            f"out of {n_vertices})"
        )
    if len(body) > expected_size:
        raise ValueError(
            f"Malformed patch file: expected {8 + expected_size} total bytes, "
            f"got {len(buf)} bytes."
        )

    records = np.frombuffer(body, dtype=_PATCH_RECORD_DTYPE, count=n_vertices)
    raw_idx = records["raw_idx"].astype(np.int64)
    if np.any(raw_idx == 0) or np.any(raw_idx == -(1 << 31)):
        raise ValueError("Invalid patch vertex index record (0 or INT32_MIN).")
    is_border = raw_idx < 0
    original_indices = np.where(is_border, -raw_idx - 1, raw_idx - 1).astype(np.int32)
    vertices = records["xyz"].astype(np.float64)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("Patch file contains non-finite (NaN/Inf) coordinates.")

    return vertices, original_indices, is_border


def read_patch(filepath, max_vertices=_MAX_PATCH_VERTICES):
    """
    Read FreeSurfer binary patch file.

    FreeSurfer patch files store vertices with their original surface indices.
    Border vertices (on the cut boundary) have negative indices, interior
    vertices have positive indices.

    Parameters
    ----------
    filepath : str
        Path to patch file (e.g., 'lh.cortex.patch.3d').
    max_vertices : int, optional
        Maximum allowed vertex count (default: 5,000,000).

    Returns
    -------
    vertices : ndarray of shape (N, 3)
        Vertex coordinates.
    original_indices : ndarray of shape (N,)
        Original vertex indices in the full surface (0-based).
    is_border : ndarray of shape (N,) of bool
        True for border vertices (on the patch boundary).

    Notes
    -----
    FreeSurfer patch binary format:
    - Header: 2 big-endian int32 [-1, n_vertices]
    - Per vertex: 1 int32 (signed index) + 3 float32 (x, y, z)
    - Border vertices: negative index (-(idx + 1))
    - Interior vertices: positive index (idx + 1)

    The patch file does NOT contain face information. To get faces,
    use `extract_patch_faces` with the original surface.

    Examples
    --------
    >>> vertices, orig_idx, is_border = read_patch('lh.cortex.patch.3d')
    >>> # Get faces from original surface
    >>> _, orig_faces = load_surface(subject, 'white', 'lh')
    >>> faces = extract_patch_faces(orig_faces, orig_idx)
    """
    with open(filepath, "rb") as fp:
        st = os.fstat(fp.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Patch file must be a regular file.")
        if st.st_size < 8:
            raise ValueError(
                f"Truncated patch file: expected at least 8 header bytes, got {st.st_size}."
            )
        hdr_bytes = fp.read(8)
        if len(hdr_bytes) != 8:
            raise ValueError("Truncated patch file header.")
        header = struct.unpack(">2i", hdr_bytes)
        if header[0] != -1:
            raise ValueError(f"Invalid patch file header: expected -1, got {header[0]}")
        n_vertices = int(header[1])
        if n_vertices < 0 or n_vertices > int(max_vertices):
            raise ValueError(
                f"Invalid patch vertex count: {n_vertices} "
                f"(expected 0 <= n_vertices <= {int(max_vertices)})."
            )

        # Validate file size before allocating/reading vertex payload
        expected_size = 16 * n_vertices
        if st.st_size - 8 < expected_size:
            avail = st.st_size - 8
            raise ValueError(
                f"Truncated patch file: expected {expected_size} bytes of vertex data, "
                f"got {avail} bytes ({avail // 16} complete vertices "
                f"out of {n_vertices})"
            )

        raw_data = fp.read(expected_size)
        if len(raw_data) != expected_size:
            raise ValueError(
                f"Truncated patch file: expected {expected_size} bytes of vertex data, "
                f"got {len(raw_data)} bytes ({len(raw_data) // 16} complete vertices "
                f"out of {n_vertices})"
            )

    # Parse vertex data from pre-read buffer (vectorized zero-copy structured view)
    records = np.frombuffer(raw_data, dtype=_PATCH_RECORD_DTYPE, count=n_vertices)
    raw_idx = records["raw_idx"].astype(np.int64)
    if np.any(raw_idx == 0) or np.any(raw_idx == -(1 << 31)):
        raise ValueError("Invalid patch vertex index record (0 or INT32_MIN).")
    is_border = raw_idx < 0
    original_indices = np.where(is_border, -raw_idx - 1, raw_idx - 1).astype(np.int32)
    vertices = records["xyz"].astype(np.float64)
    if not np.all(np.isfinite(vertices)):
        raise ValueError("Patch file contains non-finite (NaN/Inf) coordinates.")

    return vertices, original_indices, is_border


def write_patch(filepath, vertices, original_indices, is_border=None):
    """
    Write FreeSurfer binary patch file.

    Parameters
    ----------
    filepath : str
        Output path (e.g., 'lh.cortex.flat.patch.3d').
    vertices : ndarray of shape (N, 2) or (N, 3)
        Vertex coordinates. If 2D, z=0 is appended.
    original_indices : ndarray of shape (N,)
        Original vertex indices in the full surface (0-based).
    is_border : ndarray of shape (N,) of bool, optional
        True for border vertices. If None, all vertices are marked as interior.

    Notes
    -----
    FreeSurfer patch binary format:
    - Header: 2 big-endian int32 [-1, n_vertices]
    - Per vertex: 1 int32 (signed index) + 3 float32 (x, y, z)
    - Border vertices: negative index (-(idx + 1))
    - Interior vertices: positive index (idx + 1)

    Examples
    --------
    >>> write_patch('lh.flat.patch.3d', xy_flat, orig_idx, is_border)
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    original_indices = np.asarray(original_indices, dtype=np.int32)

    # Handle 2D input
    if vertices.ndim == 2 and vertices.shape[1] == 2:
        vertices = np.column_stack(
            [vertices, np.zeros(len(vertices), dtype=np.float32)]
        )

    n_vertices = len(vertices)

    if is_border is None:
        is_border = np.zeros(n_vertices, dtype=bool)
    else:
        is_border = np.asarray(is_border, dtype=bool)

    # Convert to int64 before negating so uint32 inputs never wrap around
    idx64 = np.asarray(original_indices, dtype=np.int64)
    raw_idx = np.where(is_border, -(idx64 + 1), idx64 + 1).astype(">i4")

    records = np.empty(n_vertices, dtype=_PATCH_RECORD_DTYPE)
    records["raw_idx"] = raw_idx
    records["xyz"] = np.asarray(vertices, dtype=">f4")

    header = struct.pack(">2i", -1, n_vertices)
    with open(filepath, "wb") as fp:
        fp.write(header)
        fp.write(records.tobytes())


def extract_patch_faces(faces, patch_indices):
    """
    Extract faces for a patch from the original surface.

    Given the original surface faces and the vertex indices in the patch,
    returns faces that have all three vertices in the patch, re-indexed
    to patch-local indices.

    Parameters
    ----------
    faces : ndarray of shape (F, 3)
        Original surface faces.
    patch_indices : ndarray of shape (N,)
        Original vertex indices that are in the patch.

    Returns
    -------
    patch_faces : ndarray of shape (G, 3)
        Faces with vertices re-indexed to patch-local indices (0 to N-1).

    Examples
    --------
    >>> vertices, orig_idx, is_border = read_patch('lh.cortex.patch.3d')
    >>> _, orig_faces = load_surface(subject, 'white', 'lh')
    >>> faces = extract_patch_faces(orig_faces, orig_idx)
    """
    # Handle empty inputs
    if len(faces) == 0 or len(patch_indices) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    faces = np.asarray(faces)
    patch_indices = np.asarray(patch_indices, dtype=np.int64)
    if int(patch_indices.min()) < 0:
        raise ValueError("patch_indices must contain only non-negative vertex indices.")

    # Bound lookup arrays by the surface face index range (never by rogue patch indices)
    max_face_idx = int(faces.max())
    if max_face_idx < 0:
        return np.zeros((0, 3), dtype=np.int32)
    max_idx = max_face_idx + 1
    valid_mask = patch_indices < max_idx
    valid_orig = patch_indices[valid_mask]
    if len(valid_orig) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    in_patch = np.zeros(max_idx, dtype=bool)
    in_patch[valid_orig] = True

    # Filter faces where all 3 vertices are in the patch (vectorized)
    face_mask = in_patch[faces[:, 0]] & in_patch[faces[:, 1]] & in_patch[faces[:, 2]]
    selected_faces = faces[face_mask]

    if len(selected_faces) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    # Build remapping array from original index to patch-local index
    old_to_new = np.full(max_idx, -1, dtype=np.int32)
    old_to_new[valid_orig] = np.flatnonzero(valid_mask).astype(np.int32)

    return old_to_new[selected_faces]


# =============================================================================
# FreeSurfer Color Table LUT & Cortical Parcellation (.annot) I/O
# =============================================================================

# Official FreeSurferColorLUT.txt / colortable_desikan_killiany.txt RGB entries
# (indices 1000..1035 for ctx-lh-* and 2000..2035 for ctx-rh-*).
DESIKAN_KILLIANY_LUT = {
    "unknown": (25, 5, 25),
    "bankssts": (25, 100, 40),
    "caudalanteriorcingulate": (125, 100, 160),
    "caudalmiddlefrontal": (100, 25, 0),
    "corpuscallosum": (120, 70, 50),
    "cuneus": (220, 20, 100),
    "entorhinal": (220, 20, 10),
    "fusiform": (180, 220, 140),
    "inferiorparietal": (220, 60, 220),
    "inferiortemporal": (180, 40, 120),
    "isthmuscingulate": (140, 20, 140),
    "lateraloccipital": (20, 30, 140),
    "lateralorbitofrontal": (35, 75, 50),
    "lingual": (225, 140, 140),
    "medialorbitofrontal": (200, 35, 75),
    "middletemporal": (160, 100, 50),
    "parahippocampal": (20, 220, 60),
    "paracentral": (60, 220, 60),
    "parsopercularis": (220, 180, 140),
    "parsorbitalis": (20, 100, 50),
    "parstriangularis": (220, 60, 20),
    "pericalcarine": (120, 100, 60),
    "postcentral": (220, 20, 20),
    "posteriorcingulate": (220, 180, 220),
    "precentral": (60, 20, 220),
    "precuneus": (160, 140, 180),
    "rostralanteriorcingulate": (80, 20, 140),
    "rostralmiddlefrontal": (75, 50, 125),
    "superiorfrontal": (20, 220, 160),
    "superiorparietal": (20, 180, 140),
    "superiortemporal": (140, 220, 220),
    "supramarginal": (80, 160, 20),
    "frontalpole": (100, 0, 100),
    "temporalpole": (70, 70, 70),
    "transversetemporal": (150, 150, 200),
    "insula": (255, 192, 32),
}

_UNKNOWN_PARCEL_NAMES = {"", "unknown", "none", "???", "unlabeled"}


def read_freesurfer_lut(lut_path=None):
    """Read a FreeSurfer color lookup table (``FreeSurferColorLUT.txt``).

    Starts with the built-in Desikan-Killiany cortical lookup table
    (``FreeSurferColorLUT.txt`` entries 1000..1035 / 2000..2035) and overlays
    entries from ``lut_path`` when provided, or from
    ``$FREESURFER_HOME/FreeSurferColorLUT.txt`` if available.

    Parameters
    ----------
    lut_path : str or os.PathLike, optional
        Explicit path to a FreeSurfer LUT text file. If None, checks
        ``$FREESURFER_HOME/FreeSurferColorLUT.txt`` when present.

    Returns
    -------
    lut : dict of {str: tuple of (int, int, int)}
        Mapping from FreeSurfer structure name to ``(R, G, B)`` integers in
        ``[0, 255]``.
    """
    lut = {}
    for name, rgb in DESIKAN_KILLIANY_LUT.items():
        lut[name] = rgb
        lut[f"ctx-lh-{name}"] = rgb
        lut[f"ctx-rh-{name}"] = rgb

    resolved_path = None
    if lut_path is not None:
        resolved_path = os.fspath(lut_path)
        if not os.path.isfile(resolved_path):
            raise FileNotFoundError(f"FreeSurfer LUT file not found: {resolved_path}")
    else:
        fs_home = os.environ.get("FREESURFER_HOME")
        if fs_home:
            candidate = os.path.join(fs_home, "FreeSurferColorLUT.txt")
            if os.path.isfile(candidate):
                resolved_path = candidate

    if resolved_path is not None:
        with open(resolved_path, "r", encoding="utf-8", errors="replace") as fobj:
            for raw_line in fobj:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    _ = int(parts[0])
                    name = parts[1]
                    r = max(0, min(255, int(parts[2])))
                    g = max(0, min(255, int(parts[3])))
                    b = max(0, min(255, int(parts[4])))
                except ValueError:
                    continue
                lut[name] = (r, g, b)

    return lut


def _lookup_lut_rgb(name, hemi, lut, lut_lower=None):
    """Look up an ``(R, G, B)`` color in a FreeSurfer LUT dictionary."""
    clean = name.strip()
    if not clean:
        return None

    bare = clean
    for prefix in (
        "ctx-lh-",
        "ctx-rh-",
        "ctx_lh_",
        "ctx_rh_",
        "lh.",
        "rh.",
        "lh_",
        "rh_",
    ):
        if bare.lower().startswith(prefix):
            bare = bare[len(prefix) :]
            break

    candidates = []
    if hemi in ("lh", "rh"):
        candidates.extend(
            [
                f"ctx-{hemi}-{bare}",
                f"ctx_{hemi}_{bare}",
                f"ctx-{hemi}-{clean}",
                f"ctx_{hemi}_{clean}",
            ]
        )
    candidates.extend([clean, bare])

    for cand in candidates:
        if cand in lut:
            return lut[cand]

    if lut_lower is not None:
        for cand in candidates:
            rgb = lut_lower.get(cand.lower())
            if rgb is not None:
                return rgb
    return None


def read_freesurfer_annot(filepath, hemi=None, lut=None):
    """Read a FreeSurfer cortical parcellation (``.annot``) file.

    Parses both old-format (v1) and new-format (v2) FreeSurfer ``.annot`` files,
    including sparse structure-index tables such as ``aparc.DKTatlas.annot`` and
    files lacking an embedded color table, while matching colors against the
    FreeSurfer color lookup table (``ctab`` / ``FreeSurferColorLUT.txt``).

    Parameters
    ----------
    filepath : str or os.PathLike
        Path to the FreeSurfer ``.annot`` file (e.g. ``lh.aparc.annot``).
    hemi : {'lh', 'rh'}, optional
        Hemisphere used to resolve ``ctx-{hemi}-*`` LUT names. If None,
        auto-detected from the filename prefix when possible.
    lut : dict of {str: tuple of (int, int, int)}, optional
        Pre-loaded FreeSurfer LUT dictionary from :func:`read_freesurfer_lut`.

    Returns
    -------
    labels : ndarray of int32, shape (n_vertices,)
        Compact parcel index ``0 .. len(parcels) - 1`` per surface vertex, or
        ``-1`` for unlabeled / ``unknown`` vertices.
    parcels : list of dict
        Ordered parcel metadata entries, each containing:
        ``id`` (compact 0-based index), ``annot_index`` (original LUT index),
        ``name`` (structure name), ``rgb`` (``[R, G, B]``), and ``hex``
        (``'#rrggbb'``).
    """
    path_str = os.fspath(filepath)
    if hemi is None:
        base = os.path.basename(path_str).lower()
        if base.startswith("lh."):
            hemi = "lh"
        elif base.startswith("rh."):
            hemi = "rh"

    resolved_lut = lut if lut is not None else read_freesurfer_lut()
    lut_lower = {k.lower(): v for k, v in resolved_lut.items()}

    def _read_i32(fobj, label):
        arr = np.fromfile(fobj, ">i4", 1)
        if arr.size != 1:
            raise ValueError(f"Truncated {label} in annotation file.")
        return int(arr[0])

    with open(path_str, "rb") as fobj:
        st = os.fstat(fobj.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Annotation file must be a regular file.")
        if st.st_size > _MAX_ANNOT_BYTES:
            raise ValueError(
                f"Annotation file too large ({st.st_size} bytes; max {_MAX_ANNOT_BYTES})."
            )
        hdr = np.fromfile(fobj, ">i4", 1)
        if hdr.size == 0:
            raise ValueError("Empty FreeSurfer annotation file.")
        vnum = int(hdr[0])
        if vnum < 0 or vnum > _MAX_ANNOT_VERTICES or 4 + vnum * 8 > st.st_size:
            raise ValueError(f"Invalid vertex count ({vnum}) in annotation file.")

        raw_pairs = np.fromfile(fobj, ">i4", vnum * 2)
        if raw_pairs.size != vnum * 2:
            raise ValueError(
                f"Truncated annotation file: expected {vnum} vertex records."
            )
        pairs = raw_pairs.reshape(vnum, 2)
        vno = pairs[:, 0].astype(np.int64)
        raw_codes = pairs[:, 1].astype(np.int64)
        if vnum > 0 and np.all((vno >= 0) & (vno < vnum)):
            vertex_codes = np.zeros(vnum, dtype=np.int64)
            vertex_codes[vno] = raw_codes
        else:
            vertex_codes = raw_codes.copy()

        ctab_entries = []
        tag_arr = np.fromfile(fobj, ">i4", 1)
        if tag_arr.size > 0 and int(tag_arr[0]) != 0:
            ver_or_n = _read_i32(fobj, "color table header")
            if ver_or_n > 0:
                n_entries = ver_or_n
                if n_entries > _MAX_ANNOT_ENTRIES:
                    raise ValueError(
                        f"Too many color table entries ({n_entries}) in annotation file."
                    )
                orig_len_arr = np.fromfile(fobj, ">i4", 1)
                orig_len = int(orig_len_arr[0]) if orig_len_arr.size > 0 else 0
                if orig_len < 0 or orig_len > st.st_size:
                    raise ValueError("Invalid color table path length.")
                if orig_len > 0:
                    fobj.read(orig_len)
                for idx in range(n_entries):
                    name_len = _read_i32(fobj, "color table name length")
                    if name_len < 0 or name_len > _MAX_ANNOT_NAME_LEN:
                        raise ValueError("Invalid color table entry name length.")
                    raw_name = fobj.read(name_len)
                    name = (
                        raw_name.split(b"\x00", 1)[0]
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    rgbt = np.fromfile(fobj, ">i4", 4)
                    if rgbt.size != 4:
                        raise ValueError("Truncated color table entry in annotation file.")
                    r, g, b, t = (int(x) for x in rgbt)
                    ctab_entries.append((idx, name, r, g, b, t))
            else:
                ctab_version = -ver_or_n
                if ctab_version != 2:
                    raise ValueError(
                        f"Unrecognized .annot color table version ({ctab_version})"
                    )
                _max_index = _read_i32(fobj, "color table max index")
                orig_len = _read_i32(fobj, "color table path length")
                if orig_len < 0 or orig_len > st.st_size:
                    raise ValueError("Invalid color table path length.")
                if orig_len > 0:
                    fobj.read(orig_len)
                entries_to_read = _read_i32(fobj, "color table entry count")
                if entries_to_read < 0 or entries_to_read > _MAX_ANNOT_ENTRIES:
                    raise ValueError(
                        f"Invalid color table entry count ({entries_to_read})."
                    )
                for _ in range(entries_to_read):
                    idx = _read_i32(fobj, "color table entry index")
                    name_len = _read_i32(fobj, "color table name length")
                    if name_len < 0 or name_len > _MAX_ANNOT_NAME_LEN:
                        raise ValueError("Invalid color table entry name length.")
                    raw_name = fobj.read(name_len)
                    name = (
                        raw_name.split(b"\x00", 1)[0]
                        .decode("utf-8", errors="replace")
                        .strip()
                    )
                    rgbt = np.fromfile(fobj, ">i4", 4)
                    if rgbt.size != 4:
                        raise ValueError("Truncated color table entry in annotation file.")
                    r, g, b, t = (int(x) for x in rgbt)
                    ctab_entries.append((idx, name, r, g, b, t))

    parcels = []
    code_to_compact = {}
    unknown_codes = {0}

    for orig_idx, name, r, g, b, t in ctab_entries:
        rc = r & 0xFF
        gc = g & 0xFF
        bc = b & 0xFF
        rgb_code = rc | (gc << 8) | (bc << 16)
        if rgb_code == 0 or name.lower() in _UNKNOWN_PARCEL_NAMES:
            unknown_codes.add(rgb_code)
            continue
        if rgb_code in code_to_compact:
            continue

        lut_rgb = _lookup_lut_rgb(name, hemi, resolved_lut, lut_lower=lut_lower)
        if lut_rgb is not None:
            disp_r, disp_g, disp_b = lut_rgb
        else:
            disp_r, disp_g, disp_b = rc, gc, bc

        compact_id = len(parcels)
        parcels.append(
            {
                "id": compact_id,
                "annot_index": int(orig_idx),
                "name": name,
                "rgb": [int(disp_r), int(disp_g), int(disp_b)],
                "hex": f"#{disp_r:02x}{disp_g:02x}{disp_b:02x}",
            }
        )
        code_to_compact[rgb_code] = compact_id

    # Only infer parcels from raw packed RGB codes when the file has no embedded color table.
    # When an embedded ctab exists, unmatched codes and negative values (-1) remain unlabeled (-1).
    valid_code_mask = vertex_codes > 0
    if not ctab_entries and np.any(valid_code_mask):
        nz_rgb_codes = vertex_codes[valid_code_mask] & 0xFFFFFF
        uniq_codes = np.unique(nz_rgb_codes)
        missing_codes = [
            int(c)
            for c in uniq_codes
            if int(c) not in code_to_compact and int(c) not in unknown_codes
        ]
        if missing_codes:
            rgb_to_name = {}
            pref = f"ctx-{hemi}-" if hemi in ("lh", "rh") else "ctx-lh-"
            for k, v in resolved_lut.items():
                if k.startswith(pref):
                    rgb_to_name[v] = k[len(pref) :]
                elif v not in rgb_to_name:
                    rgb_to_name[v] = k

            for uc in missing_codes:
                ur = uc & 0xFF
                ug = (uc >> 8) & 0xFF
                ub = (uc >> 16) & 0xFF
                if (ur, ug, ub) in ((0, 0, 0), (25, 5, 25)):
                    unknown_codes.add(uc)
                    continue
                inferred_name = rgb_to_name.get(
                    (ur, ug, ub), f"parcel_{len(parcels) + 1}"
                )
                if inferred_name.lower() in _UNKNOWN_PARCEL_NAMES:
                    unknown_codes.add(uc)
                    continue
                compact_id = len(parcels)
                parcels.append(
                    {
                        "id": compact_id,
                        "annot_index": compact_id + 1,
                        "name": inferred_name,
                        "rgb": [int(ur), int(ug), int(ub)],
                        "hex": f"#{ur:02x}{ug:02x}{ub:02x}",
                    }
                )
                code_to_compact[uc] = compact_id

    labels = np.full(vnum, -1, dtype=np.int32)
    if np.any(valid_code_mask) and code_to_compact:
        nz_codes = vertex_codes[valid_code_mask] & 0xFFFFFF
        keys_sorted = np.array(sorted(code_to_compact.keys()), dtype=np.int64)
        vals_sorted = np.array(
            [code_to_compact[int(k)] for k in keys_sorted], dtype=np.int32
        )
        pos = np.searchsorted(keys_sorted, nz_codes)
        pos_clipped = np.minimum(pos, len(keys_sorted) - 1)
        matched = keys_sorted[pos_clipped] == nz_codes
        labels[valid_code_mask] = np.where(matched, vals_sorted[pos_clipped], -1)

    return labels, parcels
