"""Pure FreeSurfer and JSON file I/O utilities for AutoFlatten.

This module provides dependency-light surface, patch, label, annotation,
and JSON reading/writing functions without invoking FreeSurfer binaries or JAX.
"""

from __future__ import annotations

import json
import os
import stat
import struct
from pathlib import Path
from typing import Optional

import nibabel as nib
import numpy as np

_PATCH_RECORD_DTYPE = np.dtype([("raw_idx", ">i4"), ("xyz", ">f4", (3,))])

_MAX_PATCH_VERTICES = 5_000_000
_MAX_ANNOT_BYTES = 128 * 1024 * 1024
_MAX_ANNOT_VERTICES = 5_000_000
_MAX_ANNOT_ENTRIES = 100_000
_MAX_ANNOT_NAME_LEN = 4096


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


def find_base_surface(patch_path: str) -> Optional[str]:
    """Auto-detect the base surface from a patch file path.

    If the patch is in a FreeSurfer directory structure, attempts to find
    the corresponding fiducial or smoothwm surface.

    Parameters
    ----------
    patch_path : str
        Path to the patch file

    Returns
    -------
    str or None
        Path to the base surface, or None if not found
    """
    patch_path_obj = Path(patch_path)

    hemi = None
    name = patch_path_obj.name
    if name.startswith("lh."):
        hemi = "lh"
    elif name.startswith("rh."):
        hemi = "rh"

    if hemi is None:
        return None

    surf_dir = patch_path_obj.parent

    fiducial = surf_dir / f"{hemi}.fiducial"
    if fiducial.exists():
        return str(fiducial)

    smoothwm = surf_dir / f"{hemi}.smoothwm"
    if smoothwm.exists():
        return str(smoothwm)

    return None


def create_patch_file(filename, vertices, faces, vertex_dict, coords=None):
    """Create a FreeSurfer patch file based on vertex and face information.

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
    for verts in vertex_dict.values():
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

    Parameters
    ----------
    filename : str
        Output filename for the patch.
    vertices : array-like
        Array of vertex coordinates with shape ``(n_vertices, 3)``.
    faces : array-like
        Array of face indices with shape ``(n_faces, 3)``.
    keep_indices : array-like of int
        Vertex indices to KEEP in the patch; every other vertex is excluded.
    coords : array-like, optional
        Alternative coordinates to store (e.g. inflated). If None, uses ``vertices``.

    Returns
    -------
    filename : str
        The filename of the created patch file.
    patch_vertices : list
        List of vertices included in the patch file.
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
    """Create a FreeSurfer label file from a list of vertex IDs."""
    header = f"#!ascii label  , from subject {subject} {hemi}"
    coords, _ = load_surface(subject, "inflated", hemi)

    vertex_ids = np.asarray(vertex_ids)
    n_vertices = len(vertex_ids)
    label_data = np.zeros((n_vertices, 5))
    label_data[:, 0] = vertex_ids
    label_data[:, 1:4] = coords[vertex_ids]
    label_data[:, 4] = 1.0

    with open(output_file, "w") as f:
        f.write(header + "\n")
        f.write(str(n_vertices) + "\n")
        np.savetxt(f, label_data, fmt="%d %.6f %.6f %.6f %.6f")

    return output_file


def read_freesurfer_label(label_file):
    """Parse a FreeSurfer label file and extract vertex IDs."""
    vertices = []

    with open(label_file, "r") as f:
        lines = f.readlines()
        header_line_count = 2
        num_vertices = int(lines[1].strip())

        for i in range(header_line_count, len(lines)):
            line = lines[i].strip()
            if line and not line.startswith("#"):
                parts = line.split()
                if len(parts) >= 5:
                    vertex_id = int(float(parts[0]))
                    vertices.append(vertex_id)

    if len(vertices) != num_vertices:
        print(f"Warning: Expected {num_vertices} vertices but found {len(vertices)}")

    return np.array(sorted(vertices))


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
    """Read FreeSurfer binary patch file.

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
    """Write FreeSurfer binary patch file."""
    vertices = np.asarray(vertices, dtype=np.float32)
    original_indices = np.asarray(original_indices, dtype=np.int32)

    if vertices.ndim == 2 and vertices.shape[1] == 2:
        vertices = np.column_stack(
            [vertices, np.zeros(len(vertices), dtype=np.float32)]
        )

    n_vertices = len(vertices)

    if is_border is None:
        is_border = np.zeros(n_vertices, dtype=bool)
    else:
        is_border = np.asarray(is_border, dtype=bool)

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
    """Extract faces for a patch from the original surface."""
    if len(faces) == 0 or len(patch_indices) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    faces = np.asarray(faces)
    patch_indices = np.asarray(patch_indices, dtype=np.int64)
    if int(patch_indices.min()) < 0:
        raise ValueError("patch_indices must contain only non-negative vertex indices.")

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

    face_mask = in_patch[faces[:, 0]] & in_patch[faces[:, 1]] & in_patch[faces[:, 2]]
    selected_faces = faces[face_mask]

    if len(selected_faces) == 0:
        return np.zeros((0, 3), dtype=np.int32)

    old_to_new = np.full(max_idx, -1, dtype=np.int32)
    old_to_new[valid_orig] = np.flatnonzero(valid_mask).astype(np.int32)

    return old_to_new[selected_faces]


# =============================================================================
# FreeSurfer Color Table LUT & Cortical Parcellation (.annot) I/O
# =============================================================================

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
    """Read a FreeSurfer color lookup table (``FreeSurferColorLUT.txt``)."""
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
    """Read a FreeSurfer cortical parcellation (``.annot``) file."""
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
                        raise ValueError(
                            "Truncated color table entry in annotation file."
                        )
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
                        raise ValueError(
                            "Truncated color table entry in annotation file."
                        )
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


# =============================================================================
# JSON I/O
# =============================================================================


def load_json(fn):
    """Load a JSON file and return the content as a dictionary."""
    with open(fn, "r") as f:
        return json.load(f)


def save_json(fn, data, indent=None):
    """Save a dictionary to a JSON file, handling NumPy arrays and scalars."""

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return super().default(obj)

    with open(fn, "w") as f:
        json.dump(data, f, indent=indent, cls=NumpyEncoder)


__all__ = [
    "DESIKAN_KILLIANY_LUT",
    "create_label_file",
    "create_patch_file",
    "create_patch_from_keep",
    "extract_patch_faces",
    "find_base_surface",
    "load_json",
    "load_surface",
    "parse_patch_bytes",
    "read_freesurfer_annot",
    "read_freesurfer_label",
    "read_freesurfer_lut",
    "read_patch",
    "read_surface",
    "save_json",
    "write_patch",
]
