"""FreeSurfer ``mris_flatten`` subprocess wrapper and environment utilities.

This module isolates ``mris_flatten`` execution inside a temporary
``SUBJECTS_DIR`` workspace populated with read-only symlinks to the subject's
original surface files, ensuring that the source FreeSurfer directory is never
modified during flatmap generation. It also re-exports environment validation
and setup helpers from :mod:`._environment`.
"""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

from ._environment import (
    check_freesurfer_environment,
    is_freesurfer_available,
    setup_freesurfer,
)
from .config import (
    _DEFAULT_DILATE,
    _DEFAULT_DISTANCES,
    _DEFAULT_N_ITERATIONS,
    _DEFAULT_PASSES,
    _DEFAULT_SEED,
    _DEFAULT_TOL,
)

__all__ = [
    "check_freesurfer_environment",
    "is_freesurfer_available",
    "run_mris_flatten",
    "setup_freesurfer",
]

_TEMP_DIR_PREFIX = "autoflatten_"
_DEFAULT_THREADS = 16
_SURFACE_SYMLINK_PATTERNS: tuple[str, ...] = (
    "*.white",
    "*.pial",
    "*.inflated",
    "*.sphere",
    "*.sphere.reg",
    "*.smoothwm",
    "*.orig",
    "*.jacobian_white",
    "*.sulc",
    "*.curv",
    "*.thickness",
    "*.area",
    "*.volume",
    "*.avg_curv",
)


def _build_mris_flatten_cmd(
    seed: int | None = None,
    threads: int | None = None,
    distances: Sequence[int] | None = None,
    n: int | None = None,
    dilate: int | None = None,
    passes: int | None = None,
    tol: float | None = None,
    extra_params: Mapping[str, Any] | None = None,
) -> list[str]:
    """Build command-line arguments for ``mris_flatten``.

    Parameters
    ----------
    seed : int or None, default=None
        Random seed passed via ``-seed``. Omitted when ``None``.
    threads : int or None, default=None
        Number of OpenMP threads passed via ``-threads``. Omitted when
        ``None``.
    distances : Sequence[int] or None, default=None
        Two-element sequence ``(dist1, dist2)`` passed via ``-distances``.
        Omitted when ``None``.
    n : int or None, default=None
        Maximum number of optimization iterations passed via ``-n``. Omitted
        when ``None``.
    dilate : int or None, default=None
        Number of surface dilations passed via ``-dilate``. Omitted when
        ``None``.
    passes : int or None, default=None
        Number of flattening passes passed via ``-p``. Omitted when ``None``.
    tol : float or None, default=None
        Convergence tolerance passed via ``-tol``. Omitted when ``None``.
    extra_params : Mapping[str, Any] or None, default=None
        Additional FreeSurfer flags keyed without leading dashes. ``None`` or
        ``True`` appends ``-{key}``, ``False`` omits the flag, ``list`` or
        ``tuple`` appends ``-{key}`` followed by each element, and any other
        value appends ``-{key}`` followed by ``str(value)``.

    Returns
    -------
    list of str
        Argument vector beginning with ``"mris_flatten"``, excluding positional
        input and output patch filenames.

    Notes
    -----
    Only non-``None`` standard options are emitted so callers can rely on
    FreeSurfer's built-in defaults for omitted flags.
    """
    cmd = ["mris_flatten"]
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

    if extra_params:
        for key, value in extra_params.items():
            if value is None:
                cmd.append(f"-{key}")
            elif isinstance(value, bool):
                if value:
                    cmd.append(f"-{key}")
            elif isinstance(value, (list, tuple)):
                cmd.append(f"-{key}")
                cmd.extend(str(item) for item in value)
            else:
                cmd.extend([f"-{key}", str(value)])

    return cmd


def _resolve_subject_dir(subject: str, subjects_dir: str | None = None) -> str:
    """Resolve the path to a FreeSurfer subject's ``surf`` directory.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier.
    subjects_dir : str or None, default=None
        Root FreeSurfer ``SUBJECTS_DIR`` path. When ``None``, falls back to the
        ``SUBJECTS_DIR`` environment variable.

    Returns
    -------
    str
        Validated path to ``{subjects_dir}/{subject}/surf``.

    Raises
    ------
    ValueError
        If ``subjects_dir`` is not provided and ``SUBJECTS_DIR`` is unset or
        empty in the environment.
    FileNotFoundError
        If the resolved ``surf`` directory does not exist on disk.

    Notes
    -----
    Only directory existence is verified here; individual surface files are
    discovered when populating the temporary workspace.
    """
    if subjects_dir is None:
        subjects_dir = os.environ.get("SUBJECTS_DIR")
    if not subjects_dir:
        raise ValueError("SUBJECTS_DIR environment variable not set")
    surf_dir = os.path.join(subjects_dir, subject, "surf")
    if not os.path.isdir(surf_dir):
        raise FileNotFoundError(f"Subject surf directory not found: {surf_dir}")
    return surf_dir


def _create_temp_surf_directory(subject: str, surf_dir: str, temp_root: str) -> str:
    """Create a temporary ``surf`` directory populated with surface symlinks.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier.
    surf_dir : str
        Path to the subject's original ``surf`` directory.
    temp_root : str
        Root directory of the temporary ``SUBJECTS_DIR`` workspace.

    Returns
    -------
    str
        Path to the created ``{temp_root}/{subject}/surf`` directory.

    Notes
    -----
    Creates read-only symbolic links for files matching
    :data:`_SURFACE_SYMLINK_PATTERNS` so ``mris_flatten`` can resolve
    companion FreeSurfer geometry and morphometry files without modifying the
    original subject directory. Symlink creation failures emit a warning and
    continue.
    """
    temp_surf_dir = os.path.join(temp_root, subject, "surf")
    os.makedirs(temp_surf_dir, exist_ok=True)

    linked_count = 0
    for pattern in _SURFACE_SYMLINK_PATTERNS:
        for orig_file in glob.glob(os.path.join(surf_dir, pattern)):
            basename = os.path.basename(orig_file)
            link_path = os.path.join(temp_surf_dir, basename)
            if not os.path.exists(link_path):
                try:
                    os.symlink(os.path.abspath(orig_file), link_path)
                    linked_count += 1
                except OSError as exc:
                    print(f"Warning: Failed to create symlink for {basename}: {exc}")

    print(f"Created temporary surf directory with {linked_count} symlinked files")
    return temp_surf_dir


def _run_command(
    cmd: Sequence[str],
    cwd: str,
    log_path: str,
    env: Mapping[str, str] | None = None,
) -> int:
    """Execute a subprocess command and capture output to a log file.

    Parameters
    ----------
    cmd : Sequence[str]
        Command and argument sequence to execute.
    cwd : str
        Working directory in which to run the command.
    log_path : str
        Destination file path where captured stdout and stderr are written.
    env : Mapping[str, str] or None, default=None
        Optional environment variable mapping for the child process. When
        ``None``, inherits the current process environment.

    Returns
    -------
    int
        Process exit code returned by ``subprocess.run``.

    Notes
    -----
    Stdout is written before stderr to ``log_path`` using UTF-8 encoding, and
    non-zero exit codes are returned to the caller rather than raising
    ``CalledProcessError``.
    """
    print(f"Running command: {' '.join(cmd)}")
    if env and "SUBJECTS_DIR" in env:
        print(f"Using temporary SUBJECTS_DIR: {env['SUBJECTS_DIR']}")

    proc = subprocess.run(
        list(cmd),
        cwd=cwd,
        capture_output=True,
        text=True,
        errors="replace",
        env=env,
        check=False,
    )
    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(proc.stdout)
        log_file.write(proc.stderr)
    return proc.returncode


def _format_default_output_name(
    hemi: str,
    distances: Sequence[int],
    n: int,
    dilate: int,
    passes: int,
    seed: int | None,
) -> str:
    """Format the default output filename for a flattened patch.

    Parameters
    ----------
    hemi : str
        Hemisphere prefix (for example, ``"lh"`` or ``"rh"``).
    distances : Sequence[int]
        Two-element ``(dist1, dist2)`` neighborhood distance parameters.
    n : int
        Maximum iteration count passed via ``-n``.
    dilate : int
        Number of dilation steps passed via ``-dilate``.
    passes : int
        Number of optimization passes passed via ``-p``.
    seed : int or None
        Random seed passed via ``-seed``.

    Returns
    -------
    str
        Filename encoding the solver parameters and ending in
        ``.flat.patch.3d``.

    Notes
    -----
    The ``_passes{passes}`` component is included only when ``passes > 1`` to
    preserve historical FreeSurfer output naming conventions.
    """
    distances_str = f"distances{distances[0]:02d}{distances[1]:02d}"
    output_name = f"{hemi}.autoflatten_{distances_str}_n{n}_dilate{dilate}"
    if passes > 1:
        output_name += f"_passes{passes}"
    output_name += f"_seed{seed}.flat.patch.3d"
    return output_name


def _remove_existing_outputs(paths: Sequence[str]) -> None:
    """Remove pre-existing output artifacts before overwriting.

    Parameters
    ----------
    paths : Sequence[str]
        File paths to delete if they currently exist on disk.

    Notes
    -----
    Missing paths are ignored so optional companion artifacts such as
    ``.out`` files do not trigger errors.
    """
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


def _cleanup_temp_directory(temp_root: str, *, debug: bool) -> None:
    """Clean up or preserve the temporary ``SUBJECTS_DIR`` workspace.

    Parameters
    ----------
    temp_root : str
        Path to the temporary root directory created by ``tempfile.mkdtemp``.
    debug : bool
        If ``True``, preserve ``temp_root`` on disk and print its path for
        inspection instead of deleting it.

    Notes
    -----
    Catches :class:`OSError` during recursive removal and prints a warning
    rather than masking an already completed or failed flattening run.
    """
    if not os.path.exists(temp_root):
        return
    if debug:
        print(f"Debug mode: Preserving temporary directory at {temp_root}")
        return
    try:
        shutil.rmtree(temp_root)
        print(f"Cleaned up temporary directory: {temp_root}")
    except OSError as exc:
        print(f"Warning: Failed to clean up {temp_root}: {exc}")
        print("You may need to manually remove it.")


def run_mris_flatten(
    subject: str,
    hemi: str,
    patch_file: str,
    output_dir: str,
    output_name: str | None = None,
    seed: int | None = _DEFAULT_SEED,
    threads: int | None = _DEFAULT_THREADS,
    distances: Sequence[int] = _DEFAULT_DISTANCES,
    n: int = _DEFAULT_N_ITERATIONS,
    dilate: int = _DEFAULT_DILATE,
    passes: int = _DEFAULT_PASSES,
    tol: float = _DEFAULT_TOL,
    extra_params: Mapping[str, Any] | None = None,
    overwrite: bool = False,
    debug: bool = False,
) -> str:
    """Run FreeSurfer ``mris_flatten`` in an isolated temporary ``SUBJECTS_DIR``.

    Parameters
    ----------
    subject : str
        FreeSurfer subject identifier under ``SUBJECTS_DIR``.
    hemi : str
        Hemisphere name (typically ``"lh"`` or ``"rh"``).
    patch_file : str
        Path to the input 3D surface patch file to flatten.
    output_dir : str
        Directory where the flattened patch, ``.log``, and optional ``.out``
        files are written.
    output_name : str or None, default=None
        Output filename inside ``output_dir``. When ``None``, a descriptive
        name is generated via :func:`_format_default_output_name`.
    seed : int or None, default=0
        Random seed passed via ``-seed``.
    threads : int or None, default=16
        Number of OpenMP threads passed via ``-threads``.
    distances : Sequence[int], default=(15, 80)
        Two-element ``(dist1, dist2)`` neighborhood distance parameters passed
        via ``-distances``.
    n : int, default=200
        Maximum number of optimization iterations passed via ``-n``.
    dilate : int, default=1
        Number of surface dilations passed via ``-dilate``.
    passes : int, default=1
        Number of flattening passes passed via ``-p``.
    tol : float, default=0.005
        Convergence tolerance passed via ``-tol``.
    extra_params : Mapping[str, Any] or None, default=None
        Additional flags forwarded to :func:`_build_mris_flatten_cmd`.
    overwrite : bool, default=False
        If ``True``, delete any existing output files and rerun flattening. If
        ``False`` and the target file already exists, return its path without
        invoking ``mris_flatten``.
    debug : bool, default=False
        If ``True``, preserve the temporary ``SUBJECTS_DIR`` workspace after
        execution for debugging.

    Returns
    -------
    str
        Path to the flattened output patch file in ``output_dir``.

    Raises
    ------
    FileNotFoundError
        If ``patch_file`` does not exist or the subject's ``surf`` directory
        cannot be found under ``SUBJECTS_DIR``.
    ValueError
        If ``SUBJECTS_DIR`` is not set in the environment.
    RuntimeError
        If ``mris_flatten`` exits with a non-zero status code or finishes
        without producing the expected flattened output file.

    Notes
    -----
    FreeSurfer ``mris_flatten`` reads companion surfaces from
    ``$SUBJECTS_DIR/{subject}/surf`` and writes outputs relative to its working
    directory. Running inside a temporary ``SUBJECTS_DIR`` populated with
    symlinks guarantees the original subject directory remains untouched.
    """
    if not os.path.isfile(patch_file):
        raise FileNotFoundError(f"Input patch file not found: {patch_file}")

    original_surf_dir = _resolve_subject_dir(subject)
    os.makedirs(output_dir, exist_ok=True)

    if output_name is None:
        output_name = _format_default_output_name(
            hemi, distances, n, dilate, passes, seed
        )

    final_flat_file = os.path.join(output_dir, output_name)
    final_log_file = os.path.splitext(final_flat_file)[0] + ".log"
    final_out_file = final_flat_file + ".out"

    if os.path.exists(final_flat_file):
        if not overwrite:
            print(f"{final_flat_file} exists, skipping (overwrite=False)")
            return final_flat_file
        _remove_existing_outputs((final_flat_file, final_log_file, final_out_file))

    temp_root = tempfile.mkdtemp(prefix=_TEMP_DIR_PREFIX)
    try:
        temp_surf_dir = _create_temp_surf_directory(
            subject, original_surf_dir, temp_root
        )

        patch_basename = os.path.basename(patch_file)
        temp_patch = os.path.join(temp_surf_dir, patch_basename)
        shutil.copy2(patch_file, temp_patch)
        print(f"Copied patch file to temporary location: {temp_patch}")

        flat_basename = os.path.basename(final_flat_file)
        temp_log = (
            os.path.splitext(os.path.join(temp_surf_dir, flat_basename))[0] + ".log"
        )
        temp_out = os.path.join(temp_surf_dir, flat_basename + ".out")

        cmd = _build_mris_flatten_cmd(
            seed, threads, distances, n, dilate, passes, tol, extra_params
        )
        cmd += [patch_basename, flat_basename]

        env = os.environ.copy()
        env["SUBJECTS_DIR"] = temp_root

        ret = _run_command(cmd, cwd=temp_surf_dir, log_path=temp_log, env=env)

        if ret != 0:
            if os.path.exists(temp_log):
                shutil.copy2(temp_log, final_log_file)
            if os.path.exists(temp_out):
                shutil.copy2(temp_out, final_out_file)
            raise RuntimeError(f"mris_flatten failed (see {final_log_file})")

        src_flat = os.path.join(temp_surf_dir, flat_basename)
        if not os.path.exists(src_flat):
            if os.path.exists(temp_log):
                shutil.copy2(temp_log, final_log_file)
            if os.path.exists(temp_out):
                shutil.copy2(temp_out, final_out_file)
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
        _cleanup_temp_directory(temp_root, debug=debug)
