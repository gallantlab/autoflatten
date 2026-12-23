"""FreeSurfer installation discovery, environment validation, and session setup.

This module provides utilities to probe whether FreeSurfer CLI tools are
available, validate ``FREESURFER_HOME``, ``SUBJECTS_DIR``, ``mris_flatten``,
and the installed FreeSurfer version against :data:`_MIN_FREESURFER_VERSION`,
and configure FreeSurfer environment variables within a Python session.

It is strictly JAX-free and decoupled from ``autoflatten.project``.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess

from packaging.version import Version

_MIN_FREESURFER_VERSION = "7.0"
_VERSION_PATTERN = re.compile(r"(\d+\.\d+(?:\.\d+)?)")
_DEFAULT_FREESURFER_LOCATIONS: tuple[str, ...] = (
    "/usr/local/freesurfer",
    "/opt/freesurfer",
    "/Applications/freesurfer",
    "~/freesurfer",
)
_SETUP_SCRIPT_FILENAME = "SetUpFreeSurfer.sh"

__all__ = [
    "check_freesurfer_environment",
    "is_freesurfer_available",
    "setup_freesurfer",
]


def is_freesurfer_available() -> bool:
    """Check if FreeSurfer is installed and accessible.

    Returns
    -------
    bool
        ``True`` if ``mri_info --version`` can be invoked without raising
        ``FileNotFoundError`` or ``subprocess.SubprocessError``; ``False``
        otherwise.

    Notes
    -----
    Probes ``mri_info --version`` with ``check=False`` and captured output so
    only executable availability and subprocess launchability are tested.
    """
    try:
        subprocess.run(
            ["mri_info", "--version"],
            capture_output=True,
            check=False,
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


def _parse_freesurfer_version(version_text: str) -> str | None:
    """Extract the first numeric FreeSurfer version token from CLI output.

    Parameters
    ----------
    version_text : str
        Standard output text returned by ``mri_info --version``.

    Returns
    -------
    str or None
        Extracted ``major.minor`` or ``major.minor.patch`` version string, or
        ``None`` if no matching version pattern is present.

    Notes
    -----
    Matches :data:`_VERSION_PATTERN` against ``version_text``.
    """
    match = _VERSION_PATTERN.search(version_text)
    if match is None:
        return None
    return match.group(1)


def check_freesurfer_environment(
    verbose: bool = True,
) -> tuple[bool, dict[str, str | None]]:
    """Check if FreeSurfer environment is properly set up for ``mris_flatten``.

    Parameters
    ----------
    verbose : bool, default=True
        If ``True``, print diagnostic status, warning, and error messages to
        standard output.

    Returns
    -------
    is_ok : bool
        ``True`` if ``FREESURFER_HOME`` and ``SUBJECTS_DIR`` are set,
        ``mris_flatten`` is on ``PATH``, ``mri_info`` is executable, and any
        parsed FreeSurfer version is at least :data:`_MIN_FREESURFER_VERSION`.
    env_vars : dict of {str: str or None}
        Dictionary containing ``"FREESURFER_HOME"`` and ``"SUBJECTS_DIR"``
        values retrieved from :data:`os.environ`.

    Notes
    -----
    If ``mri_info --version`` exits with a non-zero status or emits text that
    does not match :data:`_VERSION_PATTERN`, the check still succeeds while
    printing a warning when ``verbose=True`` for non-zero exit codes.
    """
    freesurfer_home = os.environ.get("FREESURFER_HOME")
    subjects_dir = os.environ.get("SUBJECTS_DIR")
    env_vars: dict[str, str | None] = {
        "FREESURFER_HOME": freesurfer_home,
        "SUBJECTS_DIR": subjects_dir,
    }

    if not freesurfer_home:
        if verbose:
            print("Error: FREESURFER_HOME environment variable is not set.")
        return False, env_vars

    if not subjects_dir:
        if verbose:
            print("Error: SUBJECTS_DIR environment variable is not set.")
        return False, env_vars

    if shutil.which("mris_flatten") is None:
        if verbose:
            print("Error: mris_flatten not found in PATH.")
        return False, env_vars

    try:
        result = subprocess.run(
            ["mri_info", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            fs_version = result.stdout.strip()
            if verbose:
                print(f"FreeSurfer version: {fs_version}")
            version_number = _parse_freesurfer_version(fs_version)
            if version_number is not None and (
                Version(version_number) < Version(_MIN_FREESURFER_VERSION)
            ):
                if verbose:
                    print(
                        f"Error: FreeSurfer version {version_number} is below "
                        f"{_MIN_FREESURFER_VERSION}. "
                        f"This tool requires FreeSurfer {_MIN_FREESURFER_VERSION} "
                        "or higher."
                    )
                return False, env_vars
        elif verbose:
            print(
                "Warning: Could not determine FreeSurfer version, "
                "but commands are available."
            )
    except FileNotFoundError:
        if verbose:
            print(
                "Error: mri_info not found in PATH. "
                "FreeSurfer may not be properly installed."
            )
        return False, env_vars

    return True, env_vars


def _discover_freesurfer_home(freesurfer_home: str | None) -> str | None:
    """Resolve the FreeSurfer installation root directory.

    Parameters
    ----------
    freesurfer_home : str or None
        Explicit candidate path provided by the caller, or ``None`` to fall
        back to environment and standard installation paths.

    Returns
    -------
    str or None
        Explicit ``freesurfer_home`` if provided, otherwise the
        ``FREESURFER_HOME`` environment variable if non-empty, otherwise the
        first existing expanded path in :data:`_DEFAULT_FREESURFER_LOCATIONS`,
        or ``None`` if no candidate is found.

    Notes
    -----
    Tilde prefixes in :data:`_DEFAULT_FREESURFER_LOCATIONS` are expanded with
    :func:`os.path.expanduser` at discovery time.
    """
    if freesurfer_home is not None:
        return freesurfer_home

    env_home = os.environ.get("FREESURFER_HOME")
    if env_home:
        return env_home

    for location in _DEFAULT_FREESURFER_LOCATIONS:
        expanded = os.path.expanduser(location)
        if os.path.exists(expanded):
            return expanded

    return None


def _source_setup_script(fs_setup_path: str) -> None:
    """Source ``SetUpFreeSurfer.sh`` in bash and apply exported variables.

    Parameters
    ----------
    fs_setup_path : str
        Path to an existing ``SetUpFreeSurfer.sh`` shell script.

    Notes
    -----
    Runs ``source <script> && env`` under ``/bin/bash`` via
    :func:`subprocess.check_output` and updates :data:`os.environ` with all
    resulting ``KEY=VALUE`` entries except ``SUBJECTS_DIR`` so an explicit or
    already-configured subjects directory is preserved. Failures raising
    :class:`subprocess.CalledProcessError` are caught and logged to stdout.
    """
    cmd = f"source {shlex.quote(fs_setup_path)} && env"
    try:
        output = subprocess.check_output(cmd, shell=True, executable="/bin/bash")
    except subprocess.CalledProcessError:
        print(f"Failed to source {fs_setup_path}, continuing with basic setup")
        return

    for line in output.decode("utf-8").split("\n"):
        if "=" in line:
            key, value = line.split("=", 1)
            if key != "SUBJECTS_DIR":
                os.environ[key] = value
    print(f"FreeSurfer environment set up successfully from {fs_setup_path}")


def setup_freesurfer(
    freesurfer_home: str | None = None,
    subjects_dir: str | None = None,
) -> bool:
    """Set up FreeSurfer environment variables within a Python session.

    Parameters
    ----------
    freesurfer_home : str or None, default=None
        Path to the FreeSurfer installation directory. When ``None``, checks
        ``FREESURFER_HOME`` in :data:`os.environ` and then standard locations
        in :data:`_DEFAULT_FREESURFER_LOCATIONS`.
    subjects_dir : str or None, default=None
        Path to the FreeSurfer ``SUBJECTS_DIR``. When ``None``, uses the
        existing ``SUBJECTS_DIR`` environment variable or defaults to
        ``<freesurfer_home>/subjects``.

    Returns
    -------
    bool
        ``True`` if FreeSurfer was located, configured, and ``mri_info
        --version`` executed cleanly; ``False`` otherwise.

    Notes
    -----
    Mutates :data:`os.environ` in place (``FREESURFER_HOME``, ``SUBJECTS_DIR``,
    ``PATH``, and variables exported by ``SetUpFreeSurfer.sh`` excluding
    ``SUBJECTS_DIR``). Missing ``SUBJECTS_DIR`` directories are created on
    disk while catching :class:`OSError` without aborting setup.
    """
    resolved_home = _discover_freesurfer_home(freesurfer_home)
    if not resolved_home or not os.path.exists(resolved_home):
        print(
            "FreeSurfer installation not found. Please specify the path to FreeSurfer."
        )
        return False

    os.environ["FREESURFER_HOME"] = resolved_home

    resolved_subjects_dir = subjects_dir
    if resolved_subjects_dir is None:
        resolved_subjects_dir = os.environ.get("SUBJECTS_DIR")
        if not resolved_subjects_dir:
            resolved_subjects_dir = os.path.join(resolved_home, "subjects")

    if not os.path.exists(resolved_subjects_dir):
        print(
            f"Warning: Subjects directory {resolved_subjects_dir} "
            "does not exist. Creating it..."
        )
        try:
            os.makedirs(resolved_subjects_dir, exist_ok=True)
        except OSError as exc:
            print(f"Failed to create subjects directory: {exc}")

    os.environ["SUBJECTS_DIR"] = resolved_subjects_dir
    print(f"Using subjects directory: {resolved_subjects_dir}")

    fs_bin = os.path.join(resolved_home, "bin")
    current_path = os.environ.get("PATH", "")
    path_entries = current_path.split(os.pathsep) if current_path else []
    if fs_bin not in path_entries:
        os.environ["PATH"] = (
            f"{fs_bin}{os.pathsep}{current_path}" if current_path else fs_bin
        )

    fs_setup = os.path.join(resolved_home, _SETUP_SCRIPT_FILENAME)
    if os.path.exists(fs_setup):
        _source_setup_script(fs_setup)

    try:
        version = subprocess.check_output(
            ["mri_info", "--version"], stderr=subprocess.STDOUT
        )
        print(f"FreeSurfer setup successful: {version.decode('utf-8').strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("FreeSurfer setup incomplete. Tools may not work correctly.")
        return False
