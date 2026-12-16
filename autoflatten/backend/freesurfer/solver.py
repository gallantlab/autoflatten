"""FreeSurfer ``mris_flatten`` subprocess wrapper and environment utilities."""

from __future__ import annotations

import glob
import os
import re
import shlex
import shutil
import subprocess
import tempfile


def is_freesurfer_available() -> bool:
    """Check if FreeSurfer is installed and accessible."""
    try:
        subprocess.run(
            ["mri_info", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return True
    except (subprocess.SubprocessError, FileNotFoundError):
        return False


def check_freesurfer_environment(verbose: bool = True):
    """Check if FreeSurfer environment is properly set up for ``mris_flatten``.

    Returns
    -------
    tuple[bool, dict]
        ``(is_ok, env_vars)`` where ``env_vars`` contains ``FREESURFER_HOME``
        and ``SUBJECTS_DIR``.
    """
    freesurfer_home = os.environ.get("FREESURFER_HOME")
    subjects_dir = os.environ.get("SUBJECTS_DIR")
    env_vars = {"FREESURFER_HOME": freesurfer_home, "SUBJECTS_DIR": subjects_dir}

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
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0:
            fs_version = result.stdout.strip()
            if verbose:
                print(f"FreeSurfer version: {fs_version}")
            version_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", fs_version)
            if version_match:
                from packaging.version import Version

                version_number = version_match.group(1)
                if Version(version_number) < Version("7.0"):
                    if verbose:
                        print(
                            f"Error: FreeSurfer version {version_number} is below 7.0. "
                            "This tool requires FreeSurfer 7.0 or higher."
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


def setup_freesurfer(freesurfer_home=None, subjects_dir=None) -> bool:
    """Set up FreeSurfer environment variables within a Python session."""
    if freesurfer_home is None:
        freesurfer_home = os.environ.get("FREESURFER_HOME")
        if not freesurfer_home:
            for loc in (
                "/usr/local/freesurfer",
                "/opt/freesurfer",
                "/Applications/freesurfer",
                os.path.expanduser("~/freesurfer"),
            ):
                if os.path.exists(loc):
                    freesurfer_home = loc
                    break

    if not freesurfer_home or not os.path.exists(freesurfer_home):
        print(
            "FreeSurfer installation not found. Please specify the path to FreeSurfer."
        )
        return False

    os.environ["FREESURFER_HOME"] = freesurfer_home

    if subjects_dir is None:
        subjects_dir = os.environ.get("SUBJECTS_DIR")
        if not subjects_dir:
            subjects_dir = os.path.join(freesurfer_home, "subjects")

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

    fs_bin = os.path.join(freesurfer_home, "bin")
    current_path = os.environ.get("PATH", "")
    if fs_bin not in current_path:
        os.environ["PATH"] = f"{fs_bin}:{current_path}"

    fs_setup = os.path.join(freesurfer_home, "SetUpFreeSurfer.sh")
    if os.path.exists(fs_setup):
        try:
            cmd = f"source {shlex.quote(fs_setup)} && env"
            output = subprocess.check_output(cmd, shell=True, executable="/bin/bash")
            for line in output.decode("utf-8").split("\n"):
                if "=" in line:
                    key, value = line.split("=", 1)
                    if key != "SUBJECTS_DIR":
                        os.environ[key] = value
            print(f"FreeSurfer environment set up successfully from {fs_setup}")
        except subprocess.CalledProcessError:
            print(f"Failed to source {fs_setup}, continuing with basic setup")

    try:
        version = subprocess.check_output(
            ["mri_info", "--version"], stderr=subprocess.STDOUT
        )
        print(f"FreeSurfer setup successful: {version.decode('utf-8').strip()}")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("FreeSurfer setup incomplete. Tools may not work correctly.")
        return False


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
    """Build command arguments for ``mris_flatten``."""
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
                cmd.extend([str(v) for v in value])
            else:
                cmd.append(f"-{key}")
                cmd.append(str(value))

    return cmd


def _resolve_subject_dir(subject, subjects_dir=None):
    """Resolve the subject's ``surf`` directory."""
    if subjects_dir is None:
        subjects_dir = os.environ.get("SUBJECTS_DIR")
    if not subjects_dir:
        raise ValueError("SUBJECTS_DIR environment variable not set")
    surf_dir = os.path.join(subjects_dir, subject, "surf")
    if not os.path.isdir(surf_dir):
        raise FileNotFoundError(f"Subject surf directory not found: {surf_dir}")
    return surf_dir


def _create_temp_surf_directory(subject, surf_dir, temp_root):
    """Create temporary ``{temp_root}/{subject}/surf/`` directory with symlinks."""
    temp_surf_dir = os.path.join(temp_root, subject, "surf")
    os.makedirs(temp_surf_dir, exist_ok=True)

    surface_patterns = [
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
    ]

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
    """Run subprocess command and write stdout/stderr to ``log_path``."""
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
    """Run ``mris_flatten`` in an isolated temporary ``SUBJECTS_DIR``."""
    if not os.path.isfile(patch_file):
        raise FileNotFoundError(f"Input patch file not found: {patch_file}")

    original_surf_dir = _resolve_subject_dir(subject)
    os.makedirs(output_dir, exist_ok=True)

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

    if os.path.exists(final_flat_file):
        if not overwrite:
            print(f"{final_flat_file} exists, skipping (overwrite=False)")
            return final_flat_file
        for f in (final_flat_file, final_log_file, final_out_file):
            if os.path.exists(f):
                os.remove(f)

    temp_root = tempfile.mkdtemp(prefix="autoflatten_")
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
