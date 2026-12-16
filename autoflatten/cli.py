#!/usr/bin/env python
"""
Automatic Surface Flattening Pipeline

This script implements a pipeline for automatic flattening of cortical surfaces
using medial wall and cut vertices from fsaverage mapped to a target subject.

CLI Structure:
    autoflatten /path/to/subject          - Full pipeline: project + flatten (default)
    autoflatten edit /path/to/subject     - Interactively inspect and edit cuts/patches in browser
    autoflatten project /path/to/subject  - Projection only: creates patch file
    autoflatten flatten PATCH_FILE        - Flattening only: flattens existing patch
    autoflatten report TARGET             - Generate interactive HTML QC report
    autoflatten plot-projection PATCH     - Visualize projection (3D surface with cuts)
    autoflatten plot-flatmap FLAT_PATCH   - Visualize flattened surface
    autoflatten render-snapshots NPZ      - Render animation frames from snapshots
"""

import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from autoflatten.config import fsaverage_cut_template
from autoflatten.core import (
    ensure_continuous_cuts,
    fill_holes_in_patch,
    map_cuts_to_subject,
    refine_cuts_with_geodesic,
)
from autoflatten.freesurfer import create_patch_file, load_surface
from autoflatten.logging import restore_logging, setup_logging
from autoflatten.report import create_report
from autoflatten.utils import load_json
from autoflatten.viz import plot_patch, plot_projection


def _build_backend_kwargs(args, n_jobs=None, subject=None):
    """Build kwargs dict for the selected flattening backend.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed CLI arguments.
    n_jobs : int, optional
        Number of parallel jobs (pyflatten). Defaults to args.n_cores.
    subject : str, optional
        Subject name (freesurfer backend only).

    Returns
    -------
    dict
        Keyword arguments for the backend.
    """
    explicit_n_jobs = n_jobs
    if n_jobs is None:
        n_jobs = args.n_cores

    backend_kwargs = {}
    if args.backend == "pyflatten":
        # --k-ring / --n-neighbors default to None so --fast can supply its own
        # values without clobbering an explicit user choice. None must never reach
        # config.kring.n_neighbors_per_ring itself -- there, None means "use all
        # neighbors" (no angular sampling), a much slower and different behavior.
        k_ring = args.k_ring if args.k_ring is not None else 7
        if args.n_neighbors is not None:
            n_neighbors = args.n_neighbors
        else:
            n_neighbors = 6 if args.fast else 12
        n_coarse_steps = 7 if args.fast else None
        backend_kwargs.update(
            {
                "k_ring": k_ring,
                "n_neighbors_per_ring": n_neighbors,
                "skip_phases": args.skip_phase,
                "skip_spring_smoothing": args.skip_spring_smoothing,
                "skip_neg_area": args.skip_neg_area,
                "neg_area": args.neg_area,
                "init_method": args.init_method,
                "n_coarse_steps": n_coarse_steps,
                "config_path": args.pyflatten_config,
                "n_jobs": n_jobs,
                "cache_distances": args.debug_save_distances,
                "print_every": args.print_every,
                "snapshot_path": args.save_snapshots,
                "snapshot_every": (
                    args.snapshot_every if args.snapshot_every is not None else 10
                ),
                "coarse_to_fine": args.coarse_to_fine,
                "fast": args.fast,
            }
        )
    elif args.backend == "freesurfer":
        backend_kwargs.update(
            {
                "seed": args.seed
                if args.seed is not None
                else random.randint(0, 99999),
                "threads": args.nthreads,
                "distances": tuple(args.distances) if args.distances else (15, 80),
                "n": args.n_iterations,
                "dilate": args.dilate,
                "passes": args.passes,
                "tol": args.tol,
                "debug": args.debug,
            }
        )
        if subject is not None:
            backend_kwargs["subject"] = subject
    elif args.backend == "riga":
        ignored_flags = []
        for attr, flag in (
            ("k_ring", "--k-ring"),
            ("n_neighbors", "--n-neighbors"),
            ("init_method", "--init"),
            ("neg_area", "--neg-area"),
            ("coarse_to_fine", "--coarse-to-fine"),
            ("print_every", "--print-every"),
            ("skip_phase", "--skip-phase"),
            ("skip_spring_smoothing", "--skip-spring-smoothing"),
            ("skip_neg_area", "--skip-neg-area"),
            ("pyflatten_config", "--pyflatten-config"),
            ("debug_save_distances", "--debug-save-distances"),
        ):
            val = getattr(args, attr, None)
            if val:
                ignored_flags.append(flag)
        if ignored_flags:
            warnings.warn(
                f"Ignoring pyflatten-only flag(s) with --backend riga: "
                f"{', '.join(ignored_flags)}. Use --riga-config for RIGA options.",
                UserWarning,
                stacklevel=2,
            )
        snap_every = getattr(args, "snapshot_every", None)
        if explicit_n_jobs is not None:
            riga_n_jobs = explicit_n_jobs
        elif (
            getattr(args, "_n_cores_explicit", False) is True
            or getattr(args, "n_cores", -1) != -1
        ):
            riga_n_jobs = args.n_cores
        else:
            riga_n_jobs = None
        backend_kwargs.update(
            {
                "config_path": getattr(args, "riga_config", None),
                "fast": getattr(args, "fast", False),
                "n_jobs": riga_n_jobs,
                "snapshot_path": getattr(args, "save_snapshots", None),
                "snapshot_every": snap_every if snap_every is not None else 1,
            }
        )
    return backend_kwargs


def check_freesurfer_environment():
    """
    Check if FreeSurfer environment is properly set up (needed for ``--backend freesurfer``).

    Returns
    -------
    bool
        True if FreeSurfer environment is properly set up, False otherwise
    dict
        Environment variables including FREESURFER_HOME and SUBJECTS_DIR
    """
    # Check if FREESURFER_HOME and SUBJECTS_DIR are set
    freesurfer_home = os.environ.get("FREESURFER_HOME")
    subjects_dir = os.environ.get("SUBJECTS_DIR")

    env_vars = {"FREESURFER_HOME": freesurfer_home, "SUBJECTS_DIR": subjects_dir}

    if not freesurfer_home:
        print("Error: FREESURFER_HOME environment variable is not set.")
        return False, env_vars

    if not subjects_dir:
        print("Error: SUBJECTS_DIR environment variable is not set.")
        return False, env_vars

    # Check if mris_flatten is available (needed for freesurfer backend)
    if shutil.which("mris_flatten") is None:
        print("Error: mris_flatten not found in PATH.")
        return False, env_vars

    # Try to get FreeSurfer version to verify installation
    try:
        result = subprocess.run(
            ["mri_info", "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if result.returncode == 0:
            fs_version = result.stdout.strip()
            print(f"FreeSurfer version: {fs_version}")

            # Extract version number using regex
            version_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", fs_version)
            if version_match:
                from packaging.version import Version

                version_number = version_match.group(1)
                try:
                    if Version(version_number) < Version("7.0"):
                        raise ValueError(
                            f"FreeSurfer version {version_number} is below 7.0. "
                            "This tool requires FreeSurfer 7.0 or higher."
                        )
                except ValueError as e:
                    print(f"Error: {str(e)}")
                    return False, env_vars
        else:
            print(
                "Warning: Could not determine FreeSurfer version, "
                "but commands are available."
            )
    except FileNotFoundError:
        print(
            "Error: mri_info not found in PATH. "
            "FreeSurfer may not be properly installed."
        )
        return False, env_vars

    return True, env_vars


def run_projection(
    subject_dir,
    hemi,
    output_dir,
    template_file=None,
    overwrite=False,
    refine_geodesic=False,
    verbose=True,
):
    """
    Run the projection phase to create a patch file.

    Parameters
    ----------
    subject_dir : str
        Path to the FreeSurfer subject directory
    hemi : str
        Hemisphere ('lh' or 'rh')
    output_dir : str
        Directory to save output files
    template_file : str, optional
        Path to the template file containing cut definitions
    overwrite : bool
        Whether to overwrite existing files
    refine_geodesic : bool
        Whether to refine cuts using geodesic shortest paths
    verbose : bool
        Whether to print progress messages

    Returns
    -------
    str
        Path to the created patch file
    """
    subject = Path(subject_dir).name
    subjects_dir = str(Path(os.path.abspath(subject_dir)).parent)
    patch_file = os.path.join(output_dir, f"{hemi}.autoflatten.patch.3d")
    log_base = os.path.join(output_dir, f"{hemi}.autoflatten.projection")

    if os.path.exists(patch_file) and not overwrite:
        if verbose:
            print(
                f"Patch file {patch_file} already exists, skipping (use --overwrite to force)"
            )
        return patch_file

    # Setup logging - all print() output goes to both console and log file
    # Log file will be created at log_base + ".log"
    original_stdout, log_file = setup_logging(log_base, verbose=verbose)
    start_time = time.time()

    try:
        # Header
        print("Autoflatten Projection Log")
        print("=" * 60)
        print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        print(f"Subject: {subject}")
        print(f"Hemisphere: {hemi}")
        print(f"Subject directory: {subject_dir}")
        print(f"Output directory: {output_dir}")

        # Get cuts template
        print("\nTemplate Loading")
        print("-" * 16)
        if template_file is None:
            template_file = fsaverage_cut_template
        print(f"Template file: {template_file}")
        template_data = load_json(template_file)

        vertex_dict = {}
        prefix = f"{hemi}_"
        for key, value in template_data.items():
            if key.startswith(prefix):
                new_key = key[len(prefix) :]
                vertex_dict[new_key] = np.array(value)
                print(f"  {new_key}: {len(value)} vertices")

        # Map cuts to target subject
        print("\nCut Mapping (sphere.reg KDTree)")
        print("-" * 28)
        step_start = time.time()
        vertex_dict_mapped = map_cuts_to_subject(
            vertex_dict, subject, hemi, subjects_dir=subjects_dir
        )
        step_elapsed = time.time() - step_start
        print(f"Mapping completed in {step_elapsed:.2f}s")
        for key, vertices in vertex_dict_mapped.items():
            orig_count = len(vertex_dict.get(key, []))
            mapped_count = len(vertices)
            print(f"  {key}: {orig_count} -> {mapped_count} vertices")

        # Load inflated surface once and reuse across continuity check, hole fill, and patch creation
        pts, polys = load_surface(subject, "inflated", hemi, subjects_dir=subjects_dir)

        # Ensure cuts are continuous
        print("\nContinuity Fixing")
        print("-" * 17)
        step_start = time.time()
        vertex_dict_fixed = ensure_continuous_cuts(
            vertex_dict_mapped.copy(),
            subject,
            hemi,
            subjects_dir=subjects_dir,
            pts_inflated=pts,
            polys=polys,
        )
        step_elapsed = time.time() - step_start
        print(f"Continuity fixing completed in {step_elapsed:.2f}s")
        for key, vertices in vertex_dict_fixed.items():
            pre_count = len(vertex_dict_mapped.get(key, []))
            post_count = len(vertices)
            if post_count != pre_count:
                print(
                    f"  {key}: {pre_count} -> {post_count} vertices "
                    f"(added {post_count - pre_count})"
                )
            else:
                print(f"  {key}: {post_count} vertices (no changes)")

        # Optionally refine with geodesic paths
        if refine_geodesic:
            print("\nGeodesic Refinement")
            print("-" * 19)
            step_start = time.time()
            vertex_dict_refined = refine_cuts_with_geodesic(
                vertex_dict_fixed,
                subject,
                hemi,
                medial_wall_vertices=vertex_dict_fixed.get("mwall"),
                subjects_dir=subjects_dir,
                pts_inflated=pts,
                polys=polys,
            )
            step_elapsed = time.time() - step_start
            print(f"Geodesic refinement completed in {step_elapsed:.2f}s")
            for key, vertices in vertex_dict_refined.items():
                pre_count = len(vertex_dict_fixed.get(key, []))
                post_count = len(vertices)
                if post_count != pre_count:
                    print(f"  {key}: {pre_count} -> {post_count} vertices")
                else:
                    print(f"  {key}: {post_count} vertices (unchanged)")
            vertex_dict_fixed = vertex_dict_refined
        else:
            print("\nGeodesic Refinement")
            print("-" * 19)
            print(
                "Skipped (continuity-only is the default; use --refine-geodesic to enable)"
            )

        # Subject surface data
        print("\nPatch Creation")
        print("-" * 14)
        print(f"Surface loaded: {len(pts)} vertices, {len(polys)} faces")

        # Fill holes in patch (detect and exclude hole boundary vertices)
        print("\nHole Filling")
        print("-" * 12)
        step_start = time.time()
        excluded_vertices = set()
        for vertices in vertex_dict_fixed.values():
            excluded_vertices.update(int(v) for v in vertices)

        hole_vertices = fill_holes_in_patch(polys, excluded_vertices)
        step_elapsed = time.time() - step_start
        if hole_vertices:
            print(f"Filled {len(hole_vertices)} hole boundary vertices")
            vertex_dict_fixed["_hole_fill"] = np.array(list(hole_vertices))
        else:
            print("No holes detected")
        print(f"Hole filling completed in {step_elapsed:.2f}s")

        # Create patch file
        print("\nPatch File Creation")
        print("-" * 19)
        step_start = time.time()
        patch_file, patch_vertices = create_patch_file(
            patch_file, pts, polys, vertex_dict_fixed
        )
        step_elapsed = time.time() - step_start

        # Log patch statistics
        total_excluded = sum(len(v) for v in vertex_dict_fixed.values())
        n_patch_vertices = len(patch_vertices)
        print(f"Patch creation completed in {step_elapsed:.2f}s")
        print(f"  Total surface vertices: {len(pts)}")
        print(f"  Excluded vertices (cuts + medial wall): {total_excluded}")
        print(f"  Patch vertices: {n_patch_vertices}")
        print(f"  Output file: {patch_file}")

        print("\nRESULT")
        print("-" * 6)
        print(f"Patch file created: {patch_file}")
        print(f"Log file: {log_base}.log")

        # Footer
        elapsed = time.time() - start_time
        print()
        print("=" * 60)
        print(f"Total time: {elapsed:.2f} seconds")
        print(f"Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    finally:
        restore_logging(original_stdout, log_file)

    return patch_file


def run_flatten_backend(
    patch_path,
    surface_path,
    output_path,
    backend_name=None,
    verbose=True,
    **backend_kwargs,
):
    """
    Run flattening using the specified backend.

    Parameters
    ----------
    patch_path : str
        Path to the input patch file
    surface_path : str
        Path to the base surface file
    output_path : str
        Path for the output flat patch file
    backend_name : str, optional
        Backend name ('pyflatten', 'riga', or 'freesurfer'). If None, uses default.
    verbose : bool
        Whether to print progress messages
    **backend_kwargs
        Additional arguments passed to the backend

    Returns
    -------
    str
        Path to the output flat patch file
    """
    from autoflatten.backends import get_backend, get_default_backend

    if backend_name:
        backend = get_backend(backend_name)
    else:
        backend = get_default_backend()

    if verbose:
        print(f"Using {backend.name} backend for flattening")

    return backend.flatten(
        patch_path=patch_path,
        surface_path=surface_path,
        output_path=output_path,
        verbose=verbose,
        **backend_kwargs,
    )


def _resolve_backend_name(backend_name=None):
    """Resolve the actual flattening backend name."""
    from autoflatten.backends import get_backend, get_default_backend

    try:
        backend = get_backend(backend_name) if backend_name else get_default_backend()
        return backend.name
    except Exception:
        return backend_name or "unknown"


def process_hemisphere(
    subject_dir,
    hemi,
    output_dir,
    template_file=None,
    run_flatten=True,
    overwrite=False,
    refine_geodesic=False,
    backend=None,
    verbose=True,
    run_report=True,
    base_surface=None,
    run_plot=None,
    **backend_kwargs,
):
    """
    Process a single hemisphere through the full pipeline.

    Parameters
    ----------
    subject_dir : str
        Path to the FreeSurfer subject directory
    hemi : str
        Hemisphere ('lh' or 'rh')
    output_dir : str
        Directory to save output files
    template_file : str, optional
        Path to template file
    run_flatten : bool
        Whether to run flattening after projection
    overwrite : bool
        Whether to overwrite existing files
    refine_geodesic : bool
        Whether to refine cuts with geodesic paths
    backend : str, optional
        Backend name for flattening
    verbose : bool
        Print progress messages
    run_report : bool
        Whether to generate an HTML QC report for this hemisphere (default: True)
    base_surface : str, optional
        Path to base surface file for flattening. If None, auto-detects
        {hemi}.fiducial or {hemi}.smoothwm in the subject's surf/ directory.
    run_plot : bool, optional
        Deprecated alias for ``run_report``. If provided, overrides ``run_report``.
    **backend_kwargs
        Additional arguments for the backend

    Returns
    -------
    dict
        Results including patch_file, flat_file, surface_path, backend,
        elapsed_time, and report_file paths
    """
    if run_plot is not None:
        run_report = run_plot

    subject = Path(subject_dir).name
    if verbose:
        print(f"\nProcessing {hemi} hemisphere for subject {subject}")
    start_time = time.time()

    result = {
        "subject": subject,
        "hemi": hemi,
    }

    # Run projection
    patch_file = run_projection(
        subject_dir=subject_dir,
        hemi=hemi,
        output_dir=output_dir,
        template_file=template_file,
        overwrite=overwrite,
        refine_geodesic=refine_geodesic,
        verbose=verbose,
    )
    result["patch_file"] = patch_file

    resolved_backend = "projection"
    surface_path = None
    flat_file = None

    # Run flattening if requested
    if run_flatten:
        # Determine surface path
        if base_surface:
            surface_path = base_surface
            if not os.path.exists(surface_path):
                raise FileNotFoundError(
                    f"Base surface not found: {surface_path}\n"
                    "Please provide a valid path with --base-surface."
                )
        else:
            surf_dir = os.path.join(subject_dir, "surf")
            surface_path = os.path.join(surf_dir, f"{hemi}.fiducial")
            if not os.path.exists(surface_path):
                surface_path = os.path.join(surf_dir, f"{hemi}.smoothwm")
            if not os.path.exists(surface_path):
                raise FileNotFoundError(
                    f"Base surface not found. Looked for:\n"
                    f"  - {os.path.join(surf_dir, f'{hemi}.fiducial')}\n"
                    f"  - {os.path.join(surf_dir, f'{hemi}.smoothwm')}\n"
                    "Please provide a valid path with --base-surface."
                )

        # Determine output path
        flat_file = os.path.join(output_dir, f"{hemi}.autoflatten.flat.patch.3d")
        resolved_backend = _resolve_backend_name(backend)

        if os.path.exists(flat_file) and not overwrite:
            if verbose:
                print(
                    f"Flat file {flat_file} exists, skipping (use --overwrite to force)"
                )
        else:
            flat_file = run_flatten_backend(
                patch_path=patch_file,
                surface_path=surface_path,
                output_path=flat_file,
                backend_name=backend,
                verbose=verbose,
                **backend_kwargs,
            )

        result["flat_file"] = flat_file
        result["surface_path"] = surface_path
        result["backend"] = resolved_backend
        result["backend_params"] = dict(backend_kwargs)

    elapsed_time = time.time() - start_time
    result["elapsed_time"] = elapsed_time

    if run_report:
        report_name = (
            f"{hemi}.autoflatten.report.html"
            if run_flatten
            else f"{hemi}.autoflatten.projection.report.html"
        )
        report_file = os.path.join(output_dir, report_name)
        try:
            create_report(
                output_path=report_file,
                subject=subject,
                subject_dir=subject_dir,
                patch_path=patch_file,
                flat_patch_path=flat_file,
                base_surface_path=surface_path,
                hemi=hemi,
                backend=resolved_backend,
                backend_params=backend_kwargs if run_flatten else None,
                elapsed_time=elapsed_time,
                overwrite=True,
                verbose=verbose,
            )
            if verbose:
                print(f"Generated HTML QC report: {report_file}")
        except Exception as e:
            print(f"Warning: Failed to generate HTML report: {e}")
            report_file = None
        result["report_file"] = report_file

    if verbose:
        print(f"Completed {hemi} hemisphere in {elapsed_time:.2f} seconds")

    return result


# =============================================================================
# CLI Commands
# =============================================================================


def cmd_run_full_pipeline(args):
    """Run the full pipeline: projection + flattening."""
    print("Starting Autoflatten Pipeline...")

    # Check FreeSurfer environment (needed only for --backend freesurfer)
    if args.backend == "freesurfer":
        fs_check, env_vars = check_freesurfer_environment()
        if not fs_check:
            print("FreeSurfer environment is not properly set up. Exiting.")
            return 1

    # Resolve subject directory
    subject_dir = os.path.abspath(args.subject_dir)
    if not os.path.isdir(subject_dir):
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1

    subject = Path(subject_dir).name
    print(f"Subject: {subject}")
    print(f"Subject directory: {subject_dir}")

    # Set output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(subject_dir, "surf")
        print(f"Warning: No --output-dir specified. Using: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Determine hemispheres
    if args.hemispheres == "both":
        hemispheres = ["lh", "rh"]
    else:
        hemispheres = [args.hemispheres]

    print(f"Processing hemispheres: {', '.join(hemispheres)}")

    # Determine cores per hemisphere
    n_cores = args.n_cores
    if args.parallel and len(hemispheres) > 1:
        if n_cores > 0:
            # Split cores between hemispheres when running in parallel
            n_cores_per_hemi = max(1, n_cores // 2)
            print(
                f"Parallel mode: {n_cores} cores split to {n_cores_per_hemi} per hemisphere"
            )
        else:
            total_cpus = os.cpu_count() or 2
            n_cores_per_hemi = max(1, total_cpus // len(hemispheres))
            print(
                f"Parallel mode: {total_cpus} detected cores split to "
                f"{n_cores_per_hemi} per hemisphere"
            )
    else:
        n_cores_per_hemi = (
            n_cores
            if (getattr(args, "_n_cores_explicit", False) is True or n_cores != -1)
            else None
        )

    backend_kwargs = _build_backend_kwargs(args, n_jobs=n_cores_per_hemi)

    # Per-hemisphere snapshot paths to avoid overwrites when processing both
    def _hemi_kwargs(hemi, extra=None):
        kw = dict(backend_kwargs)
        if len(hemispheres) > 1 and kw.get("snapshot_path") is not None:
            base, ext = os.path.splitext(kw["snapshot_path"])
            kw["snapshot_path"] = f"{base}_{hemi}{ext}"
        if extra:
            kw.update(extra)
        return kw

    results = {}

    # Process hemispheres (generate one unified HTML report afterwards)
    if args.parallel and len(hemispheres) > 1:
        print("Processing hemispheres in parallel")
        with ProcessPoolExecutor(max_workers=len(hemispheres)) as executor:
            future_to_hemi = {
                executor.submit(
                    process_hemisphere,
                    subject_dir,
                    hemi,
                    output_dir,
                    args.template_file,
                    True,  # run_flatten
                    args.overwrite,
                    args.refine_geodesic,
                    args.backend,
                    True,  # verbose
                    False,  # run_report (generated once below for all hemispheres)
                    None,  # base_surface (auto-detect)
                    **_hemi_kwargs(hemi, {"tqdm_position": idx}),
                ): hemi
                for idx, hemi in enumerate(hemispheres)
            }
            for future in future_to_hemi:
                hemi = future_to_hemi[future]
                try:
                    results[hemi] = future.result()
                except Exception as e:
                    print(f"Error processing {hemi} hemisphere: {e}")
                    traceback.print_exc()
    else:
        for hemi in hemispheres:
            try:
                results[hemi] = process_hemisphere(
                    subject_dir,
                    hemi,
                    output_dir,
                    args.template_file,
                    True,  # run_flatten
                    args.overwrite,
                    args.refine_geodesic,
                    args.backend,
                    True,  # verbose
                    False,  # run_report (generated once below for all hemispheres)
                    None,  # base_surface (auto-detect)
                    **_hemi_kwargs(hemi),
                )
            except Exception:
                print(f"Error processing {hemi} hemisphere:")
                traceback.print_exc()
                return 1

    # Generate HTML QC report (combined when processing both hemispheres)
    report_file = None
    if not getattr(args, "no_report", False) and results:
        hemi_specs = []
        for hemi in hemispheres:
            if hemi in results:
                res = results[hemi]
                hemi_specs.append(
                    {
                        "hemi": hemi,
                        "patch_path": res.get("patch_file"),
                        "flat_patch_path": res.get("flat_file"),
                        "base_surface_path": res.get("surface_path"),
                        "subject_dir": subject_dir,
                        "backend": res.get("backend", args.backend),
                        "backend_params": res.get("backend_params"),
                        "elapsed_time": res.get("elapsed_time"),
                    }
                )
        if hemi_specs:
            report_name = (
                "autoflatten_report.html"
                if len(hemispheres) > 1
                else f"{hemispheres[0]}.autoflatten.report.html"
            )
            report_path = os.path.join(output_dir, report_name)
            try:
                report_file = create_report(
                    output_path=report_path,
                    subject=subject,
                    subject_dir=subject_dir,
                    hemispheres=hemi_specs,
                    overwrite=True,
                    verbose=True,
                )
                print(f"\nGenerated HTML QC report: {report_file}")
            except Exception as e:
                print(f"Warning: Failed to generate HTML QC report: {e}")
                traceback.print_exc()

    # Print summary
    print("\nSummary:")
    for hemi in hemispheres:
        if hemi in results:
            print(f"{hemi.upper()} Hemisphere:")
            print(f"  Patch file: {results[hemi].get('patch_file', 'Not created')}")
            print(f"  Flat file: {results[hemi].get('flat_file', 'Not created')}")
    if report_file:
        print(f"HTML report: {report_file}")

    return 0


def cmd_project(args):
    """Run projection only (create patch file)."""
    print("Starting Autoflatten Projection...")

    subject_dir = os.path.abspath(args.subject_dir)
    if not os.path.isdir(subject_dir):
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1

    subject = Path(subject_dir).name
    print(f"Subject: {subject}")

    # Set output directory
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(subject_dir, "surf")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # Determine hemispheres
    if args.hemispheres == "both":
        hemispheres = ["lh", "rh"]
    else:
        hemispheres = [args.hemispheres]

    results = {}
    for hemi in hemispheres:
        try:
            t0 = time.time()
            patch_file = run_projection(
                subject_dir=subject_dir,
                hemi=hemi,
                output_dir=output_dir,
                template_file=args.template_file,
                overwrite=args.overwrite,
                refine_geodesic=args.refine_geodesic,
                verbose=True,
            )
            results[hemi] = {
                "patch_file": patch_file,
                "elapsed_time": time.time() - t0,
            }
            print(f"{hemi.upper()}: Created {patch_file}")
        except Exception:
            print(f"Error processing {hemi} hemisphere:")
            traceback.print_exc()
            return 1

    # Generate HTML QC report for projection
    if not getattr(args, "no_report", False) and results:
        hemi_specs = [
            {
                "hemi": hemi,
                "patch_path": results[hemi]["patch_file"],
                "subject_dir": subject_dir,
                "backend": "projection",
                "elapsed_time": results[hemi]["elapsed_time"],
            }
            for hemi in hemispheres
            if hemi in results
        ]
        report_name = (
            "autoflatten_projection_report.html"
            if len(hemispheres) > 1
            else f"{hemispheres[0]}.autoflatten.projection.report.html"
        )
        report_path = os.path.join(output_dir, report_name)
        try:
            create_report(
                output_path=report_path,
                subject=subject,
                subject_dir=subject_dir,
                hemispheres=hemi_specs,
                overwrite=True,
                verbose=True,
            )
            print(f"HTML report: {report_path}")
        except Exception as e:
            print(f"Warning: Failed to generate HTML QC report: {e}")

    return 0


def cmd_flatten(args):
    """Run flattening only on an existing patch file."""
    print("Starting Autoflatten Flattening...")

    patch_path = os.path.abspath(args.patch_file)
    if not os.path.exists(patch_path):
        print(f"Error: Patch file not found: {patch_path}")
        return 1

    # Auto-detect base surface if not specified
    if args.base_surface:
        surface_path = args.base_surface
        if not os.path.exists(surface_path):
            print(f"Error: Base surface not found: {surface_path}")
            return 1
    else:
        from autoflatten.backends import find_base_surface

        surface_path = find_base_surface(patch_path)
        if surface_path is None:
            # Determine hemisphere for informative error message
            patch_name = os.path.basename(patch_path)
            hemi = "lh" if patch_name.startswith("lh.") else "rh"
            patch_dir = os.path.dirname(patch_path)
            print(
                f"Error: Could not auto-detect base surface. Looked for:\n"
                f"  - {os.path.join(patch_dir, f'{hemi}.fiducial')}\n"
                f"  - {os.path.join(patch_dir, f'{hemi}.smoothwm')}\n"
                "Please specify --base-surface."
            )
            return 1
        print(f"Auto-detected base surface: {surface_path}")

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        # Default: replace .patch.3d with .flat.patch.3d
        base = patch_path.replace(".patch.3d", "")
        output_path = f"{base}.flat.patch.3d"

    print(f"Input patch: {patch_path}")
    print(f"Base surface: {surface_path}")
    print(f"Output: {output_path}")

    backend_kwargs = _build_backend_kwargs(args, subject=getattr(args, "subject", None))
    resolved_backend = _resolve_backend_name(args.backend)

    try:
        t0 = time.time()
        result = run_flatten_backend(
            patch_path=patch_path,
            surface_path=surface_path,
            output_path=output_path,
            backend_name=args.backend,
            verbose=True,
            **backend_kwargs,
        )
        elapsed = time.time() - t0
        print(f"Successfully created: {result}")

        if not getattr(args, "no_report", False):
            report_path = (
                re.sub(r"\.3d$", "", result) + ".report.html"
                if result.endswith(".3d")
                else result + ".report.html"
            )
            surf_parent = Path(surface_path).resolve().parent
            subject_name = getattr(args, "subject", None) or (
                surf_parent.parent.name
                if surf_parent.name == "surf"
                else surf_parent.name
            )
            try:
                create_report(
                    output_path=report_path,
                    subject=subject_name,
                    patch_path=patch_path,
                    flat_patch_path=result,
                    base_surface_path=surface_path,
                    backend=resolved_backend,
                    backend_params=backend_kwargs,
                    elapsed_time=elapsed,
                    overwrite=True,
                    verbose=True,
                )
                print(f"HTML report: {report_path}")
            except Exception as e:
                print(f"Warning: Failed to generate HTML QC report: {e}")

        return 0
    except Exception as e:
        print(f"Error during flattening: {e}")
        traceback.print_exc()
        return 1


def cmd_report(args):
    """Generate an interactive HTML QC report from existing outputs."""
    print("Generating AutoFlatten HTML QC Report...")

    target = os.path.abspath(args.target)
    if not os.path.exists(target):
        print(f"Error: Target path not found: {target}")
        return 1

    target_faces = getattr(args, "target_faces", 8000)
    overwrite = getattr(args, "overwrite", True)

    try:
        if os.path.isdir(target):
            # Subject directory or surf directory
            target_path = Path(target)
            if (target_path / "surf").is_dir():
                subject_dir = str(target_path)
                subject = target_path.name
                default_patch_dir = str(target_path / "surf")
            else:
                subject_dir = str(target_path.parent)
                subject = target_path.parent.name
                default_patch_dir = str(target_path)

            patch_dir = (
                os.path.abspath(args.output_dir)
                if getattr(args, "output_dir", None)
                else default_patch_dir
            )
            hemis = (
                ["lh", "rh"]
                if getattr(args, "hemispheres", "both") == "both"
                else [args.hemispheres]
            )

            hemi_specs = []
            for h in hemis:
                p_path = os.path.join(patch_dir, f"{h}.autoflatten.patch.3d")
                f_path = os.path.join(patch_dir, f"{h}.autoflatten.flat.patch.3d")
                has_p = os.path.isfile(p_path)
                has_f = os.path.isfile(f_path)
                if not has_p and not has_f:
                    continue
                hemi_specs.append(
                    {
                        "hemi": h,
                        "patch_path": p_path if has_p else None,
                        "flat_patch_path": f_path if has_f else None,
                        "base_surface_path": getattr(args, "base_surface", None),
                        "subject_dir": getattr(args, "subject_dir", None)
                        or subject_dir,
                        "backend": getattr(args, "backend", None),
                    }
                )

            if not hemi_specs:
                print(
                    f"Error: No autoflatten patch files found in {patch_dir} "
                    f"for hemisphere(s): {', '.join(hemis)}"
                )
                return 1

            if args.output:
                output_path = os.path.abspath(args.output)
            else:
                default_name = (
                    "autoflatten_report.html"
                    if len(hemi_specs) > 1
                    else f"{hemi_specs[0]['hemi']}.autoflatten.report.html"
                )
                output_path = os.path.join(patch_dir, default_name)

            report_file = create_report(
                output_path=output_path,
                subject=subject,
                subject_dir=getattr(args, "subject_dir", None) or subject_dir,
                hemispheres=hemi_specs,
                target_faces=target_faces,
                overwrite=overwrite,
                verbose=True,
            )
        else:
            # Single patch or flat patch file
            basename = os.path.basename(target)
            is_flat = ".flat." in basename
            patch_path = None if is_flat else target
            flat_patch_path = target if is_flat else None
            if is_flat:
                orig_cand = target.replace(".flat.patch.3d", ".patch.3d")
                if orig_cand != target and os.path.isfile(orig_cand):
                    patch_path = orig_cand

            if args.output:
                output_path = os.path.abspath(args.output)
            else:
                output_path = (
                    re.sub(r"\.3d$", "", target) + ".report.html"
                    if target.endswith(".3d")
                    else target + ".report.html"
                )

            report_file = create_report(
                output_path=output_path,
                subject_dir=getattr(args, "subject_dir", None),
                patch_path=patch_path,
                flat_patch_path=flat_patch_path,
                base_surface_path=getattr(args, "base_surface", None),
                backend=getattr(args, "backend", None),
                target_faces=target_faces,
                overwrite=overwrite,
                verbose=True,
            )

        print(f"Successfully generated HTML report: {report_file}")
        return 0
    except Exception as e:
        print(f"Failed to generate HTML report: {e}")
        traceback.print_exc()
        return 1


def cmd_plot_flatmap(args):
    """Plot a flat patch file."""
    print("Starting Autoflatten Flatmap Plotting...")

    flat_patch_file = args.flat_patch
    if not os.path.exists(flat_patch_file):
        print(f"Error: Flat patch file not found: {flat_patch_file}")
        return 1

    # Determine hemisphere from filename
    basename = os.path.basename(flat_patch_file)
    if basename.startswith("lh."):
        hemi = "lh"
    elif basename.startswith("rh."):
        hemi = "rh"
    else:
        print(f"Error: Could not determine hemisphere from filename: {basename}")
        return 1

    # Determine subject directory with auto-detection
    if args.subject_dir:
        subject_dir = args.subject_dir
    else:
        # Auto-detect: if patch is in surf/ directory, use parent as subject_dir
        patch_dir = Path(flat_patch_file).resolve().parent
        if patch_dir.name == "surf":
            subject_dir = str(patch_dir)
        elif os.path.isfile(os.path.join(patch_dir, f"{hemi}.inflated")):
            # patch_dir itself contains the surface files
            subject_dir = str(patch_dir)
        else:
            print(
                f"Error: Cannot auto-detect subject directory from {flat_patch_file}. "
                "Please provide --subject-dir argument."
            )
            return 1

    # Derive subject name from directory path
    subject_dir_path = Path(subject_dir).resolve()
    if subject_dir_path.name == "surf":
        subject = subject_dir_path.parent.name
    else:
        subject = subject_dir_path.name

    # Verify surface exists
    surface_file = os.path.join(subject_dir, f"{hemi}.inflated")
    if not os.path.exists(surface_file):
        print(f"Error: Inflated surface not found: {surface_file}")
        return 1

    # Determine output directory
    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if not output_dir:
            output_dir = os.path.dirname(os.path.abspath(flat_patch_file))
    else:
        output_dir = os.path.dirname(os.path.abspath(flat_patch_file))

    print(f"Flat patch file: {flat_patch_file}")
    print(f"Subject: {subject}")

    overwrite = getattr(args, "overwrite", False)
    log_hist = not getattr(args, "linear_hist", False)

    try:
        result = plot_patch(
            flat_patch_file,
            subject,
            subject_dir,
            output_dir=output_dir,
            surface=f"{hemi}.inflated",
            overwrite=overwrite,
            log_hist=log_hist,
        )
        if args.output:
            final_output = os.path.abspath(args.output)
            if result != final_output:
                os.rename(result, final_output)
                print(f"Successfully saved plot: {final_output}")
                return 0
        print(f"Successfully saved plot: {result}")
        return 0
    except Exception as e:
        print(f"Failed to generate plot: {e}")
        traceback.print_exc()
        return 1


def cmd_plot_projection(args):
    """Plot a projection patch file showing the surface with cuts highlighted."""
    print("Starting Autoflatten Projection Plotting...")

    patch_file = args.patch
    if not os.path.exists(patch_file):
        print(f"Error: Patch file not found: {patch_file}")
        return 1

    # Determine subject directory
    subject_dir = args.subject_dir if args.subject_dir else None

    # Determine output path
    if args.output:
        output_path = os.path.abspath(args.output)
    else:
        # Default: same directory as patch, with .png extension
        output_path = patch_file.replace(".3d", ".png")

    print(f"Patch file: {patch_file}")
    if subject_dir:
        print(f"Subject directory: {subject_dir}")
    print(f"Output: {output_path}")

    overwrite = getattr(args, "overwrite", False)

    try:
        result = plot_projection(
            patch_path=patch_file,
            subject_dir=subject_dir,
            output_path=output_path,
            overwrite=overwrite,
        )
        print(f"Successfully saved projection plot: {result}")
        return 0
    except FileNotFoundError as e:
        print(f"Failed to generate projection plot (file not found): {e}")
        traceback.print_exc()
        return 1
    except (ValueError, OSError) as e:
        print(f"Failed to generate projection plot: {e}")
        traceback.print_exc()
        return 1


def cmd_render_snapshots(args):
    """Render animation frames from saved optimization snapshots."""
    from autoflatten.animation import render_snapshot_frames

    npz_path = os.path.abspath(args.snapshots_file)
    if not os.path.exists(npz_path):
        print(f"Error: Snapshots file not found: {npz_path}")
        return 1

    output_dir = args.output_dir or os.path.join(
        os.path.dirname(npz_path), "flatten_frames"
    )

    try:
        render_snapshot_frames(
            npz_path=npz_path,
            output_dir=output_dir,
            n_frames=args.n_frames,
            curv_path=args.curv_path,
            subject_dir=args.subject_dir,
            figsize=args.figsize,
            dpi=args.dpi,
            overwrite=args.overwrite,
            fps=args.fps,
            color_mode=args.color_mode,
        )
        return 0
    except Exception as e:
        print(f"Error rendering frames: {e}")
        traceback.print_exc()
        return 1


def cmd_edit(args):
    """Launch the real-time interactive cut-and-flatten web editor."""
    subject_dir = os.path.abspath(args.subject_dir)
    if not os.path.isdir(subject_dir):
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1

    try:
        from autoflatten.gui.server import run_gui_server
    except ImportError as e:
        print(f"Error: {e}")
        return 1

    try:
        return run_gui_server(
            subject_dir=subject_dir,
            hemi=args.hemi,
            subjects_dir=args.subjects_dir,
            host=args.host,
            port=args.port if args.port is not None else 8765,
            target_faces=args.target_faces,
            export_dir=args.output_dir,
            open_browser=not args.no_browser,
            template_path=args.template_file,
            parcellation=getattr(args, "parcellation", None),
            patches=getattr(args, "patches", None),
            export_suffix=getattr(args, "export_suffix", "") or "",
            auto_port=args.port is None,
        )
    except Exception as e:
        print(f"Error starting interactive editor server: {e}")
        traceback.print_exc()
        return 1


cmd_gui = cmd_edit


# =============================================================================
# Argument Parsers
# =============================================================================


def add_projection_args(parser):
    """Add projection-related arguments to a parser."""
    parser.add_argument(
        "--template-file",
        help="Path to custom JSON template file defining cuts",
    )
    parser.add_argument(
        "--refine-geodesic",
        action="store_true",
        help="Enable geodesic refinement of projected cuts (off by default; the "
        "shipped pipeline is continuity-only, which gives lower distortion)",
    )


def add_backend_args(parser):
    """Add backend selection arguments to a parser."""
    parser.add_argument(
        "--backend",
        choices=["pyflatten", "riga", "freesurfer"],
        default="pyflatten",
        help="Flattening backend: 'pyflatten' (default), 'riga' (rapid injective geodesic-ARAP), or 'freesurfer'",
    )


class _StoreNCoresAction(argparse.Action):
    """Store --n-cores value while recording explicit CLI specification."""

    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, values)
        setattr(namespace, "_n_cores_explicit", True)


def _add_shared_flatten_args(parser):
    """Add backend-agnostic flattening options shared by pyflatten and riga."""
    if getattr(parser, "_has_shared_flatten_args", False):
        return
    parser._has_shared_flatten_args = True
    group = parser.add_argument_group("flattening options (pyflatten & riga)")
    group.add_argument(
        "--fast",
        action="store_true",
        help="Speed preset (pyflatten robust_fast or RIGA fast preset)",
    )
    group.add_argument(
        "--n-cores",
        type=int,
        default=-1,
        action=_StoreNCoresAction,
        help="Number of CPU cores to use (-1 = all cores). "
        "When combined with --parallel, cores are split between hemispheres.",
    )
    group.add_argument(
        "--save-snapshots",
        metavar="PATH",
        help="Save intermediate UV snapshots to .npz file for animation",
    )
    group.add_argument(
        "--snapshot-every",
        type=int,
        default=None,
        help="Save snapshot every N iterations (default: 10 for pyflatten, 1 for riga). "
        "Only used with --save-snapshots.",
    )


def add_pyflatten_args(parser):
    """Add pyflatten-specific arguments to a parser."""
    _add_shared_flatten_args(parser)
    group = parser.add_argument_group("pyflatten options")
    group.add_argument(
        "--k-ring",
        type=int,
        default=None,
        help="K-ring neighborhood size (default: 7)",
    )
    group.add_argument(
        "--n-neighbors",
        type=int,
        default=None,
        help="Neighbors per ring for angular sampling (default: 12, or 6 with --fast)",
    )
    group.add_argument(
        "--init",
        dest="init_method",
        choices=["tutte", "lscm", "freesurfer"],
        default=None,
        help="Initial 2D projection method: 'tutte' (default, flip-free harmonic "
        "map), 'lscm' (least-squares conformal, not guaranteed flip-free), or "
        "'freesurfer' (legacy normal-axis projection). Unset leaves the value from "
        "--pyflatten-config, if any.",
    )
    group.add_argument(
        "--neg-area",
        action="store_true",
        help="Run the initial negative-area-removal phase (off by default; only "
        "useful with --init freesurfer)",
    )
    group.add_argument(
        "--coarse-to-fine",
        action="store_true",
        help="Use coarse-to-fine decimated initialization before fine local "
        "refinement",
    )
    group.add_argument(
        "--print-every",
        type=int,
        default=None,
        help="Print progress every N iterations (default: 100, or value from "
        "--pyflatten-config; use 1 for per-iteration logging)",
    )
    group.add_argument(
        "--skip-phase",
        type=str,
        nargs="*",
        choices=[
            "epoch_1",
            "epoch_2",
            "epoch_3",
        ],
        help="Phases to skip (epoch_1, epoch_2, epoch_3)",
    )
    group.add_argument(
        "--skip-spring-smoothing",
        action="store_true",
        help="Skip final spring smoothing",
    )
    group.add_argument(
        "--skip-neg-area",
        action="store_true",
        help="Skip the initial negative-area-removal phase. This is the default "
        "behavior; the flag is retained for backward compatibility.",
    )
    group.add_argument(
        "--pyflatten-config",
        help="Path to JSON configuration file for pyflatten",
    )
    group.add_argument(
        "--debug-save-distances",
        action="store_true",
        help="Save k-ring distances to cache file for debugging",
    )


def add_riga_args(parser):
    """Add RIGA-specific arguments to a parser."""
    _add_shared_flatten_args(parser)
    group = parser.add_argument_group("riga options")
    group.add_argument(
        "--riga-config",
        metavar="PATH",
        help="Path to JSON configuration file for RIGA backend",
    )


def add_freesurfer_args(parser):
    """Add FreeSurfer mris_flatten arguments to a parser."""
    group = parser.add_argument_group("freesurfer options")
    group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for mris_flatten",
    )
    group.add_argument(
        "--nthreads",
        type=int,
        default=1,
        help="Number of threads for mris_flatten",
    )
    group.add_argument(
        "--distances",
        type=int,
        nargs=2,
        default=[15, 80],
        metavar=("DIST1", "DIST2"),
        help="Distance parameters for mris_flatten",
    )
    group.add_argument(
        "--n-iterations",
        type=int,
        default=200,
        help="Maximum iterations for mris_flatten",
    )
    group.add_argument(
        "--dilate",
        type=int,
        default=1,
        help="Number of dilations for mris_flatten",
    )
    group.add_argument(
        "--passes",
        type=int,
        default=1,
        help="Number of passes for mris_flatten",
    )
    group.add_argument(
        "--tol",
        type=float,
        default=0.005,
        help="Tolerance for mris_flatten",
    )
    group.add_argument(
        "--debug",
        action="store_true",
        help="Keep temporary files for debugging",
    )


def add_common_args(parser):
    """Add common arguments to a parser."""
    parser.add_argument(
        "--output-dir",
        help="Directory to save output files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files",
    )
    parser.add_argument(
        "--hemispheres",
        choices=["lh", "rh", "both"],
        default="both",
        help="Hemispheres to process (default: both)",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Process hemispheres in parallel",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating the HTML QC report",
    )


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="autoflatten: Automatic Cortical Surface Flattening",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (projection + flattening) using pyflatten backend:
  autoflatten /path/to/subjects/sub-01

  # Interactively inspect/edit cuts or create custom patches in the browser:
  autoflatten edit /path/to/subjects/sub-01

  # Projection only (create patch file):
  autoflatten project /path/to/subjects/sub-01

  # Flatten an existing patch file:
  autoflatten flatten lh.autoflatten.patch.3d

  # Use RIGA multiscale second-order backend:
  autoflatten /path/to/subjects/sub-01 --backend riga

  # Use FreeSurfer backend instead of pyflatten:
  autoflatten /path/to/subjects/sub-01 --backend freesurfer

  # Generate an interactive HTML QC report from existing outputs:
  autoflatten report /path/to/subjects/sub-01

  # Plot a flattened surface as static PNG:
  autoflatten plot-flatmap lh.autoflatten.flat.patch.3d --subject-dir /path/to/subject/surf
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Hidden 'run' subcommand for default full pipeline behavior
    # This is inserted automatically when user runs: autoflatten /path/to/subject
    # Users can also explicitly call: autoflatten run /path/to/subject
    parser_run = subparsers.add_parser(
        "run", help="Run full pipeline (projection + flattening)"
    )
    parser_run.add_argument(
        "subject_dir",
        help="Path to FreeSurfer subject directory",
    )
    add_common_args(parser_run)
    add_projection_args(parser_run)
    add_backend_args(parser_run)
    add_pyflatten_args(parser_run)
    add_riga_args(parser_run)
    add_freesurfer_args(parser_run)

    # 'project' subcommand
    parser_project = subparsers.add_parser(
        "project",
        help="Run projection only (create patch file)",
    )
    parser_project.add_argument(
        "subject_dir",
        help="Path to FreeSurfer subject directory",
    )
    add_common_args(parser_project)
    add_projection_args(parser_project)
    parser_project.set_defaults(func=cmd_project)

    # 'flatten' subcommand
    parser_flatten = subparsers.add_parser(
        "flatten",
        help="Flatten an existing patch file",
    )
    parser_flatten.add_argument(
        "patch_file",
        help="Path to the input patch file",
    )
    parser_flatten.add_argument(
        "--base-surface",
        help=(
            "Path to base surface file. "
            "By default, auto-detects {hemi}.fiducial or {hemi}.smoothwm "
            "in the same directory as the patch file."
        ),
    )
    parser_flatten.add_argument(
        "-o",
        "--output",
        help="Output path for flat patch file",
    )
    parser_flatten.add_argument(
        "--subject",
        help="FreeSurfer subject ID (needed for freesurfer backend)",
    )
    parser_flatten.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating the HTML QC report",
    )
    add_backend_args(parser_flatten)
    add_pyflatten_args(parser_flatten)
    add_riga_args(parser_flatten)
    add_freesurfer_args(parser_flatten)
    parser_flatten.set_defaults(func=cmd_flatten)

    # 'report' subcommand
    parser_report = subparsers.add_parser(
        "report",
        help="Generate an interactive HTML QC report from existing outputs",
    )
    parser_report.add_argument(
        "target",
        help="Path to FreeSurfer subject directory, surf directory, or patch/flat-patch file",
    )
    parser_report.add_argument(
        "--subject-dir",
        help="Path to FreeSurfer subject directory (auto-detected when possible)",
    )
    parser_report.add_argument(
        "--base-surface",
        help="Path to base 3D surface file (e.g., lh.fiducial)",
    )
    parser_report.add_argument(
        "--output-dir",
        help="Directory containing patch files (when target is a subject directory)",
    )
    parser_report.add_argument(
        "--hemispheres",
        choices=["lh", "rh", "both"],
        default="both",
        help="Hemispheres to include when target is a directory (default: both)",
    )
    parser_report.add_argument(
        "--backend",
        choices=["pyflatten", "riga", "freesurfer", "projection"],
        default=None,
        help="Override backend label (auto-detected from log file by default)",
    )
    parser_report.add_argument(
        "-o",
        "--output",
        help="Output path for the HTML report",
    )
    parser_report.add_argument(
        "--target-faces",
        type=int,
        default=8000,
        help="Target decimated face count for interactive 3D/2D previews (default: 8000)",
    )
    parser_report.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite existing report file (default: True)",
    )
    parser_report.set_defaults(func=cmd_report)

    # 'plot-flatmap' subcommand
    parser_plot_flatmap = subparsers.add_parser(
        "plot-flatmap",
        help="Plot a flat patch file",
    )
    parser_plot_flatmap.add_argument(
        "flat_patch",
        help="Path to the flat patch file",
    )
    parser_plot_flatmap.add_argument(
        "--subject-dir",
        help="Path to subject's surf directory (auto-detected if patch is in surf/)",
    )
    parser_plot_flatmap.add_argument(
        "-o",
        "--output",
        help="Output path for the PNG image",
    )
    parser_plot_flatmap.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file",
    )
    parser_plot_flatmap.add_argument(
        "--linear-hist",
        action="store_true",
        help="Use linear Y-axis clipped histogram instead of default log-Y unclipped",
    )
    parser_plot_flatmap.set_defaults(func=cmd_plot_flatmap)

    # 'plot-projection' subcommand
    parser_plot_projection = subparsers.add_parser(
        "plot-projection",
        help="Plot a projection patch file (3D surface with cuts)",
    )
    parser_plot_projection.add_argument(
        "patch",
        help="Path to the projection patch file (e.g., lh.autoflatten.patch.3d)",
    )
    parser_plot_projection.add_argument(
        "--subject-dir",
        help="Path to FreeSurfer subject directory (auto-detected if patch is in surf/)",
    )
    parser_plot_projection.add_argument(
        "-o",
        "--output",
        help="Output path for the PNG image",
    )
    parser_plot_projection.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing output file",
    )
    parser_plot_projection.set_defaults(func=cmd_plot_projection)

    # 'render-snapshots' subcommand
    parser_render = subparsers.add_parser(
        "render-snapshots",
        help="Render animation frames from saved optimization snapshots",
    )
    parser_render.add_argument(
        "snapshots_file",
        help="Path to .npz snapshot file (from --save-snapshots)",
    )
    parser_render.add_argument(
        "-o",
        "--output-dir",
        help="Output directory for frame PNGs (default: flatten_frames/)",
    )
    parser_render.add_argument(
        "--n-frames",
        type=int,
        default=120,
        help="Number of frames to render (default: 120)",
    )
    parser_render.add_argument(
        "--curv-path",
        help="Path to curvature file for cortical shading (e.g., lh.curv)",
    )
    parser_render.add_argument(
        "--subject-dir",
        help="FreeSurfer subject directory (auto-detect curvature)",
    )
    parser_render.add_argument(
        "--figsize",
        type=float,
        default=6.0,
        help="Figure size in inches (default: 6)",
    )
    parser_render.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Resolution in DPI (default: 150)",
    )
    parser_render.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing frame files",
    )
    parser_render.add_argument(
        "--fps",
        type=float,
        default=15.0,
        help="Frames per second for video assembly (default: 15)",
    )
    parser_render.add_argument(
        "--color-mode",
        choices=["curvature", "distortion"],
        default="curvature",
        help=(
            "Face coloring mode (default: curvature). "
            "'distortion' shows area distortion with flipped triangles in red."
        ),
    )
    parser_render.set_defaults(func=cmd_render_snapshots)

    # 'edit' subcommand (with 'gui' alias)
    parser_edit = subparsers.add_parser(
        "edit",
        aliases=["gui"],
        help="Interactively inspect and edit cuts or patches in the browser",
    )
    parser_edit.add_argument(
        "subject_dir",
        help="Path to the FreeSurfer subject directory",
    )
    parser_edit.add_argument(
        "--hemi",
        choices=["both", "lh", "rh"],
        default="both",
        help="Hemisphere(s) to load and flatten (default: both)",
    )
    parser_edit.add_argument(
        "--subjects-dir",
        help="FreeSurfer SUBJECTS_DIR containing fsaverage (optional)",
    )
    parser_edit.add_argument(
        "--template-file",
        help="Path to custom JSON template file defining cuts",
    )
    parser_edit.add_argument(
        "--patch",
        dest="patches",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Existing FreeSurfer .patch.3d (or _cuts.json) file to preload instead of "
            "template cuts. Repeat for both hemispheres (e.g. --patch lh.x.patch.3d "
            "--patch rh.x.patch.3d) or prefix with lh:/rh:."
        ),
    )
    parser_edit.add_argument(
        "--parcellation",
        help=(
            "FreeSurfer parcellation name (e.g. aparc, aparc.a2009s, aparc.DKTatlas) "
            "or path to a .annot file to preload"
        ),
    )
    parser_edit.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser_edit.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP/WebSocket server port (default: 8765; auto-increments if busy)",
    )
    parser_edit.add_argument(
        "--target-faces",
        type=int,
        default=16000,
        help="Target face count for interactive coarse surface (default: 16000)",
    )
    parser_edit.add_argument(
        "-o",
        "--output-dir",
        help=(
            "Default output directory for exported patches and cuts JSON "
            "(default: <subject_dir>/surf)"
        ),
    )
    parser_edit.add_argument(
        "--export-suffix",
        default="",
        help=(
            "Optional default filename suffix for exported patches and full-res "
            "flatmaps (e.g. v2 -> lh.autoflatten.v2.flat.patch.3d)"
        ),
    )
    parser_edit.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a web browser window automatically",
    )
    parser_edit.set_defaults(func=cmd_edit)

    # Handle default case: autoflatten /path/to/subject [options]
    # Insert 'run' subcommand when first arg looks like a path
    known_commands = {
        "project",
        "flatten",
        "report",
        "plot-flatmap",
        "plot-projection",
        "render-snapshots",
        "edit",
        "gui",
        "run",
    }
    if (
        len(sys.argv) > 1
        and sys.argv[1] not in known_commands
        and not sys.argv[1].startswith("-")
    ):
        sys.argv.insert(1, "run")

    args = parser.parse_args()

    # Handle command dispatch
    if args.command == "project":
        return cmd_project(args)
    elif args.command == "flatten":
        return cmd_flatten(args)
    elif args.command == "report":
        return cmd_report(args)
    elif args.command == "plot-flatmap":
        return cmd_plot_flatmap(args)
    elif args.command == "plot-projection":
        return cmd_plot_projection(args)
    elif args.command == "render-snapshots":
        return cmd_render_snapshots(args)
    elif args.command in ("edit", "gui"):
        return cmd_edit(args)
    elif args.command == "run":
        return cmd_run_full_pipeline(args)
    else:
        parser.print_help()
        return 1


if __name__ == "__main__":
    sys.exit(main())
