#!/usr/bin/env python3
"""Command-line interface for autoflatten: Automatic Cortical Surface Flattening."""

from __future__ import annotations

import argparse
import os
import re
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from autoflatten.backend import (
    get_backend,
    get_default_backend,
    normalize_backend_name,
    registered_backends,
)
from autoflatten.io import find_base_surface
from autoflatten.project import (
    ProjectionConfig,
    find_fsaverage_dir,
    patch_output_stem,
    project_hemisphere,
)
from autoflatten.viz import plot_patch, plot_projection


def _resolve_backend(backend_name: str | None = None):
    """Instantiate the requested backend or fall back to the active default."""
    if backend_name is not None:
        return get_backend(backend_name)
    return get_default_backend()


def _resolve_snapshot_path(
    requested: str | None,
    flat_path: str,
    hemi: str | None = None,
    multi_hemi: bool = False,
) -> str | None:
    """Resolve ``--save-snapshots`` into a concrete ``.npz`` output path."""
    if requested is None:
        return None
    if requested == "AUTO":
        if flat_path.endswith(".flat.patch.3d"):
            stem = flat_path[: -len(".flat.patch.3d")]
        elif flat_path.endswith(".patch.3d"):
            stem = flat_path[: -len(".patch.3d")]
        else:
            stem = flat_path
        return f"{stem}.snapshots.npz"
    if multi_hemi and hemi is not None:
        p = Path(requested)
        return str(p.with_name(f"{hemi}.{p.name}"))
    return os.path.abspath(requested)


def process_hemisphere(
    subject_dir: str,
    hemi: str,
    output_dir: str,
    *,
    template_file: str | None = None,
    templates_dir: str | None = None,
    patch_name: str | None = None,
    refine_geodesic: bool = False,
    run_flatten: bool = True,
    backend_name: str | None = None,
    preset: str = "default",
    backend_config: str | None = None,
    backend_overrides: list[str] | None = None,
    n_jobs: int | None = None,
    overwrite: bool = False,
    save_metrics: bool = True,
    snapshot_path: str | None = None,
    snapshot_every: int | None = None,
    multi_hemi: bool = False,
) -> dict[str, Any]:
    """Run projection (and optionally flattening) for a single hemisphere.

    Kept as a top-level function so :class:`ProcessPoolExecutor` can pickle it.
    """
    subject_dir_abs = os.path.abspath(subject_dir)
    subject = Path(subject_dir_abs).name
    out_dir_abs = os.path.abspath(output_dir)
    os.makedirs(out_dir_abs, exist_ok=True)

    flatten_result_overwrite = overwrite if overwrite is None else bool(overwrite)
    proj_overwrite = bool(overwrite) if overwrite is not None else False

    proj_cfg = ProjectionConfig(
        template_file=template_file,
        templates_dir=templates_dir,
        patch_name=patch_name,
        refine_geodesic=refine_geodesic,
        overwrite=proj_overwrite,
        verbose=True,
    )
    proj_result = project_hemisphere(
        subject_dir_abs,
        hemi,
        output_dir=out_dir_abs,
        config=proj_cfg,
    )
    patch_file = proj_result.patch_path

    if not run_flatten:
        return {
            "hemi": hemi,
            "patch_path": patch_file,
            "flat_path": None,
            "patch_name": proj_result.patch_name,
            "base_surface_path": find_base_surface(patch_file),
            "backend": "projection",
            "backend_params": None,
            "elapsed_time": proj_result.elapsed_seconds,
        }

    surf_dir = os.path.join(subject_dir_abs, "surf")
    base_surface = find_base_surface(patch_file)
    if base_surface is None:
        fiducial_path = os.path.join(surf_dir, f"{hemi}.fiducial")
        smoothwm_path = os.path.join(surf_dir, f"{hemi}.smoothwm")
        if os.path.exists(fiducial_path):
            base_surface = fiducial_path
        elif os.path.exists(smoothwm_path):
            base_surface = smoothwm_path
        else:
            raise FileNotFoundError(
                f"Base surface not found for {hemi} in {surf_dir} "
                f"(checked {fiducial_path} and {smoothwm_path})"
            )

    if patch_file.endswith(".patch.3d"):
        flat_file = patch_file[: -len(".patch.3d")] + ".flat.patch.3d"
    else:
        flat_file = os.path.join(
            out_dir_abs,
            f"{patch_output_stem(hemi, proj_result.patch_name)}.flat.patch.3d",
        )
    resolved_snap = _resolve_snapshot_path(
        snapshot_path,
        flat_file,
        hemi=hemi,
        multi_hemi=multi_hemi,
    )

    backend_obj = _resolve_backend(backend_name)
    flat_result = backend_obj.flatten(
        patch_file,
        base_surface,
        flat_file,
        config=backend_config,
        preset=preset,
        overrides=backend_overrides,
        n_jobs=n_jobs,
        verbose=None,
        overwrite=flatten_result_overwrite,
        save_metrics=save_metrics,
        snapshot_path=resolved_snap,
        snapshot_every=snapshot_every,
        subject=subject,
    )
    return {
        "hemi": hemi,
        "patch_path": patch_file,
        "flat_path": flat_result.output_path,
        "patch_name": proj_result.patch_name,
        "base_surface_path": base_surface,
        "backend": None if flat_result.skipped else flat_result.backend,
        "backend_params": None if flat_result.skipped else flat_result.config.to_dict(),
        "elapsed_time": None if flat_result.skipped else flat_result.elapsed_seconds,
        "skipped": bool(flat_result.skipped),
    }


def _override_sets_key(
    backend_config: str | None,
    backend_overrides: list[str] | None,
    key: str,
) -> bool:
    """Return True if ``backend_config`` JSON or ``--set`` overrides set ``key``."""
    if backend_overrides:
        prefix = f"{key}="
        for item in backend_overrides:
            if isinstance(item, str) and item.strip().startswith(prefix):
                return True
    if backend_config and os.path.isfile(backend_config):
        try:
            from autoflatten.io import load_json

            data = load_json(backend_config)
            if isinstance(data, dict) and key in data and data[key] is not None:
                return True
        except Exception:
            pass
    return False


def _resolve_base_surface_for_hemi(
    base_surface: str | None, hemi: str, multi_hemi: bool
) -> str | None:
    """Resolve per-hemisphere ``--base-surface`` path in ``cmd_report``."""
    if not base_surface:
        return None
    abs_surf = os.path.abspath(base_surface)
    if not multi_hemi:
        return abs_surf
    bname = os.path.basename(abs_surf)
    if bname.startswith("lh.") or bname.startswith("rh."):
        cand = os.path.join(os.path.dirname(abs_surf), f"{hemi}.{bname[3:]}")
        if not os.path.isfile(cand):
            raise FileNotFoundError(f"Base surface file for {hemi} not found: {cand}")
        return cand
    raise ValueError(
        "--base-surface must have an 'lh.' or 'rh.' filename prefix when "
        "generating a multi-hemisphere report (or pass --hemispheres lh / rh)."
    )


def _generate_pipeline_report(
    *,
    subject: str,
    subject_dir: str,
    output_dir: str,
    results: dict[str, dict[str, Any]],
) -> None:
    """Generate an HTML QC report for completed hemispheres (best-effort)."""
    from autoflatten.report import create_report

    hemi_specs = []
    for hemi in ("lh", "rh"):
        if hemi not in results:
            continue
        r = results[hemi]
        hemi_specs.append(
            {
                "hemi": hemi,
                "patch_path": r.get("patch_path"),
                "flat_patch_path": r.get("flat_path"),
                "base_surface_path": r.get("base_surface_path"),
                "subject_dir": subject_dir,
                "backend": r.get("backend"),
                "backend_params": r.get("backend_params"),
                "elapsed_time": r.get("elapsed_time"),
            }
        )
    if not hemi_specs:
        return

    patch_names = {r.get("patch_name") for r in results.values() if r.get("patch_name")}
    tag_suffix = f".{next(iter(patch_names))}" if len(patch_names) == 1 else ""

    if len(hemi_specs) > 1:
        report_name = f"autoflatten{tag_suffix}_report.html"
    elif hemi_specs[0].get("flat_patch_path"):
        report_name = f"{hemi_specs[0]['hemi']}.autoflatten{tag_suffix}.report.html"
    else:
        report_name = (
            f"{hemi_specs[0]['hemi']}.autoflatten{tag_suffix}.projection.report.html"
        )
    report_path = os.path.join(output_dir, report_name)
    report_file = create_report(
        output_path=report_path,
        subject=subject,
        subject_dir=subject_dir,
        hemispheres=hemi_specs,
        overwrite=True,
        verbose=True,
    )
    print(f"Generated HTML QC report: {report_file}")


def _run_hemispheres(args: argparse.Namespace, *, run_flatten: bool) -> int:
    """Shared execution driver for ``run`` and ``project`` commands."""
    subject_dir = os.path.abspath(args.subject_dir)
    if not os.path.isdir(subject_dir):
        print(f"Error: Subject directory not found: {subject_dir}")
        return 1

    subject = Path(subject_dir).name
    output_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else os.path.join(subject_dir, "surf")
    )
    os.makedirs(output_dir, exist_ok=True)

    hemispheres = ["lh", "rh"] if args.hemispheres == "both" else [args.hemispheres]

    backend_name = None
    preset = "default"
    backend_config = None
    backend_overrides = None
    n_jobs = None
    save_metrics: bool | None = True
    overwrite_arg: bool | None = True if getattr(args, "overwrite", None) else None
    snapshot_path = None
    snapshot_every = None

    if run_flatten:
        try:
            backend_obj = _resolve_backend(getattr(args, "backend", None))
            backend_name = backend_obj.name
        except (ValueError, RuntimeError) as exc:
            print(f"Error: {exc}")
            return 1

        preset = getattr(args, "preset", "default") or "default"
        backend_config = getattr(args, "backend_config", None)
        backend_overrides = getattr(args, "backend_overrides", None) or None
        n_jobs = getattr(args, "n_cores", None)
        if getattr(args, "no_metrics", None):
            save_metrics = False
        elif _override_sets_key(backend_config, backend_overrides, "save_metrics"):
            save_metrics = None
        else:
            save_metrics = True
        if overwrite_arg is None and not _override_sets_key(
            backend_config, backend_overrides, "overwrite"
        ):
            overwrite_arg = False
        snapshot_path = getattr(args, "snapshot_path", None)
        snapshot_every = getattr(args, "snapshot_every", None)

        try:
            # Validate config early before launching parallel workers
            backend_obj.build_config(
                backend_config,
                preset=preset,
                overrides=backend_overrides,
            )
        except (ValueError, TypeError, FileNotFoundError) as exc:
            print(f"Error in backend configuration: {exc}")
            return 1

        print(f"Using flattening backend: {backend_name} (preset={preset})")

    print(f"Processing subject: {subject}")
    print(f"Output directory: {output_dir}")
    print(f"Hemispheres: {', '.join(hemispheres)}")

    parallel = bool(getattr(args, "parallel", False))
    if (
        run_flatten
        and parallel
        and len(hemispheres) > 1
        and not _override_sets_key(backend_config, backend_overrides, "n_jobs")
    ):
        if n_jobs is not None and n_jobs > 0:
            n_jobs = max(1, n_jobs // len(hemispheres))
        else:
            total_cpus = os.cpu_count() or 2
            n_jobs = max(1, total_cpus // len(hemispheres))
        print(f"Parallel mode: {n_jobs} core(s) per hemisphere")

    multi_hemi = len(hemispheres) > 1
    results: dict[str, dict[str, Any]] = {}
    errors: dict[str, Exception] = {}

    kwargs_common = {
        "template_file": args.template_file,
        "templates_dir": getattr(args, "templates_dir", None),
        "patch_name": getattr(args, "patch_name", None),
        "refine_geodesic": getattr(args, "refine_geodesic", False),
        "run_flatten": run_flatten,
        "backend_name": backend_name,
        "preset": preset,
        "backend_config": backend_config,
        "backend_overrides": backend_overrides,
        "n_jobs": n_jobs,
        "overwrite": overwrite_arg,
        "save_metrics": save_metrics,
        "snapshot_path": snapshot_path,
        "snapshot_every": snapshot_every,
        "multi_hemi": multi_hemi,
    }

    if parallel and len(hemispheres) > 1:
        print("Processing hemispheres in parallel")
        with ProcessPoolExecutor(max_workers=len(hemispheres)) as executor:
            future_to_hemi = {
                executor.submit(
                    process_hemisphere,
                    subject_dir,
                    hemi,
                    output_dir,
                    **kwargs_common,
                ): hemi
                for hemi in hemispheres
            }
            for future in future_to_hemi:
                hemi = future_to_hemi[future]
                try:
                    results[hemi] = future.result()
                except Exception as exc:
                    errors[hemi] = exc
                    print(f"Error processing {hemi}: {exc}")
                    traceback.print_exc()
    else:
        for hemi in hemispheres:
            try:
                results[hemi] = process_hemisphere(
                    subject_dir,
                    hemi,
                    output_dir,
                    **kwargs_common,
                )
            except Exception as exc:
                errors[hemi] = exc
                print(f"Error processing {hemi}: {exc}")
                traceback.print_exc()

    if not getattr(args, "no_report", False) and results:
        try:
            _generate_pipeline_report(
                subject=subject,
                subject_dir=subject_dir,
                output_dir=output_dir,
                results=results,
            )
        except Exception as exc:
            print(f"Warning: failed to generate HTML report: {exc}")

    if errors:
        print(f"Completed with errors in: {', '.join(errors.keys())}")
        return 1

    print("Successfully processed all hemispheres!")
    return 0


def cmd_run_full_pipeline(args: argparse.Namespace) -> int:
    """Run full pipeline: projection + flattening."""
    print("Starting Autoflatten Pipeline (Projection + Flattening)...")
    return _run_hemispheres(args, run_flatten=True)


def cmd_project(args: argparse.Namespace) -> int:
    """Run projection only (3D closed surface -> ``.patch.3d``)."""
    print("Starting Autoflatten Projection Phase...")
    return _run_hemispheres(args, run_flatten=False)


def cmd_flatten(args: argparse.Namespace) -> int:
    """Flatten an existing ``.patch.3d`` file using the selected backend."""
    print("Starting Autoflatten Flattening Phase...")

    patch_file = os.path.abspath(args.patch_file)
    if not os.path.exists(patch_file):
        print(f"Error: Patch file not found: {patch_file}")
        return 1

    try:
        backend_obj = _resolve_backend(getattr(args, "backend", None))
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}")
        return 1

    if args.base_surface:
        base_surface = os.path.abspath(args.base_surface)
        if not os.path.exists(base_surface):
            print(f"Error: Base surface file not found: {base_surface}")
            return 1
    else:
        base_surface = find_base_surface(patch_file)
        if base_surface is None:
            print(
                f"Error: Could not auto-detect base surface for {patch_file}. "
                "Please provide --base-surface."
            )
            return 1

    if args.output:
        output_file = os.path.abspath(args.output)
    elif patch_file.endswith(".patch.3d"):
        output_file = patch_file[: -len(".patch.3d")] + ".flat.patch.3d"
    else:
        output_file = f"{patch_file}.flat.patch.3d"

    preset = getattr(args, "preset", "default") or "default"
    backend_cfg = getattr(args, "backend_config", None)
    backend_ovs = getattr(args, "backend_overrides", None) or None
    snap_path = _resolve_snapshot_path(
        getattr(args, "snapshot_path", None), output_file
    )

    if getattr(args, "overwrite", None):
        overwrite_arg: bool | None = True
    elif _override_sets_key(backend_cfg, backend_ovs, "overwrite"):
        overwrite_arg = None
    else:
        overwrite_arg = True

    if getattr(args, "no_metrics", None):
        save_metrics_arg: bool | None = False
    elif _override_sets_key(backend_cfg, backend_ovs, "save_metrics"):
        save_metrics_arg = None
    else:
        save_metrics_arg = True

    flatten_kwargs = {
        "config": backend_cfg,
        "preset": preset,
        "overrides": backend_ovs,
        "n_jobs": getattr(args, "n_cores", None),
        "verbose": None,
        "overwrite": overwrite_arg,
        "save_metrics": save_metrics_arg,
        "snapshot_path": snap_path,
        "snapshot_every": getattr(args, "snapshot_every", None),
    }

    try:
        backend_obj.build_config(**flatten_kwargs)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        print(f"Error in backend configuration: {exc}")
        return 1

    print(f"Using backend: {backend_obj.name} (preset={preset})")
    print(f"Patch file: {patch_file}")
    print(f"Base surface: {base_surface}")
    print(f"Output file: {output_file}")

    try:
        result = backend_obj.flatten(
            patch_file,
            base_surface,
            output_file,
            **flatten_kwargs,
            subject=getattr(args, "subject", None),
        )
        if result.skipped:
            print(f"Skipped flattening (output exists): {result.output_path}")
        else:
            print(f"Successfully flattened surface: {result.output_path}")
        if not getattr(args, "no_report", False):
            try:
                from autoflatten.report import create_report

                out_dir = os.path.dirname(result.output_path)
                out_name = os.path.basename(result.output_path)
                if out_name.endswith(".3d"):
                    report_name = re.sub(r"\.3d$", "", out_name) + ".report.html"
                else:
                    report_name = out_name + ".report.html"
                report_out = os.path.join(out_dir, report_name)
                report_file = create_report(
                    output_path=report_out,
                    patch_path=patch_file,
                    flat_patch_path=result.output_path,
                    base_surface_path=base_surface,
                    backend=None if result.skipped else result.backend,
                    backend_params=None if result.skipped else result.config.to_dict(),
                    elapsed_time=None if result.skipped else result.elapsed_seconds,
                    overwrite=True,
                    verbose=True,
                )
                print(f"Generated HTML QC report: {report_file}")
            except Exception as exc:
                print(f"Warning: failed to generate HTML report: {exc}")
        return 0
    except Exception as exc:
        print(f"Failed to flatten surface: {exc}")
        traceback.print_exc()
        return 1


def cmd_report(args: argparse.Namespace) -> int:
    """Generate an interactive HTML QC report from existing outputs."""
    from autoflatten.report import create_report

    print("Generating AutoFlatten HTML QC Report...")

    target = os.path.abspath(args.target)
    if not os.path.exists(target):
        print(f"Error: Target path not found: {target}")
        return 1

    target_faces = getattr(args, "target_faces", 8000)
    overwrite = getattr(args, "overwrite", True)

    try:
        if os.path.isdir(target):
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
            raw_base_surface = getattr(args, "base_surface", None)
            report_patch_name = getattr(args, "patch_name", None)
            multi_report_hemis = len(hemis) > 1
            for h in hemis:
                stem = patch_output_stem(h, report_patch_name)
                p_path = os.path.join(patch_dir, f"{stem}.patch.3d")
                f_path = os.path.join(patch_dir, f"{stem}.flat.patch.3d")
                has_p = os.path.isfile(p_path)
                has_f = os.path.isfile(f_path)
                if not has_p and not has_f:
                    continue
                resolved_surf = _resolve_base_surface_for_hemi(
                    raw_base_surface, h, multi_report_hemis
                )
                hemi_specs.append(
                    {
                        "hemi": h,
                        "patch_path": p_path if has_p else None,
                        "flat_patch_path": f_path if has_f else None,
                        "base_surface_path": resolved_surf,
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
    except Exception as exc:
        print(f"Failed to generate HTML report: {exc}")
        traceback.print_exc()
        return 1


def cmd_plot_flatmap(args: argparse.Namespace) -> int:
    """Plot a flat patch file as a static PNG."""
    print("Starting Autoflatten Flatmap Plotting...")

    flat_patch_file = args.flat_patch
    if not os.path.exists(flat_patch_file):
        print(f"Error: Flat patch file not found: {flat_patch_file}")
        return 1

    basename = os.path.basename(flat_patch_file)
    if basename.startswith("lh."):
        hemi = "lh"
    elif basename.startswith("rh."):
        hemi = "rh"
    else:
        print(f"Error: Could not determine hemisphere from filename: {basename}")
        return 1

    if args.subject_dir:
        subject_dir = args.subject_dir
    else:
        patch_dir = Path(flat_patch_file).resolve().parent
        if patch_dir.name == "surf" or os.path.isfile(
            os.path.join(patch_dir, f"{hemi}.inflated")
        ):
            subject_dir = str(patch_dir)
        else:
            print(
                f"Error: Cannot auto-detect subject directory from {flat_patch_file}. "
                "Please provide --subject-dir argument."
            )
            return 1

    subject_dir_path = Path(subject_dir).resolve()
    subject = (
        subject_dir_path.parent.name
        if subject_dir_path.name == "surf"
        else subject_dir_path.name
    )

    surface_file = os.path.join(subject_dir, f"{hemi}.inflated")
    if not os.path.exists(surface_file):
        print(f"Error: Inflated surface not found: {surface_file}")
        return 1

    if args.output:
        output_dir = os.path.dirname(os.path.abspath(args.output)) or os.path.dirname(
            os.path.abspath(flat_patch_file)
        )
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
    except Exception as exc:
        print(f"Failed to generate plot: {exc}")
        traceback.print_exc()
        return 1


def cmd_plot_projection(args: argparse.Namespace) -> int:
    """Plot a projection patch file showing the 3D surface with cuts highlighted."""
    print("Starting Autoflatten Projection Plotting...")

    patch_file = args.patch
    if not os.path.exists(patch_file):
        print(f"Error: Patch file not found: {patch_file}")
        return 1

    subject_dir = args.subject_dir if args.subject_dir else None
    output_path = (
        os.path.abspath(args.output)
        if args.output
        else patch_file.replace(".3d", ".png")
    )

    print(f"Patch file: {patch_file}")
    if subject_dir:
        print(f"Subject directory: {subject_dir}")
    print(f"Output: {output_path}")

    try:
        result = plot_projection(
            patch_path=patch_file,
            subject_dir=subject_dir,
            output_path=output_path,
            overwrite=getattr(args, "overwrite", False),
        )
        print(f"Successfully saved projection plot: {result}")
        return 0
    except Exception as exc:
        print(f"Failed to generate projection plot: {exc}")
        traceback.print_exc()
        return 1


def cmd_render_snapshots(args: argparse.Namespace) -> int:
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
    except Exception as exc:
        print(f"Error rendering frames: {exc}")
        traceback.print_exc()
        return 1


def cmd_edit(args: argparse.Namespace) -> int:
    """Launch the real-time interactive cut-and-flatten web editor."""
    raw_subject_dir = args.subject_dir
    if raw_subject_dir == "fsaverage" and not os.path.isdir(raw_subject_dir):
        fsavg_dir = find_fsaverage_dir(args.subjects_dir)
        if fsavg_dir is None:
            print(
                "Error: Could not locate 'fsaverage'. Pass --subjects-dir or set "
                "$SUBJECTS_DIR / $FREESURFER_HOME."
            )
            return 1
        subject_dir = str(fsavg_dir)
    else:
        subject_dir = os.path.abspath(raw_subject_dir)
        if not os.path.isdir(subject_dir):
            print(f"Error: Subject directory not found: {subject_dir}")
            return 1

    try:
        from autoflatten.gui.server import run_gui_server
    except ImportError as exc:
        print(f"Error: {exc}")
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
            backend=args.backend,
            gui_mode="edit",
            templates_dir=getattr(args, "templates_dir", None),
            parcellations_dir=getattr(args, "parcellations_dir", None),
        )
    except Exception as exc:
        print(f"Error starting interactive editor server: {exc}")
        traceback.print_exc()
        return 1


def cmd_create_template(args: argparse.Namespace) -> int:
    """Launch the interactive GUI in Template Authoring Mode (defaults to fsaverage)."""
    if args.subject_dir:
        subject_dir = os.path.abspath(args.subject_dir)
        if not os.path.isdir(subject_dir):
            print(f"Error: Subject directory not found: {subject_dir}")
            return 1
    else:
        fsavg_dir = find_fsaverage_dir(args.subjects_dir)
        if fsavg_dir is None:
            print(
                "Error: Could not locate 'fsaverage' automatically. "
                "Provide --subjects-dir, --subject-dir, or set $SUBJECTS_DIR / $FREESURFER_HOME."
            )
            return 1
        subject_dir = str(fsavg_dir)

    try:
        from autoflatten.gui.server import run_gui_server
    except ImportError as exc:
        print(f"Error: {exc}")
        return 1

    try:
        return run_gui_server(
            subject_dir=subject_dir,
            hemi=args.hemi,
            subjects_dir=args.subjects_dir or str(Path(subject_dir).parent),
            host=args.host,
            port=args.port if args.port is not None else 8765,
            target_faces=args.target_faces,
            export_dir=None,
            open_browser=not args.no_browser,
            template_path=args.template_file,
            parcellation=getattr(args, "parcellation", None),
            patches=None,
            export_suffix="",
            auto_port=args.port is None,
            backend=args.backend,
            gui_mode="template",
            templates_dir=getattr(args, "templates_dir", None),
            parcellations_dir=getattr(args, "parcellations_dir", None),
            initial_template_name=getattr(args, "name", "") or "",
            template_output_path=getattr(args, "output", None),
        )
    except Exception as exc:
        print(f"Error starting template authoring studio: {exc}")
        traceback.print_exc()
        return 1


def add_projection_args(parser: argparse.ArgumentParser) -> None:
    """Add projection-related arguments to a parser."""
    parser.add_argument(
        "--template-file",
        help=(
            "Path to custom JSON template file or template name in the template library "
            "(e.g. 'atl')"
        ),
    )
    parser.add_argument(
        "--templates-dir",
        help=(
            "Override user template library directory "
            "(defaults to $AUTOFLATTEN_TEMPLATES_DIR or ~/.config/autoflatten/templates)"
        ),
    )
    parser.add_argument(
        "--patch-name",
        help=(
            "Optional patch name tag (e.g. 'atl' -> lh.autoflatten.atl.patch.3d). "
            "Defaults to the template's patch_name if set."
        ),
    )
    parser.add_argument(
        "--refine-geodesic",
        action="store_true",
        help=(
            "Enable geodesic refinement of projected cuts "
            "(off by default for lower distortion)"
        ),
    )


def add_flatten_args(parser: argparse.ArgumentParser) -> None:
    """Add unified, backend-agnostic flattening arguments to a parser."""
    choices = registered_backends()
    group = parser.add_argument_group("flattening options")
    group.add_argument(
        "--backend",
        type=normalize_backend_name,
        choices=choices,
        default=None,
        help=(
            f"Flattening backend ({', '.join(choices)}). "
            "Defaults to pyflatten or first available backend."
        ),
    )
    group.add_argument(
        "--preset",
        default="default",
        help=(
            "Named parameter preset for the chosen backend "
            "(e.g., default, fast, interactive, legacy_freesurfer)"
        ),
    )
    group.add_argument(
        "--backend-config",
        help="Path to JSON configuration file for the chosen backend",
    )
    group.add_argument(
        "--set",
        dest="backend_overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Override a backend configuration parameter (repeatable; "
            "supports dotted keys such as kring.k_ring=5 or stage3_iters=20)"
        ),
    )
    group.add_argument(
        "--n-cores",
        type=int,
        default=None,
        help=(
            "Number of CPU cores/threads to use (maps to BackendConfig.n_jobs; "
            "split across hemispheres when --parallel is set)"
        ),
    )
    group.add_argument(
        "--save-snapshots",
        dest="snapshot_path",
        nargs="?",
        const="AUTO",
        default=None,
        metavar="PATH",
        help=(
            "Save intermediate optimization UV snapshots as .npz. "
            "If PATH is omitted, saves alongside the flat patch."
        ),
    )
    group.add_argument(
        "--snapshot-every",
        type=int,
        default=None,
        help="Capture snapshot every N iterations/epochs",
    )
    group.add_argument(
        "--no-metrics",
        action="store_true",
        default=None,
        help="Skip writing <stem>.metrics.tsv and <stem>.metrics.json sidecar files",
    )


def add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add common directory/hemisphere/report arguments to a parser."""
    parser.add_argument(
        "--output-dir",
        help="Directory to save output files",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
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


def main() -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="autoflatten: Automatic Cortical Surface Flattening",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline (projection + flattening) using default backend:
  autoflatten /path/to/subjects/sub-01

  # Use coarse-to-fine PyFlatten or RIGA with a named preset and overrides:
  autoflatten /path/to/subjects/sub-01 --backend pyflatten_c2f --preset fast
  autoflatten /path/to/subjects/sub-01 --backend riga --set coarse_target_faces=4500

  # Author a reusable regional or cut template on fsaverage:
  autoflatten create-template --name atl

  # Interactively inspect/edit cuts in the browser:
  autoflatten edit /path/to/subjects/sub-01

  # Projection only (Unit 1):
  autoflatten project /path/to/subjects/sub-01

  # Flattening only (Unit 2):
  autoflatten flatten lh.autoflatten.patch.3d --backend pyflatten --preset fast

  # Generate an interactive HTML QC report:
  autoflatten report /path/to/subjects/sub-01
""",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # 'run' subcommand (also implicit default when first arg is a path)
    parser_run = subparsers.add_parser(
        "run", help="Run full pipeline (projection + flattening)"
    )
    parser_run.add_argument(
        "subject_dir",
        help="Path to FreeSurfer subject directory",
    )
    add_common_args(parser_run)
    add_projection_args(parser_run)
    add_flatten_args(parser_run)
    parser_run.set_defaults(func=cmd_run_full_pipeline)

    # 'project' subcommand (Unit 1)
    parser_project = subparsers.add_parser(
        "project",
        help="Run projection only (create .patch.3d file)",
    )
    parser_project.add_argument(
        "subject_dir",
        help="Path to FreeSurfer subject directory",
    )
    add_common_args(parser_project)
    add_projection_args(parser_project)
    parser_project.set_defaults(func=cmd_project)

    # 'flatten' subcommand (Unit 2)
    parser_flatten = subparsers.add_parser(
        "flatten",
        help="Flatten an existing .patch.3d file",
    )
    parser_flatten.add_argument(
        "patch_file",
        help="Path to the input patch file",
    )
    parser_flatten.add_argument(
        "--base-surface",
        help=(
            "Path to base surface file "
            "(auto-detects {hemi}.fiducial or {hemi}.smoothwm if omitted)"
        ),
    )
    parser_flatten.add_argument(
        "-o",
        "--output",
        help="Output path for flat patch file",
    )
    parser_flatten.add_argument(
        "--subject",
        help="Subject ID recorded in metrics/logs (also used by freesurfer backend)",
    )
    parser_flatten.add_argument(
        "--overwrite",
        action="store_true",
        default=None,
        help="Overwrite existing flat patch file (default: True)",
    )
    parser_flatten.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating the HTML QC report",
    )
    add_flatten_args(parser_flatten)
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
        "--patch-name",
        help="Optional patch name tag (e.g. 'atl' to inspect lh.autoflatten.atl.flat.patch.3d)",
    )
    parser_report.add_argument(
        "--hemispheres",
        choices=["lh", "rh", "both"],
        default="both",
        help="Hemispheres to include when target is a directory (default: both)",
    )
    parser_report.add_argument(
        "--backend",
        type=normalize_backend_name,
        choices=[*registered_backends(), "projection"],
        default=None,
        help="Override backend label (auto-detected from metrics/log files by default)",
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
        help="Path to custom JSON template file or template library name",
    )
    parser_edit.add_argument(
        "--templates-dir",
        help="Override user template library directory",
    )
    parser_edit.add_argument(
        "--parcellations-dir",
        help="Override user parcellations (.annot) library directory",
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
        "--backend",
        type=normalize_backend_name,
        choices=registered_backends(),
        default="riga",
        help="Flattening backend for interactive preview and full-res export (default: riga)",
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

    # 'create-template' subcommand
    parser_tpl = subparsers.add_parser(
        "create-template",
        help="Interactively author a reusable patch/cut template on fsaverage",
    )
    parser_tpl.add_argument(
        "--name",
        default="",
        help="Initial template / patch name (e.g. 'atl')",
    )
    parser_tpl.add_argument(
        "--subject-dir",
        default=None,
        help="Reference subject directory (auto-detects fsaverage if omitted)",
    )
    parser_tpl.add_argument(
        "--subjects-dir",
        default=None,
        help="FreeSurfer SUBJECTS_DIR containing fsaverage (optional)",
    )
    parser_tpl.add_argument(
        "--hemi",
        choices=["both", "lh", "rh"],
        default="both",
        help="Hemisphere(s) to load (default: both)",
    )
    parser_tpl.add_argument(
        "--template-file",
        default=None,
        help="Optional existing template path or library name to preload and refine",
    )
    parser_tpl.add_argument(
        "--templates-dir",
        default=None,
        help=(
            "Override user template library directory "
            "(defaults to $AUTOFLATTEN_TEMPLATES_DIR or ~/.config/autoflatten/templates)"
        ),
    )
    parser_tpl.add_argument(
        "--parcellation",
        default=None,
        help="FreeSurfer parcellation name (e.g. aparc, aparc.a2009s) or .annot path to preload",
    )
    parser_tpl.add_argument(
        "--parcellations-dir",
        default=None,
        help="Override user parcellations (.annot) library directory",
    )
    parser_tpl.add_argument(
        "-o",
        "--output",
        default=None,
        help=(
            "Optional custom output path or directory for saving the template JSON "
            "(defaults to the user template library)"
        ),
    )
    parser_tpl.add_argument(
        "--backend",
        type=normalize_backend_name,
        choices=registered_backends(),
        default="riga",
        help="Flattening backend for interactive preview (default: riga)",
    )
    parser_tpl.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host address (default: 127.0.0.1)",
    )
    parser_tpl.add_argument(
        "--port",
        type=int,
        default=None,
        help="HTTP/WebSocket server port (default: 8765; auto-increments if busy)",
    )
    parser_tpl.add_argument(
        "--target-faces",
        type=int,
        default=16000,
        help="Target face count for interactive coarse surface (default: 16000)",
    )
    parser_tpl.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not open a web browser window automatically",
    )
    parser_tpl.set_defaults(func=cmd_create_template)

    # Implicit 'run' when first arg looks like a subject path
    known_commands = {
        "project",
        "flatten",
        "report",
        "plot-flatmap",
        "plot-projection",
        "render-snapshots",
        "edit",
        "gui",
        "create-template",
        "run",
    }
    if (
        len(sys.argv) > 1
        and sys.argv[1] not in known_commands
        and not sys.argv[1].startswith("-")
    ):
        sys.argv.insert(1, "run")

    args = parser.parse_args()
    if hasattr(args, "func"):
        return args.func(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
