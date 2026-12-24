"""End-to-end cut projection runner (3D closed surface -> ``.patch.3d``)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.sparse import csgraph, csr_matrix

from ..io import create_patch_file, load_json, load_surface
from ..logging import restore_logging, setup_logging
from .config import (
    ProjectionConfig,
    patch_output_stem,
    resolve_template_path,
    sanitize_patch_name,
)
from .cuts import (
    ensure_continuous_cuts,
    fill_holes_in_patch,
    map_cuts_to_subject,
    refine_cuts_with_geodesic,
)


def _trim_disconnected_patch_fragments(
    polys: np.ndarray, n_verts: int, excluded_vertices: set[int]
) -> np.ndarray:
    """Return vertices belonging to smaller disconnected face components, if any."""
    excl_mask = np.zeros(n_verts, dtype=bool)
    if excluded_vertices:
        excl_arr = np.fromiter(excluded_vertices, dtype=np.int64)
        valid = (excl_arr >= 0) & (excl_arr < n_verts)
        excl_mask[excl_arr[valid]] = True

    rem_mask = ~(
        excl_mask[polys[:, 0]] | excl_mask[polys[:, 1]] | excl_mask[polys[:, 2]]
    )
    rem_faces = polys[rem_mask]
    if len(rem_faces) == 0:
        return np.empty(0, dtype=np.int64)

    u_verts, inv = np.unique(rem_faces, return_inverse=True)
    f_loc = inv.reshape(-1, 3)
    row = np.concatenate([f_loc[:, 0], f_loc[:, 1], f_loc[:, 2]])
    col = np.concatenate([f_loc[:, 1], f_loc[:, 2], f_loc[:, 0]])
    data = np.ones(len(row), dtype=np.int8)
    adj = csr_matrix((data, (row, col)), shape=(len(u_verts), len(u_verts)))
    adj = adj + adj.T
    n_comp, labels = csgraph.connected_components(adj, directed=False)
    if n_comp <= 1:
        return np.empty(0, dtype=np.int64)

    largest_cid = int(np.argmax(np.bincount(labels)))
    return u_verts[labels != largest_cid].astype(np.int64)


@dataclass
class ProjectionResult(os.PathLike[str]):
    """Result of projecting template cuts onto a hemisphere surface.

    Implements :class:`os.PathLike` so ``os.fspath(result)`` / ``Path(result)``
    resolve directly to :attr:`patch_path`.
    """

    patch_path: str
    subject: str
    hemi: str
    patch_name: str | None = None
    cuts: dict[str, int] = field(default_factory=dict)
    n_patch_vertices: int = 0
    n_total_vertices: int = 0
    elapsed_seconds: float = 0.0
    log_path: str | None = None
    skipped: bool = False

    def __fspath__(self) -> str:
        return self.patch_path


def project_hemisphere(
    subject_dir: str | Path,
    hemi: str,
    output_dir: str | Path | None = None,
    config: ProjectionConfig | None = None,
) -> ProjectionResult:
    """Run the projection phase to map template cuts and create a ``.patch.3d`` file.

    Parameters
    ----------
    subject_dir : str or Path
        Path to the FreeSurfer subject directory.
    hemi : {'lh', 'rh'}
        Hemisphere to process.
    output_dir : str or Path, optional
        Directory to save output files. Defaults to ``<subject_dir>/surf``.
    config : ProjectionConfig, optional
        Projection configuration options.

    Returns
    -------
    ProjectionResult
        Path to the created patch file along with cut counts and timing.
    """
    if hemi not in ("lh", "rh"):
        raise ValueError(f"hemi must be 'lh' or 'rh', got {hemi!r}")

    cfg = config or ProjectionConfig()
    subject_dir_str = os.path.abspath(os.fspath(subject_dir))
    subject = Path(subject_dir_str).name
    subjects_dir = str(Path(subject_dir_str).parent)

    if output_dir is None:
        out_dir_str = os.path.join(subject_dir_str, "surf")
    else:
        out_dir_str = os.fspath(output_dir)
    os.makedirs(out_dir_str, exist_ok=True)

    resolved_template = resolve_template_path(
        cfg.template_file, templates_dir=cfg.templates_dir
    )
    template_data = load_json(str(resolved_template))

    if cfg.patch_name is not None:
        effective_patch_name = sanitize_patch_name(cfg.patch_name)
    else:
        raw_tpl_pname = template_data.get("patch_name")
        effective_patch_name = (
            sanitize_patch_name(raw_tpl_pname)
            if isinstance(raw_tpl_pname, str) and raw_tpl_pname.strip()
            else None
        )

    source_subject = (
        str(template_data.get("source_subject")).strip()
        if isinstance(template_data.get("source_subject"), str)
        and str(template_data.get("source_subject")).strip()
        else "fsaverage"
    )

    stem = patch_output_stem(hemi, effective_patch_name)
    patch_file = os.path.join(out_dir_str, f"{stem}.patch.3d")
    log_base = os.path.join(out_dir_str, f"{stem}.projection")
    log_path = f"{log_base}.log"

    if os.path.exists(patch_file) and not cfg.overwrite:
        if cfg.verbose:
            print(
                f"Patch file {patch_file} already exists, skipping (use --overwrite to force)"
            )
        return ProjectionResult(
            patch_path=patch_file,
            subject=subject,
            hemi=hemi,
            patch_name=effective_patch_name,
            log_path=log_path if os.path.isfile(log_path) else None,
            skipped=True,
        )

    original_stdout, log_file = setup_logging(log_base, verbose=cfg.verbose)
    start_time = time.time()

    try:
        print("Autoflatten Projection Log")
        print("=" * 60)
        print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        print()
        print(f"Subject: {subject}")
        print(f"Hemisphere: {hemi}")
        if effective_patch_name:
            print(f"Patch name: {effective_patch_name}")
        print(f"Subject directory: {subject_dir_str}")
        print(f"Output directory: {out_dir_str}")

        print("\nTemplate Loading")
        print("-" * 16)
        print(f"Template file: {resolved_template}")
        print(f"Source subject: {source_subject}")

        vertex_dict = {}
        prefix = f"{hemi}_"
        for key, value in template_data.items():
            if key.startswith(prefix) and isinstance(value, list):
                new_key = key[len(prefix) :]
                vertex_dict[new_key] = np.array(value)
                print(f"  {new_key}: {len(value)} vertices")

        if not vertex_dict:
            raise ValueError(
                f"Template {resolved_template} contains no '{prefix}*' entries for "
                f"hemisphere '{hemi}'."
            )

        print("\nCut Mapping (sphere.reg KDTree)")
        print("-" * 28)
        step_start = time.time()
        vertex_dict_mapped = map_cuts_to_subject(
            vertex_dict,
            subject,
            hemi,
            source_subject=source_subject,
            subjects_dir=subjects_dir,
        )
        step_elapsed = time.time() - step_start
        print(f"Mapping completed in {step_elapsed:.2f}s")
        for key, vertices in vertex_dict_mapped.items():
            orig_count = len(vertex_dict.get(key, []))
            mapped_count = len(vertices)
            print(f"  {key}: {orig_count} -> {mapped_count} vertices")

        pts, polys = load_surface(subject, "inflated", hemi, subjects_dir=subjects_dir)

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

        if cfg.refine_geodesic:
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

        print("\nPatch Creation")
        print("-" * 14)
        print(f"Surface loaded: {len(pts)} vertices, {len(polys)} faces")

        excluded_vertices = set()
        for vertices in vertex_dict_fixed.values():
            excluded_vertices.update(int(v) for v in vertices)

        # Trim any disconnected small fragments BEFORE hole filling so island
        # outer boundaries are not mistaken for internal holes.
        trim_verts = _trim_disconnected_patch_fragments(
            polys, len(pts), excluded_vertices
        )
        all_trimmed: set[int] = set()
        if trim_verts.size > 0:
            print(f"Trimmed {len(trim_verts)} vertices in disconnected fragment(s)")
            all_trimmed.update(int(v) for v in trim_verts)
            excluded_vertices.update(all_trimmed)

        print("\nHole Filling")
        print("-" * 12)
        step_start = time.time()
        hole_vertices = fill_holes_in_patch(polys, excluded_vertices)
        step_elapsed = time.time() - step_start
        if hole_vertices:
            print(f"Filled {len(hole_vertices)} hole boundary vertices")
            vertex_dict_fixed["_hole_fill"] = np.array(sorted(hole_vertices))
            excluded_vertices.update(int(v) for v in hole_vertices)
            post_trim = _trim_disconnected_patch_fragments(
                polys, len(pts), excluded_vertices
            )
            if post_trim.size > 0:
                print(
                    f"Trimmed {len(post_trim)} vertices disconnected after hole filling"
                )
                all_trimmed.update(int(v) for v in post_trim)
        else:
            print("No holes detected")
        if all_trimmed:
            vertex_dict_fixed["_disconnected_trim"] = np.array(
                sorted(all_trimmed), dtype=np.int64
            )
        print(f"Hole filling completed in {step_elapsed:.2f}s")

        print("\nPatch File Creation")
        print("-" * 19)
        step_start = time.time()
        patch_file, patch_vertices = create_patch_file(
            patch_file, pts, polys, vertex_dict_fixed
        )
        step_elapsed = time.time() - step_start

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
        print(f"Log file: {log_path}")

        elapsed = time.time() - start_time
        print()
        print("=" * 60)
        print(f"Total time: {elapsed:.2f} seconds")
        print(f"Finished: {time.strftime('%Y-%m-%d %H:%M:%S')}")

        cuts_counts = {k: int(len(v)) for k, v in vertex_dict_fixed.items()}

    finally:
        restore_logging(original_stdout, log_file)

    return ProjectionResult(
        patch_path=patch_file,
        subject=subject,
        hemi=hemi,
        patch_name=effective_patch_name,
        cuts=cuts_counts,
        n_patch_vertices=n_patch_vertices,
        n_total_vertices=len(pts),
        elapsed_seconds=elapsed,
        log_path=log_path,
        skipped=False,
    )
