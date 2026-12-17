# AGENTS.md

Architectural guide and developer conventions for `autoflatten`.

## Overview & Two-Unit Architecture

`autoflatten` is split into two independent, decoupled pipeline units built on a shared, JAX-free foundation:

- **Shared Foundation (JAX-free)**:
  - `autoflatten/io.py`: FreeSurfer surface/patch/label/annot/LUT and JSON I/O (`read_surface`, `find_base_surface`, `read_patch`, `write_patch`, `extract_patch_faces`, `load_json`, `save_json`).
  - `autoflatten/mesh.py`: Topology validation and mesh utilities (`TopologyError`, `remove_isolated_vertices`, `remove_small_components`, `validate_topology`, `count_boundary_loops`, `freesurfer_projection`, `align_to_freesurfer_orientation*`).
  - `autoflatten/distance.py`: Numba-accelerated k-ring geodesic distance computation (`compute_kring_geodesic_distances`, `prepare_metric_data`, `distance_optimal_scale`).
  - `autoflatten/metrics.py`: Standardized flatmap quality-control metrics and fMRIPrep/MRIQC-style sidecar I/O (`METRICS_TSV_COLUMNS`, `compute_flatmap_metrics`, `write_metrics_sidecars`, `read_metrics_sidecar`).
  - `autoflatten/logging.py`: Per-run stdout tee logging (`setup_logging`, `restore_logging`).
- **Unit 1 — Projection (`autoflatten.project`)**:
  - Maps template cuts (default `autoflatten/project/default_templates/fsaverage_cuts_template.json`) via `sphere.reg` onto a subject surface, enforces cut continuity, fills holes, and writes `.patch.3d`.
  - Exports: `ProjectionConfig`, `ProjectionResult` (`os.PathLike`), `project_hemisphere()`, plus template/cut helpers.
  - **Constraint**: `autoflatten.project` must NEVER import `autoflatten.backend` or `jax`.
- **Unit 2 — Flattening (`autoflatten.backend` & `autoflatten.flatten`)**:
  - Singular Himalaya-style package allowing `from autoflatten.backend import freesurfer, pyflatten, pyflatten_c2f, riga`.
  - Registered backends:
    - `pyflatten` (`indigo`): Single-scale JAX-accelerated FreeSurfer-style optimizer.
    - `pyflatten_c2f` (`violet`): Coarse-to-fine multigrid JAX optimizer.
    - `riga` (`emerald`): Multiscale second-order Geodesic-ARAP CPU solver (0 flips, JAX-free).
    - `freesurfer` (`amber`): Wrapper around FreeSurfer `mris_flatten`.
  - **Constraint**: `autoflatten.backend` must NEVER import `autoflatten.project`, and importing `autoflatten` or `autoflatten.backend` (including `pyflatten` and `pyflatten_c2f`) must keep `jax` lazy-loaded (`"jax" not in sys.modules` until a JAX solver runs).

## Unified Backend Contract

Every backend subclasses `FlattenBackend` (`autoflatten/backend/base.py`) and pairs with a `BackendConfig` subclass:

- `BackendConfig` fields shared across all backends: `n_jobs`, `verbose`, `overwrite`, `save_metrics`, `snapshot_path`, `snapshot_every`.
- **Named presets instead of boolean flags**: `Config.from_preset(name)` (e.g., `"default"`, `"fast"`, `"interactive"`, `"legacy_freesurfer"`).
- **Strict overrides**: `cfg.with_overrides(updates, strict=True)` accepts dicts or `KEY=VALUE` sequences with dotted nested keys (e.g., `"kring.k_ring=5"`, `"coarse.target_faces=8000"`); unknown keys raise `ValueError`.
- **Single execution signature**:
  - `backend.flatten(patch_path, surface_path, output_path, config=None, *, preset="default", overrides=None, n_jobs=None, verbose=None, overwrite=None, save_metrics=None, snapshot_path=None, snapshot_every=None, subject=None, snapshot_callback=None, snapshot_min_interval_s=0.0, should_cancel=None) -> FlattenResult`
  - `FlattenResult` implements `os.PathLike[str]` (`os.fspath(res)` returns `output_path`) and holds `metrics`, `elapsed_seconds`, `log_path`, `metrics_tsv_path`, `metrics_json_path`, `snapshot_path`, `skipped`.
  - In-memory solvers (`supports_in_memory = True`) also implement `flatten_mesh(...) -> MeshFlattenResult` and `interactive_config(n_vertices=..., warm_start=...)`.
- **Do not add backend-name branches to consumers**:
  - `autoflatten/cli.py`, `autoflatten/report.py`, `autoflatten/_report_template.py`, and `autoflatten/gui/` must remain backend-agnostic (use `get_backend()`, `get_backend_metadata()`, `badge_tone`, `--preset`, `--backend-config`, `--set KEY=VALUE`, and `BackendConfig` introspection).

## Standardized Metrics Sidecars

Unless `save_metrics=False` (`--no-metrics`), `FlattenBackend.flatten()` writes two sidecars next to `<stem>.flat.patch.3d`:

- `<stem>.metrics.tsv`: Single-row TSV with fixed `METRICS_TSV_COLUMNS` header so outputs across subjects, hemispheres, and backends can be concatenated directly.
- `<stem>.metrics.json`: Full provenance (version, subject, hemi, backend, label, preset, resolved config, `qc_status`, `qc_checks`, metrics, file paths).

## Development & Verification

- Use the environment's Python via module mode from the repo root so imports resolve to the working tree:
  ```bash
  python -m pytest
  python -m pytest autoflatten/tests/test_backend.py autoflatten/tests/test_cli.py
  ```
- Code formatting and linting (NumPy-style docstrings, Python 3.10+):
  ```bash
  ruff format --check .
  ruff check autoflatten scripts
  ```
- Default template edits belong in `autoflatten/project/default_templates/fsaverage_cuts_template.json` (ensure `pyproject.toml` and `MANIFEST.in` include it).
