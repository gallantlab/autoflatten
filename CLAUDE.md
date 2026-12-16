# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

AutoFlatten is a Python pipeline for automatically creating flattened versions of FreeSurfer cortical surfaces. The pipeline maps template cuts from fsaverage to individual subjects using FreeSurfer's surface-based registration, then creates patch files and runs surface flattening to produce 2D flat representations.

Benchmarks, autoresearch experiments, and paper figures live in the separate
`gallantlab/autoflatten-paper` repository, not here. Keep this repository limited to the
public package, its tests, docs, and user-facing scripts.

**Key feature**: AutoFlatten supports three flattening backends:
- **pyflatten** (default): JAX-accelerated Python implementation with vectorized optimization
- **riga**: Multiscale second-order Geodesic-ARAP CPU solver (zero flips, JAX-free)
- **freesurfer**: Traditional FreeSurfer mris_flatten wrapper

## Development Commands

### Installation
```bash
pip install -e .              # Install package in development mode
pip install -e ".[test]"      # Install with test dependencies
```

### Testing

**Run tests:**
```bash
pytest                        # Run all tests
pytest --cov=autoflatten      # Run tests with coverage report
pytest -k test_name           # Run specific test by name
pytest autoflatten/tests/test_core.py  # Run specific test file
```

### Code Quality
```bash
pre-commit install            # Install pre-commit hooks
pre-commit run --all-files    # Run all pre-commit checks manually
ruff format .                 # Format code (used by pre-commit)
```

The project uses pre-commit hooks for:
- trailing-whitespace, end-of-file-fixer
- YAML/JSON/TOML validation
- ruff formatting (Python)
- codespell (spell checking)

### Git Workflow

**Pre-commit hooks**: If pre-commit hooks modify files (e.g., ruff formatting, trailing whitespace fixes), the commit will fail. Simply re-add the modified files and run the commit again:

```bash
git add -u && git commit -m "Your message"
```

### Running the CLI
```bash
# Full pipeline (projection + flattening):
autoflatten /path/to/subjects/sub-01

# Launch interactive real-time cut-and-flatten web editor (loads both hemispheres by default; alias: `autoflatten gui`):
autoflatten edit /path/to/subjects/sub-01
autoflatten edit /path/to/subjects/sub-01 --parcellation aparc

# Projection only (create patch file):
autoflatten project /path/to/subjects/sub-01

# Flatten an existing patch file:
autoflatten flatten lh.autoflatten.patch.3d

# Use RIGA multiscale second-order backend:
autoflatten /path/to/subjects/sub-01 --backend riga

# Use FreeSurfer backend instead of pyflatten:
autoflatten /path/to/subjects/sub-01 --backend freesurfer

# Speed preset (robust_fast: fewer neighbors/ring, fewer line-search points):
autoflatten flatten lh.autoflatten.patch.3d --fast

# Use the legacy FreeSurfer-style normal-axis initial projection instead of the
# default flip-free Tutte init (also re-enables initial negative-area removal):
autoflatten flatten lh.autoflatten.patch.3d --init freesurfer --neg-area

# Generate an interactive HTML QC report from existing outputs:
autoflatten report /path/to/subjects/sub-01
autoflatten report lh.autoflatten.flat.patch.3d

# Plot a 3D projection surface with cuts (static PNG):
autoflatten plot-projection lh.autoflatten.patch.3d --subject-dir /path/to/subject/surf

# Plot a flattened surface (static PNG):
autoflatten plot-flatmap lh.autoflatten.flat.patch.3d --subject-dir /path/to/subject/surf

# Capture optimization snapshots for animation:
autoflatten flatten lh.autoflatten.patch.3d --save-snapshots snapshots.npz

# Render animation frames from snapshots:
autoflatten render-snapshots snapshots.npz --subject-dir /path/to/subject
```

## Code Style

- **Docstrings**: NumPy format (see `.github/copilot-instructions.md`)
- **Testing**: pytest framework
- **Python compatibility**: 3.10+

## Architecture Overview

### Module Structure

```
autoflatten/
  animation.py          # Snapshot capture and animation frame rendering
  cli.py                # CLI with run/edit/project/flatten/report/plot-projection/plot-flatmap/render-snapshots
  config.py             # Configuration and template paths
  core.py               # Graph algorithms for cut processing
  freesurfer.py         # FreeSurfer I/O (.annot, LUT, labels, patches, surfaces) and wrappers
  report.py             # Interactive HTML QC report generation and mesh compression
  _report_template.py   # Self-contained HTML/CSS/WebGL template for QC reports
  template.py           # Template creation utilities
  utils.py              # JSON I/O with NumPy handling
  viz.py                # Matplotlib-based static PNG visualization

  gui/                  # Real-time interactive cut-and-flatten web GUI (JAX-free)
    __init__.py         # Exports: RealtimeFlattenEngine, make_app, run_gui_server
    engine.py           # Coarse 8k/16k decimation, RIGA solver, cuts, sub-patches, parcellations
    server.py           # Tornado HTTP + WebSocket streaming server (autoflatten edit / autoflatten gui)
    static/index.html   # WebGL2 (with WebGL1 fallback) 3D + 2D full-res UV lift studio (Simple & Advanced modes)

  flatten/              # JAX-accelerated flattening algorithm
    __init__.py         # Exports: SurfaceFlattener, FlattenConfig, etc.
    algorithm.py        # SurfaceFlattener class and optimization functions
    config.py           # Configuration dataclasses
    distance.py         # K-ring geodesic distance computation
    energy.py           # Energy functions and gradients

    init.py             # Tutte/LSCM flip-free initialization & prolongation
    mesh_utils.py       # JAX-free topology, projection, and snapshot helpers
    riga.py             # RIGA multiscale second-order solver (RigaFlattener, RigaConfig)

  backends/             # Backend abstraction
    __init__.py         # get_backend(), available_backends()
    base.py             # Abstract FlattenBackend class
    freesurfer.py       # FreeSurfer mris_flatten wrapper
    pyflatten.py        # pyflatten wrapper
    riga.py             # RIGA wrapper
```

### Pipeline Flow

The CLI supports four main modes:

1. **Full Pipeline** (`autoflatten /path/to/subject`): Projection + Flattening
2. **Projection Only** (`autoflatten project /path/to/subject`): Creates patch file
3. **Flatten Only** (`autoflatten flatten PATCH_FILE`): Flattens existing patch
4. **Interactive Editor** (`autoflatten edit /path/to/subject` / `cmd_edit()`): Browser-based real-time RIGA cut editor and flattener

#### Projection Phase

1. **Template Loading** ([config.py](autoflatten/config.py), [template.py](autoflatten/template.py))
   - Default: `fsaverage_cuts_template.json` contains medial wall + 5 anatomical cuts
   - Templates stored in `autoflatten/default_templates/`
   - **Template format is general**: a template JSON maps `{hemi}_<region>` keys to lists of fsaverage vertex indices to *exclude*, and the patch is the complement (whatever survives). Any region can serve as a template — e.g. take a single anatomical parcel, make its complement the cut region, and the parcel comes out as the patch. See `benchmark/parcel_template_demo.py` in the gallantlab/autoflatten-paper repository for a worked example deriving a template from a FreeSurfer parcellation (aparc/Desikan-Killiany `.annot`).
   - Continuity repair treats every key as a thin 1D cut except the solid regions `mwall` and `excluded` (and `_`-prefixed internal keys); name any solid 2D removed region one of those, or its pieces get joined by paths through the patch. Geodesic refinement only special-cases `mwall`, so don't combine `--refine-geodesic` with an `excluded`-region template.

2. **Cut Mapping** ([core.py](autoflatten/core.py):`map_cuts_to_subject`)
   - Uses FreeSurfer's `mri_label2label` to map template cuts to target subject
   - Leverages FreeSurfer's surface-based registration (sphere.reg files)

3. **Cut Continuity** ([core.py](autoflatten/core.py):`ensure_continuous_cuts`)
   - Fixes disconnected cuts after mapping using NetworkX graphs
   - Finds connected components and connects them via shortest paths

4. **Geodesic Refinement** ([core.py](autoflatten/core.py):`refine_cuts_with_geodesic`)
   - Replaces mapped cuts with geodesic shortest paths between endpoints
   - **Off by default** (continuity-only); enable with `--refine-geodesic`

5. **Patch File Creation** ([freesurfer.py](autoflatten/freesurfer.py):`create_patch_file`)
   - Generates FreeSurfer-compatible patch file
   - Output: `{hemi}.autoflatten.patch.3d`

#### Flattening Phase

**pyflatten backend** (default):
- JAX-accelerated gradient descent with vectorized line search
- Flip-free (Tutte) initial projection by default, so the initial negative-area-removal
  phase is skipped: init → epoch_1 → epoch_2 → epoch_3 → final NAR
- FreeSurfer-style convergence criteria
- Final spring smoothing for visual quality
- Output: `{hemi}.autoflatten.flat.patch.3d` + log file

**riga backend** (`--backend riga`):
- Pure-CPU multiscale second-order solver (`RigaFlattener`, `RigaConfig`) with no JAX dependency
- Coarse exact-fine-geodesic Anderson-accelerated SMACOF + ARAP -> guarded coarse equiareal Sobolev L-BFGS -> positive-cotangent harmonic lift & Garanzha untangling -> untethered fine equiareal Sobolev L-BFGS (`--riga-config`, `--fast`)
- Output: `{hemi}.autoflatten.flat.patch.3d` + log file

**freesurfer backend**:
- Wraps FreeSurfer's `mris_flatten` command
- Uses temporary directory isolation
- Parameters: seed, distances, iterations, dilations, passes, tolerance

### Key Modules

- **[cli.py](autoflatten/cli.py)**: Command-line interface
  - `cmd_run_full_pipeline()`: Full pipeline
  - `cmd_project()`: Projection only
  - `cmd_flatten()`: Flattening only
  - `cmd_plot_projection()`: 3D surface visualization with cuts
  - `cmd_plot_flatmap()`: 2D flatmap visualization
  - `cmd_render_snapshots()`: Render animation frames from snapshots
  - Supports parallel hemisphere processing with `--parallel`

- **[flatten/](autoflatten/flatten/)**: JAX-accelerated flattening
  - `SurfaceFlattener`: Main class orchestrating optimization
  - `FlattenConfig`: Configuration with phases, k-ring params, convergence settings
  - Energy functions: metric distortion (J_d) and area energy (J_a)
  - K-ring geodesic distance computation with Numba acceleration

- **[backends/](autoflatten/backends/)**: Backend abstraction
  - `FlattenBackend`: Abstract base class
  - `PyflattenBackend`: JAX-accelerated implementation
  - `RigaBackend`: Multiscale second-order CPU implementation
  - `FreeSurferBackend`: mris_flatten wrapper
  - `get_backend()`, `available_backends()`: Registry functions

- **[report.py](autoflatten/report.py)**: Self-contained interactive HTML QC reports
  - Generated automatically after `run`, `project`, and `flatten` (skip with `--no-report`)
  - Standalone `autoflatten report` subcommand to regenerate reports from existing outputs
  - Displays backend badge (`pyflatten`, `riga`, `freesurfer`, `projection`), QC status gates, topology/injectivity/distance/area/angular metrics, SVG histograms, and low-size compressed interactive WebGL 3D + 2D surface viewers with cross-linked 2D ↔ 3D inspection

- **[viz.py](autoflatten/viz.py)**: Matplotlib-based static PNG visualization
  - `plot_projection()`: 3D surface with cuts highlighted (medial, ventral, frontal views)
  - `plot_flatmap()`: Three-panel plot (flatmap + metric distortion + histogram)
  - Shows flipped triangles in red, boundary vertices in blue
  - Computes per-vertex metric distortion (% error between 2D and 3D distances)
  - Parses log file for optimization results

- **[animation.py](autoflatten/animation.py)**: Flattening animation
  - `SnapshotCollector`: Callback that captures UV snapshots during optimization
  - `render_snapshot_frames()`: Renders snapshots as PNG frames with curvature or distortion coloring
  - Hold-frame pacing at phase transitions for natural video timing

- **[freesurfer.py](autoflatten/freesurfer.py)**: FreeSurfer interface
  - Surface and patch file I/O (binary format)
  - `mris_flatten` wrapper with temporary directory isolation

### FreeSurfer Integration

**Requirements (for projection phase):**
- FreeSurfer 7.0+ must be installed
- `FREESURFER_HOME` and `SUBJECTS_DIR` environment variables must be set
- FreeSurfer binaries must be in PATH (`mri_label2label`, etc.)

**Note**: The pyflatten backend does NOT require FreeSurfer for flattening,
only for the projection phase (cut mapping).

### Pyflatten Algorithm

The pyflatten backend implements FreeSurfer-style optimization with JAX:

1. **Initial Projection**: Flip-free Tutte embedding by default (`init_method="tutte"`)
   - Harmonic map with the boundary pinned to a circle; guaranteed injective (zero
     flipped triangles) for disk topology, per Tutte's theorem
   - Because the start is already flip-free, the initial negative-area-removal (NAR)
     phase is off by default (`negative_area_removal.enabled = False`)
   - `init_method="lscm"` (least-squares conformal, lower angle distortion but not
     guaranteed flip-free) and `init_method="freesurfer"` (the legacy normal-axis
     projection, which does need initial NAR) are also available

2. **K-ring Distance Computation**: Geodesic distances to k-hop neighbors
   - Numba-accelerated Dijkstra's algorithm
   - Angular sampling for efficient memory usage

3. **FreeSurfer-style 3-Epoch Optimization**:
   - Epoch 1: Area-dominant (l_nlarea=1.0, l_dist=0.1)
   - Epoch 2: Balanced (l_nlarea=1.0, l_dist=1.0)
   - Epoch 3: Distance-dominant (l_nlarea=0.1, l_dist=1.0)
   - Final negative area removal (tighter tolerance; a separate, later phase that
     stays on by default regardless of `init_method`)

4. **Energy Functions**:
   - J_d: Metric distortion (preserve geodesic distances)
   - J_a: Area energy (prevent flipped triangles)

5. **Vectorized Line Search**: Log-spaced step sizes with quadratic refinement

6. **Final Spring Smoothing**: Laplacian smoothing for visual quality

### Configuration

```python
from autoflatten.flatten import FlattenConfig, SurfaceFlattener

config = FlattenConfig()  # defaults: Tutte init, initial NAR off, k_ring=7, n_neighbors_per_ring=12
config.kring.k_ring = 10  # e.g. widen the neighborhood size
config.init_method = "freesurfer"  # opt back into the legacy normal-axis projection

flattener = SurfaceFlattener(config)
flattener.load_data("lh.patch.3d", "lh.smoothwm")  # or lh.fiducial
flattener.compute_kring_distances()
flattener.prepare_optimization()
uv = flattener.run()
flattener.save_result(uv, "lh.flat.patch.3d")
```

## Testing Notes

- Tests require FreeSurfer installation (many are skipped if FreeSurfer unavailable)
- Test files use fixtures and mocking to avoid requiring real subject data
- Tests in [test_freesurfer.py](autoflatten/tests/test_freesurfer.py) validate:
  - Binary format reading/writing (labels, patches)
  - Temporary directory isolation behavior
- Tests in [test_core.py](autoflatten/tests/test_core.py) validate graph algorithms
- Tests in [test_template.py](autoflatten/tests/test_template.py) validate template operations

## Important Implementation Details

1. **Graph weights use fiducial surface**: Pathfinding uses fiducial surface for anatomical accuracy.

2. **Hemisphere processing can be parallel**: Use `--parallel` flag to process LH and RH simultaneously.

3. **pyflatten is the default backend**: Installed by default with all dependencies. Falls back to FreeSurfer if JAX unavailable.

4. **Output location flexibility**: `--output-dir` recommended to keep outputs separate from subject data.

5. **Log files**: pyflatten creates detailed log files (`*.flat.patch.3d.log`) with optimization progress and final metrics.

6. **Base surface auto-detection**: For the full pipeline, automatically uses `{hemi}.fiducial` (falls back to `{hemi}.smoothwm`) from the subject's surf/ directory. For `flatten` subcommand, use `--base-surface` to specify a custom path.
