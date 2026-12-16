# Detailed Options

This page describes all available CLI commands and options.

autoflatten provides a CLI with seven commands:

| Command | Description |
|---------|-------------|
| `autoflatten /path/to/subject` | Full pipeline: projection + flattening + HTML QC report |
| `autoflatten edit /path/to/subject` | Interactively inspect and edit cuts or patches in the browser (alias: `autoflatten gui`) |
| `autoflatten project /path/to/subject` | Projection only: create patch file + projection HTML report |
| `autoflatten flatten PATCH_FILE` | Flattening only: flatten existing patch + HTML QC report |
| `autoflatten report TARGET` | Generate an interactive HTML QC report from existing outputs |
| `autoflatten plot-projection PATCH` | Plot 3D surface with cuts highlighted (static PNG) |
| `autoflatten plot-flatmap FLAT_PATCH` | Plot 2D flatmap with distortion metrics (static PNG) |
| `autoflatten render-snapshots NPZ` | Render animation frames from optimization snapshots |

## Full Pipeline

Process a subject through the complete pipeline (projection + flattening):

```bash
# Basic usage with default pyflatten backend
autoflatten /path/to/subjects/sub-01 --output-dir /path/to/output

# Use coarse-to-fine PyFlatten backend
autoflatten /path/to/subjects/sub-01 --backend pyflatten_c2f

# Use RIGA multiscale second-order backend with a named preset
autoflatten /path/to/subjects/sub-01 --backend riga --preset fast

# Use FreeSurfer backend instead
autoflatten /path/to/subjects/sub-01 --backend freesurfer

# Override any backend parameter via JSON config or --set KEY=VALUE
autoflatten /path/to/subjects/sub-01 --backend pyflatten --set kring.k_ring=5 --set verbose=false

# Process both hemispheres in parallel
autoflatten /path/to/subjects/sub-01 --parallel

# Process only left hemisphere
autoflatten /path/to/subjects/sub-01 --hemispheres lh
```

## Projection Only

Create patch files without running the flattening step:

```bash
autoflatten project /path/to/subjects/sub-01 --output-dir /path/to/output
```

This creates `{hemi}.autoflatten.patch.3d` files that can be flattened later.

## Flattening Only

Flatten an existing patch file:

```bash
# Basic usage
autoflatten flatten lh.autoflatten.patch.3d

# Specify base surface explicitly
autoflatten flatten lh.autoflatten.patch.3d --base-surface /path/to/lh.smoothwm

# Customize backend parameters via --preset or --set KEY=VALUE
autoflatten flatten lh.autoflatten.patch.3d --preset fast --set kring.k_ring=25 --set kring.n_neighbors_per_ring=40
```

## Interactive Editor

Launch the real-time browser editor to inspect flatmaps, drag-edit cuts, overlay FreeSurfer `.annot` parcellations, switch between `8k` and `16k` coarse mesh resolutions, or author custom regional patches (see [Interactive Editor](interactive-editor.md) for the full guide):

```bash
# Open interactive editor with both hemispheres side-by-side
autoflatten edit /path/to/subjects/sub-01

# Preload FreeSurfer aparc parcellation (or pass --hemi lh / --hemi rh)
autoflatten edit /path/to/subjects/sub-01 --parcellation aparc

# Headless server on custom port without opening a local browser
autoflatten edit /path/to/subjects/sub-01 --port 8765 --no-browser
```

| Option | Default | Description |
|--------|---------|-------------|
| `--hemi` | `both` | Hemisphere(s) to load and flatten (`both`, `lh`, or `rh`) |
| `--parcellation` | - | FreeSurfer parcellation name (`aparc`, `aparc.a2009s`, `aparc.DKTatlas`) or `.annot` path to preload |
| `-o`, `--output-dir` | subject's `surf/` | Output directory for exported `.patch.3d` and `*_cuts.json` files |
| `--subjects-dir` | parent of `subject_dir` | FreeSurfer `SUBJECTS_DIR` containing `fsaverage` |
| `--template-file` | built-in template | Custom JSON template file defining default cuts |
| `--target-faces` | `16000` | Initial coarse mesh face count (`16000` ≈ 8k vertices, `32000` ≈ 16k vertices) |
| `--host` | `127.0.0.1` | Bind host address |
| `--port` | `8765` | HTTP/WebSocket server port |
| `--no-browser` | `False` | Do not open a browser window automatically |

## Visualization & QC Reports

### Generate Interactive HTML QC Report

HTML QC reports are created automatically at the end of `autoflatten`, `autoflatten project`, and `autoflatten flatten` (pass `--no-report` to skip). You can also generate or regenerate a report from existing outputs at any time:

```bash
# Report for a subject directory (both hemispheres)
autoflatten report /path/to/subjects/sub-01

# Report for a subject whose outputs live in a separate directory
autoflatten report /path/to/subjects/sub-01 --output-dir /path/to/output

# Report for a single flat patch file
autoflatten report lh.autoflatten.flat.patch.3d -o lh_qc.html
```

### Plot 3D Projection (Static PNG)

Plot the 3D surface with cuts highlighted from multiple views:

```bash
# Basic usage (auto-detects subject directory from patch location)
autoflatten plot-projection lh.autoflatten.patch.3d

# Specify subject directory explicitly
autoflatten plot-projection lh.autoflatten.patch.3d --subject-dir /path/to/subject/surf

# Custom output path
autoflatten plot-projection lh.autoflatten.patch.3d --output /path/to/output.png
```

This generates a three-panel view (medial, ventral, frontal) showing the surface with cut vertices highlighted in red.

### Plot 2D Flatmap

Plot a flattened surface with quality metrics:

```bash
# Basic usage (auto-detects base surface)
autoflatten plot-flatmap lh.autoflatten.flat.patch.3d

# Specify subject directory for base surface lookup
autoflatten plot-flatmap lh.autoflatten.flat.patch.3d --subject-dir /path/to/subject/surf

# Custom output path
autoflatten plot-flatmap lh.autoflatten.flat.patch.3d --output /path/to/output.png
```

This generates a three-panel visualization showing:

- The flattened mesh with flipped triangles highlighted
- Per-vertex metric distortion map
- Distortion distribution histogram

## Animation

You can capture the optimization process as a video to visualize how the surface is flattened over time. This is a two-step process: first capture snapshots during flattening, then render them as frames.

### Step 1: Capture Snapshots

Add `--save-snapshots` when running `flatten` or the full pipeline:

```bash
# During flattening
autoflatten flatten lh.autoflatten.patch.3d --save-snapshots snapshots.npz

# During full pipeline
autoflatten /path/to/subjects/sub-01 --save-snapshots snapshots.npz

# Control snapshot frequency (default: every 10 iterations)
autoflatten flatten lh.autoflatten.patch.3d --save-snapshots snapshots.npz --snapshot-every 5
```

When processing both hemispheres, snapshot paths are automatically prefixed per hemisphere (e.g., `lh.snapshots.npz`, `rh.snapshots.npz`).
### Step 2: Render Frames

```bash
# Basic rendering with curvature shading
autoflatten render-snapshots snapshots.npz --subject-dir /path/to/subject

# Show area distortion instead of curvature
autoflatten render-snapshots snapshots.npz --color-mode distortion

# Customize output
autoflatten render-snapshots snapshots.npz \
    --output-dir my_frames \
    --n-frames 60 \
    --fps 10 \
    --dpi 200
```

### Step 3: Assemble Video

Use ffmpeg to combine the frames into a video:

```bash
ffmpeg -r 15 -i flatten_frames/frame_%04d.png \
    -c:v libx264 -pix_fmt yuv420p flatten.mp4
```

### Render Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o`, `--output-dir` | `flatten_frames/` | Directory for output PNGs |
| `--n-frames` | 120 | Number of frames to render |
| `--fps` | 15 | Frames per second (used in suggested ffmpeg command) |
| `--color-mode` | `curvature` | Face coloring: `curvature` or `distortion` |
| `--subject-dir` | - | FreeSurfer subject directory (auto-detect curvature) |
| `--curv-path` | - | Path to curvature file (e.g., `lh.curv`) |
| `--figsize` | 6.0 | Figure size in inches |
| `--dpi` | 150 | Resolution in DPI |
| `--overwrite` | False | Overwrite existing frame files |

The renderer automatically adds hold frames at the start, end, and phase transitions to create natural pacing in the video.

## Output Files

For each processed hemisphere, the pipeline creates:

| File | Description |
|------|-------------|
| `{hemi}.autoflatten.patch.3d` | 3D patch file with cuts |
| `{hemi}.autoflatten.flat.patch.3d` | 2D flattened surface |
| `{hemi}.autoflatten.flat.patch.3d.log` | Optimization log |
| `{hemi}.autoflatten.flat.metrics.tsv` | Single-row flatmap QC metrics table (fMRIPrep/MRIQC style) |
| `{hemi}.autoflatten.flat.metrics.json` | Full provenance, backend config, metrics, and QC checks |
| `{hemi}.autoflatten.projection.log` | Projection phase log |
| `autoflatten_report.html` | Interactive HTML QC report (or `{hemi}.autoflatten.report.html` for a single hemisphere) |
| `snapshots.npz` | Optimization snapshots (with `--save-snapshots`) |

## Common Options

| Option | Default | Description |
|--------|---------|-------------|
| `--output-dir` | subject's surf/ | Directory to save output files |
| `--hemispheres` | both | Hemispheres to process (lh, rh, or both) |
| `--parallel` | False | Process hemispheres in parallel |
| `--overwrite` | False | Overwrite existing files |
| `--no-report` | False | Skip generating the HTML QC report |

## Unified Flattening Options

All registered backends (`pyflatten`, `pyflatten_c2f`, `riga`, `freesurfer`) share one CLI interface:

| Option | Default | Description |
|--------|---------|-------------|
| `--backend` | `pyflatten` (or first available) | Flattening backend (`pyflatten`, `pyflatten_c2f`, `riga`, `freesurfer`) |
| `--preset` | `default` | Named parameter preset (e.g., `default`, `fast`, `interactive`, `legacy_freesurfer`) |
| `--backend-config` | - | Path to JSON configuration file for the selected backend |
| `--set KEY=VALUE` | - | Override any backend config field (repeatable; supports dotted keys like `kring.k_ring=5`, `coarse.target_faces=8000`, `distances=10,40`) |
| `--n-cores` | -1 | CPU threads/cores (`-1` = all CPUs; split across hemispheres with `--parallel`) |
| `--save-snapshots [PATH]` | - | Save intermediate optimization UV snapshots as `.npz` |
| `--snapshot-every` | backend default | Capture snapshot every N iterations/epochs |
| `--no-metrics` | False | Skip writing `.metrics.tsv` and `.metrics.json` sidecars |

## Python API

The two pipeline units can be imported and used independently:

```python
from autoflatten.project import ProjectionConfig, project_hemisphere
from autoflatten.flatten import flatten
from autoflatten.backend import freesurfer, pyflatten, pyflatten_c2f, riga, get_backend

# Unit 1: Projection only
proj = project_hemisphere("/path/to/sub-01", "lh")

# Unit 2: Flattening via top-level helper or explicit backend
res = flatten(proj.patch_path, backend="riga", preset="fast")
print(res.output_path, res.metrics["n_flipped"], res.metrics_tsv_path)
```

## Custom Templates

Use a custom template with the `--template-file` option:

```bash
autoflatten /path/to/subjects/sub-01 --template-file /path/to/template.json
```

The default template (`fsaverage_cuts_template.json`) contains the medial wall + 5 anatomical cuts.
