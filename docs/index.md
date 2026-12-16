# autoflatten

<p align="center">
  <img src="autoflatten-logo.png" alt="autoflatten logo" width="600">
</p>

**Automatically create cortical flatmaps from FreeSurfer surfaces**

---

**TL;DR:** run `autoflatten /path/to/your/freesurfer/subject` and you're done.

## Features

- **Automatic cut mapping** from a template to individual subjects
- **Interactive web editor** (`autoflatten edit`) for real-time cut inspection, drag-to-edit cuts, FreeSurfer parcellation (`aparc`) overlays, and custom regional sub-patches (ATL, VTC, etc.)
- **Four backends for the flattening process**:
    - **pyflatten** (default): Single-scale JAX-accelerated Python implementation
    - **pyflatten_c2f**: Coarse-to-fine multigrid JAX optimizer (`--backend pyflatten_c2f`)
    - **riga**: Multiscale second-order Geodesic-ARAP CPU solver (`--backend riga`)
    - **freesurfer**: FreeSurfer `mris_flatten` wrapper (`--backend freesurfer`)
- **Visualization** of 3D projections and 2D flatmaps with distortion metrics
- **Animation** of the flattening process — capture optimization snapshots and render videos

## Quick Install

```bash
pip install autoflatten
```

## Quick Start

```bash
# Full pipeline (projection + flattening)
autoflatten /path/to/subjects/sub-01

# With output to a separate directory
autoflatten /path/to/subjects/sub-01 --output-dir /path/to/output

# Process both hemispheres in parallel
autoflatten /path/to/subjects/sub-01 --parallel

# Launch the interactive web editor to inspect or adjust cuts
autoflatten edit /path/to/subjects/sub-01

# Visualize the 3D surface with cuts
autoflatten plot-projection lh.autoflatten.patch.3d

# Visualize the 2D flatmap with distortion metrics
autoflatten plot-flatmap lh.autoflatten.flat.patch.3d

# Create an animation of the flattening process
autoflatten flatten lh.patch.3d --save-snapshots snapshots.npz
autoflatten render-snapshots snapshots.npz --subject-dir /path/to/subject
```

## Requirements

- Python 3.10+
- FreeSurfer 6.0+ (for projection phase only)

See the [Getting Started](getting-started.md) guide for detailed installation instructions, or the [Interactive Editor](interactive-editor.md) guide to inspect and edit cuts interactively.

## Links

- [GitHub Repository](https://github.com/gallantlab/autoflatten)
- [PyPI Package](https://pypi.org/project/autoflatten/)

## Citation

If you use autoflatten in your research, please cite:

> Visconti di Oleggio Castello, M., & Gallant, J. L. (2025). autoflatten: automatically create cortical flatmaps from FreeSurfer surfaces. Zenodo. [https://doi.org/10.5281/zenodo.17933205](https://doi.org/10.5281/zenodo.17933205)

If you use the flattening procedure, please also cite the original paper describing the algorithm:

> Fischl, B., Sereno, M. I., & Dale, A. M. (1999). Cortical surface-based analysis II: Inflation, flattening, and a surface-based coordinate system. *NeuroImage*, 9(2), 195-207. [https://doi.org/10.1006/nimg.1998.0396](https://doi.org/10.1006/nimg.1998.0396)
