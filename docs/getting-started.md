# Getting Started

## Requirements

- **Python 3.10+**
- **FreeSurfer subject surfaces** (`inflated`, `smoothwm`, `pial` or `fiducial`, `sphere.reg`) plus `fsaverage/surf/{lh,rh}.sphere.reg` located in your subjects directory, `$SUBJECTS_DIR`, or `$FREESURFER_HOME/subjects`
- **FreeSurfer 7.0+** (only needed if using `--backend freesurfer`)

!!! note "No FreeSurfer binaries required for the default pipeline"
    The default `pyflatten` pipeline (and `--backend riga`, which runs in pure NumPy/SciPy/Numba/libigl without JAX) runs without calling `mri_label2label` or `mris_flatten`. FreeSurfer binaries and `FREESURFER_HOME` are only needed if you pass `--backend freesurfer`.

## Installation

### From PyPI (recommended)

```bash
pip install autoflatten
```

### From source (for development)

```bash
git clone https://github.com/gallantlab/autoflatten.git
cd autoflatten

# Using uv (recommended)
uv pip install -e ".[test]"

# Using pip
pip install -e ".[test]"
```

## Optional FreeSurfer Setup (`--backend freesurfer`)

If you want to run FreeSurfer's `mris_flatten` backend (or point cut mapping at `$FREESURFER_HOME/subjects/fsaverage`):

```bash
# Set environment variables (add to your ~/.bashrc or ~/.zshrc)
export FREESURFER_HOME=/path/to/freesurfer
export SUBJECTS_DIR=/path/to/your/subjects
source $FREESURFER_HOME/SetUpFreeSurfer.sh
```

Verify your setup:

```bash
# Check FreeSurfer backend binary (only needed for --backend freesurfer)
which mris_flatten

# Check environment variables
echo $FREESURFER_HOME
echo $SUBJECTS_DIR
```

## Verify Installation

```bash
# Check autoflatten is installed
autoflatten --help

# Check version
autoflatten --version
```

## Next Steps

- Launch the [Interactive Editor](interactive-editor.md) (`autoflatten edit /path/to/subject`) to inspect flatmaps, tweak cuts in real time, overlay FreeSurfer parcellations, or create regional sub-patches.
- See the [Example Output](example-output.md) page to understand the output files, or the [Detailed Options](detailed-options.md) page for all CLI options.
