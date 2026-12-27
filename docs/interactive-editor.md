# Interactive Editor

AutoFlatten includes a real-time, browser-based interactive editor (**AutoFlatten Interactive Studio**) for inspecting flatmaps, adjusting automatic cuts, guiding anatomical cuts with FreeSurfer parcellations, and creating custom regional sub-patches.

## Launching the Editor

Run `autoflatten edit` with the path to a FreeSurfer subject directory:

```bash
# Launch with both hemispheres side-by-side (opens http://127.0.0.1:8765 in your browser)
autoflatten edit /path/to/subjects/sub-01

# Preload FreeSurfer aparc parcellation across both hemispheres
autoflatten edit /path/to/subjects/sub-01 --parcellation aparc

# Load only a single hemisphere
autoflatten edit /path/to/subjects/sub-01 --hemi rh

# Headless / remote server (forward port 8765 over SSH)
autoflatten edit /path/to/subjects/sub-01 --port 8765 --no-browser
```

*(Note: `autoflatten gui` is also supported as a CLI alias for `autoflatten edit`, and the Python API is exposed under `from autoflatten import gui`.)*

!!! tip "SSH port forwarding on remote servers"
    When running on a remote workstation or cluster node with `--no-browser`, forward the port from your local machine:
    ```bash
    ssh -L 8765:127.0.0.1:8765 user@remote-host
    ```
    Then open the tokenized URL printed in your terminal (`http://127.0.0.1:8765/?token=...`) in your local browser.

---

## Simple Mode vs. Advanced Mode

The top of the left sidebar provides a **Simple | Advanced Mode** switch tailored to two common workflows, while keeping live telemetry (**Startup**, **Route**, **Solve**, **Mean % Error**, **Flipped Tris**, **Coarse Verts**) visible in the top header at all times.

### 1. Simple Mode (Default): Inspect & Refine AutoFlatten Cuts

Simple Mode is designed for reviewing and tweaking automatic AutoFlatten results:

1. **Clean startup & resuming existing patches**: When the editor connects, it starts cleanly from the 5 default AutoFlatten template cuts via `sphere.reg` (falling back to `{hemi}.autoflatten.patch.3d` or saved `*_cuts.json` only if `sphere.reg` is absent) and runs an initial coarse flatten. To resume an existing patch or saved cuts, pass `--patch <file>` on the CLI or click **Load Patch…** in the sidebar.
2. **Side-by-side LH + RH & full-resolution 3D views**:
    - **Both | LH | RH view switch**: By default, both hemispheres are displayed side-by-side in 3D (with mirrored anatomical cameras so **Medial** shows both medial walls at once without occlusion) and side-by-side in 2D at matched physical millimeter scale. Clicking on either hemisphere focuses it for editing, or use the topbar **Both | LH | RH** toggle to expand a single hemisphere full-width.
    - **Inflated + folded surfaces (single hemisphere)**: With **LH** or **RH** selected, the 3D pane also shows the folded surface, to check where cuts run relative to the sulci. The folded surface is `{hemi}.fiducial`, or the average of `smoothwm` and `pial` if that file is missing. Both surfaces share the camera, cursor, cuts, and parcellation, and cuts can be drawn and edited on either one. Parts of a cut that lie inside a sulcus are drawn faintly through the cortex. The **Folded** button hides or shows this view; from **Both**, it opens the active hemisphere with its folded surface.

        ![Inflated and folded surfaces in the LH view, with the calcarine cut selected](gui-folded-surface.jpg)

    - **Left pane (3D Inflated Surface — Full Native Resolution)**: Renders the full-resolution FreeSurfer inflated mesh (~130k–170k vertices per hemisphere) so parcellation borders and geodesic cuts have zero decimation distortion. Drag to orbit, scroll to zoom, right-drag to pan, or click camera presets (**Medial**, **Lateral**, **Ventral**, **Occipital**, **Reset**).
    - **Right pane (2D Flatmap)**: Drag to pan, scroll to zoom, and hover over either pane to see a cross-linked cursor on both surfaces.
3. **Drag-to-edit cuts**: Click any cut in the **Cuts** list (or click its handle on the 3D surface) to select it, then drag its numbered waypoint handles directly on the 3D cortex. Releasing a handle reroutes the geodesic cut in milliseconds and warm-starts the RIGA solver to update the 2D flatmap in ~0.1–0.4 s with zero flipped triangles.
4. **Add, toggle, or reset cuts**:
    - Toggle individual cuts on or off with their checkboxes.
    - Click **+ Add Cut (Click 2 Points)** and click two vertices on the 3D surface to add an extra relief cut.
    - Click **Reset Default Cuts** at any time to restore the 5 standard AutoFlatten template cuts.

### 2. Advanced Mode: Custom Cuts & Regional Sub-Patches

Click **Advanced Mode** at the top of the sidebar to unlock full manual authoring controls:

- **Patch Region (Sub-Patches)**: Flatten a specific cortical region instead of the full hemisphere:
    - **Anatomical presets**: *Full Hemisphere*, *Anterior Temporal Lobe*, *Ventral Temporal (VTC)*, *Occipital / Early Visual*, *Sensorimotor Cortex*, and *Anterior Prefrontal*.
    - **Seed+Radius**: Click a center vertex on the 3D cortex and adjust the geodesic radius (`20–105 mm`) with the slider or by dragging the emerald seed ring.
    - **Draw Border**: Click waypoints along a desired boundary (either fenced automatically to the medial wall or as a closed loop), click **Create Patch**, and optionally **Flip Side** to invert which side is kept.
    - **Exclude Medial Wall** and **Apply Active Cuts Inside Patch** toggles control how medial wall vertices and relief cuts interact with sub-patches.
- **Multi-Waypoint Cut Tool**:
    - Toggle **Draw Cut Mode** (or hold **Shift** / **Alt** and click on the 3D surface at any time).
    - Use **2-Click Instant Cut** for rapid two-point geodesic cuts, or uncheck it to place multi-waypoint polylines (`Enter` to commit, `Backspace` to undo, `Esc` to cancel).
    - Toggle **Snap 1st Waypoint to Medial Wall** so relief cuts anchor cleanly to the patch border.
- **Fine Handle Editing**: When a cut is selected, use **+ Subdivide** (insert intermediate control points), **+ Extend** (append a new tip waypoint), **Del Pt** (or right-click a handle to remove it), and **Arrow keys** to nudge the active handle by one mesh vertex at a time.
- **Solver Controls**: Toggle **Auto-Flatten on Edit** (on by default) and **Warm-Start UV** (reuses previous 2D coordinates when adding or moving cuts for sub-second updates).

---

## FreeSurfer Parcellation Overlays (`.annot`)

To guide cut placement along anatomical landmarks (such as calcarine sulcus / V1 or superior temporal sulcus):

- The editor automatically discovers FreeSurfer `.annot` files in the subject's `label/` directory (e.g., `aparc`, `aparc.a2009s`, `aparc.DKTatlas`) as well as `fsaverage/label/` (projected to the subject via `sphere.reg`).
- Check **Show Parcellation (3D & 2D)** and choose an atlas from the dropdown (or pass `--parcellation aparc` on launch).
- Regions are rendered simultaneously on the 3D surfaces and 2D flatmap using official FreeSurfer ColorLUT colors. Hovering over the surface displays the parcel name under the cursor.

    ![Desikan-Killiany parcellation on the inflated, folded, and flat surfaces](gui-folded-surface-aparc.jpg)

- In **Advanced Mode**, you can also adjust **LUT Opacity**, toggle **Show Parcel Borders**, and expand the **FreeSurfer LUT Regions** legend.

---

## Flattening Solver Mesh (`8k` vs. `16k`)

The 3D viewport always renders the **full-resolution native FreeSurfer surface**, while real-time 2D flattening runs on a decimated solver mesh. Under **Display & Solver**, you can switch the interactive solver mesh resolution live without losing your cuts, sub-patch, parcellation overlay, or 3D camera angle:

| Preset | Approx. Solver Vertices | Target Solver Faces | Best For |
|--------|-------------------------|---------------------|----------|
| **8k (Default)** | ~8,000 | 16,000 | Sub-second live flattening and general cut adjustments |
| **16k (Precise)** | ~16,000 | 32,000 | Higher 2D flatmap resolution around narrow sulci and regional boundaries |

Both hemispheres run on the JAX-free **RIGA** solver (cached Numba kernels, zero XLA compilation latency) and cache their decimated topology after first use, so switching between `8k` and `16k` is instantaneous.

---

## Exporting & Full-Resolution Flattening

Interactive editing runs on the coarse mesh (`8k` or `16k` vertices) for real-time speed, while **all cut paths and sub-patch masks are tracked on the native full-resolution FreeSurfer surface** (~130k–170k vertices).

1. **Direct full-resolution flatmap export (recommended)**: Optionally enter a version **Suffix** (e.g., `v2`) and click **Flatten & Export Full-Res (.flat.patch.3d)** in the sidebar to export the native patch and immediately flatten the full native surface with RIGA (~6–10 s per hemisphere, 0 flipped triangles), saving:
    - `{hemi}.autoflatten[.<region>][.<suffix>].flat.patch.3d`: native full-resolution 2D flatmap ready for visualization and downstream analysis.
    - `{hemi}.autoflatten[.<region>][.<suffix>].patch.3d`: native full-resolution FreeSurfer 3D patch file.
    - `{hemi}.autoflatten[.<region>][.<suffix>]_cuts.json`: optional cut metadata JSON (off by default in Simple Mode; enable **Save Cuts Metadata (`_cuts.json`)** in Advanced Mode to write it).
2. **Patch-only export**: Click **Export .patch.3d** to save only the 3D patch (and optional `_cuts.json`) to `<subject_dir>/surf/` (or `-o` / `--output-dir`) if you prefer to run flattening offline via the CLI. Existing files are protected by an overwrite confirmation dialog that suggests the next version suffix (`v2`, `v3`, …):

```bash
# Flatten the exported native-resolution patch with RIGA or pyflatten
autoflatten flatten /path/to/subjects/sub-01/surf/lh.autoflatten.patch.3d --backend riga

# Optional: generate the 3-panel QC flatmap figure
autoflatten plot-flatmap /path/to/subjects/sub-01/surf/lh.autoflatten.flat.patch.3d
```

---

## Keyboard & Mouse Controls

| Action | Control |
|--------|---------|
| Orbit / Zoom / Pan 3D surface | Left-drag / Scroll / Right-drag |
| Pan / Zoom 2D flatmap | Left-drag / Scroll |
| Pick cut waypoint anytime | `Shift`-click or `Alt`-click on 3D surface |
| Drag existing cut handle | Click cut to select, then left-drag numbered handle in 3D |
| Delete cut handle | Right-click handle in 3D (or press `Delete` / **Del Pt** in Advanced Mode) |
| Nudge selected handle by 1 vertex | `Arrow` keys (`Up` / `Down` / `Left` / `Right`) |
| Commit / Undo / Cancel pending cut | `Enter` / `Backspace` / `Esc` |
| Undo / Redo cut or patch edits | `⌘Z` / `Ctrl+Z` and `⌘Y` / `⇧⌘Z` / `Ctrl+Y` |

---

## CLI Options (`autoflatten edit`)

| Option | Default | Description |
|--------|---------|-------------|
| `subject_dir` | *(required)* | Path to the FreeSurfer subject directory |
| `--hemi` | `both` | Hemisphere(s) to load (`both`, `lh`, or `rh`) |
| `--patch` | - | Existing `.patch.3d` or `_cuts.json` file to preload (repeatable; supports `lh:` / `rh:` prefix) |
| `--export-suffix` | `""` | Default optional filename suffix for exported files (e.g., `v2` → `lh.autoflatten.v2.flat.patch.3d`) |
| `--parcellation` | - | FreeSurfer parcellation name (e.g., `aparc`, `aparc.a2009s`, `aparc.DKTatlas`) or `.annot` path to preload |
| `-o`, `--output-dir` | `<subject_dir>/surf` | Default output directory for exported `.patch.3d`, `.flat.patch.3d`, and optional `*_cuts.json` files |
| `--subjects-dir` | parent of `subject_dir` | FreeSurfer `SUBJECTS_DIR` containing `fsaverage` |
| `--template-file` | built-in `fsaverage` template | Custom JSON template file defining default cuts |
| `--target-faces` | `16000` | Initial coarse mesh target face count (`16000` ≈ 8k vertices, `32000` ≈ 16k vertices) |
| `--host` | `127.0.0.1` | Bind host address |
| `--port` | `8765` (auto-increments if busy) | HTTP/WebSocket server port |
| `--no-browser` | `False` | Do not open a web browser tab automatically |
