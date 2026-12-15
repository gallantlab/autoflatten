# AutoFlatten Interactive Studio — Demo Transcript

Narration script for the AutoFlatten Interactive Studio walkthrough (22 segments).
Used by `build_demo_video.py` to generate synchronized voiceover audio, `.srt` / `.vtt`
sidecars, and always-visible burned-in closed captions.

---

**00 · OVERVIEW**
Welcome to AutoFlatten Interactive Studio, a real-time cortical flattening workspace powered by RIGA. On launch, both hemispheres are automatically loaded with default medial cuts and live cortical unfolding.

**01 · TOUR 1 / 7**
Let's start with the built-in guided tour. Step 1 highlights the live header metrics, tracking solve time, mean distortion, and flipped triangles, with a target of zero flips.

**02 · TOUR 2 / 7**
Step 2 covers the full-resolution 3D inflated surface, where you can orbit freely, zoom, or jump to anatomical camera presets.

**03 · TOUR 3 / 7**
Step 3 introduces the live 2D flatmap, which flattens in real time with full mesh resolution alongside a synced cursor and distortion QC histogram.

**04 · TOUR 4 / 7**
Step 4 explains cut editing: click any cut to drag numbered 3D control handles directly on the brain, with full Cmd+Z and Cmd+Y undo and redo.

**05 · TOUR 5 / 7**
Step 5 lets you overlay FreeSurfer cortical parcellations simultaneously across both the 3D surface and the 2D flatmap.

**06 · TOUR 6 / 7**
Step 6 shows how to inspect local stretch in Distortion % view, or switch between 8k fast editing and 16k precise previews.

**07 · TOUR 7 / 7**
And Step 7 covers native full-resolution export, saving flat patch and 3D cut patch files with optional version suffixes.

**08 · SINGLE HEMISPHERE**
Now let's switch to a single hemisphere, the left hemisphere, for larger 3D and 2D viewports while inspecting lateral and medial views.

**09 · SYNCED CURSOR**
Hovering anywhere on the 3D brain or 2D flatmap displays a synced magenta crosshair showing exact anatomical correspondence.

**10 · EDITING CUTS**
To adjust a cut, click it in the sidebar — here, the Calcarine cut — to reveal numbered 3D handles directly on the cortex.

**11 · LIVE CUT EDITING**
Dragging any handle smoothly re-routes the geodesic cut path and re-flattens the mesh with RIGA in under half a second, keeping zero flipped triangles.

**12 · UNDO & REDO**
Every edit is tracked in session history, so you can step backward and forward using the Undo and Redo buttons, or Cmd+Z and Cmd+Y, to compare distortion.

**13 · PARCELLATION OVERLAY**
Enabling the FreeSurfer aparc parcellation overlays cortical labels on both surfaces and displays region names on hover so cuts stay clear of key areas.

**14 · DISTORTION & LIVE QC**
Switching to Distortion % view and opening the live QC histogram reveals local stretch across the flatmap along with median, mean, and tail percentiles.

**15 · 16K PRECISE MODE**
You can also toggle 16k precise mode for a denser interactive RIGA preview while maintaining zero flipped triangles.

**16 · ADVANCED MODE**
Switching to Advanced Mode unlocks regional sub-patches, custom cut drawing, and additional overlay controls.

**17 · REGIONAL SUB-PATCH**
Choosing a regional preset like Occipital / Early Visual extracts and flattens just that cortical patch in under a second, achieving low distortion around 10%.

**18 · LOAD EXISTING PATCH**
To resume previous work anytime, click Load Patch to browse or drop an existing patch file, or preload one directly from the command line.

**19 · VERSIONED EXPORT**
Before exporting, you can enter an optional filename suffix like "demo", with a live filename preview so earlier versions are never overwritten by mistake.

**20 · FULL-RES NATIVE EXPORT**
Finally, clicking Flatten & Export Full-Res runs native RIGA directly on the full cortical mesh of nearly 150,000 vertices while streaming live progress.

**21 · EXPORT COMPLETE**
And we're done. The native full-resolution flatmap and 3D cut patch are saved with zero flipped triangles and 14.3% mean distortion.
