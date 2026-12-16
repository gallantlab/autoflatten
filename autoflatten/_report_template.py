"""HTML/CSS/JS template renderer for AutoFlatten interactive QC reports.

Visually consistent with the AutoFlatten Interactive Studio (dark studio theme
with optional light mode), embedding:
- Styled hover tooltips explaining every QC check and distortion metric
- Full-resolution native-mesh flatmap figures (compact WebP) with zoom lightbox
- Interactive WebGL1 3D & 2D viewers (with Canvas 2D fallback) and 2D <-> 3D pin
- Inline SVG QC distribution histograms and convergence curves
"""

from __future__ import annotations

import html
import json
import math
from typing import Any


def _fmt_num(val: Any, fmt: str = ".2f", suffix: str = "") -> str:
    """Format a numeric metric safely, returning '—' for None/NaN."""
    if val is None:
        return "—"
    try:
        f = float(val)
        if not math.isfinite(f):
            return "—"
        return f"{f:{fmt}}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_int(val: Any) -> str:
    if val is None:
        return "—"
    try:
        return f"{int(val):,}"
    except (TypeError, ValueError):
        return str(val)


def _tip_attrs(
    title: str,
    what: str,
    thresholds: str = "",
    guidance: str = "",
) -> str:
    """Build escaped HTML data attributes for the floating QC tooltip."""
    parts = [
        f'data-tip-title="{html.escape(title, quote=True)}"',
        f'data-tip-what="{html.escape(what, quote=True)}"',
    ]
    if thresholds:
        parts.append(f'data-tip-rule="{html.escape(thresholds, quote=True)}"')
    if guidance:
        parts.append(f'data-tip-guide="{html.escape(guidance, quote=True)}"')
    return " ".join(parts)


def _tone_badge_class(tone: str | None) -> str:
    """Map a semantic backend badge tone to its CSS class."""
    allowed = {"indigo", "violet", "emerald", "amber", "sky", "neutral"}
    t = (tone or "neutral").lower()
    return f"badge-{t}" if t in allowed else "badge-neutral"


def _status_badge(status: str, label: str | None = None) -> str:
    s = (status or "pass").lower()
    text = label or s.upper()
    cls = {
        "pass": "ready",
        "warn": "warn",
        "fail": "error",
    }.get(s, "ready")
    return (
        f'<span class="status-pill {cls}">'
        f'<span class="dot"></span>{html.escape(text)}</span>'
    )


def _render_overview_table(hemispheres_data: list[dict[str, Any]]) -> str:
    """Render side-by-side multi-hemisphere summary table."""
    if len(hemispheres_data) < 2:
        return ""
    rows = []
    for idx, hd in enumerate(hemispheres_data):
        m = hd["metrics"]
        hemi_u = hd["hemi"].upper()
        has_flat = hd["has_flatmap"]
        dist_val = m.get("log_distance_error", m.get("mean_abs_distortion"))
        dist_note = " (log)" if "log_distance_error" in m else " (2-ring)"
        dist_str = _fmt_num(dist_val, ".2f", "%") + (
            dist_note if dist_val is not None else ""
        )
        nf = m.get("n_flipped", 0)
        flip_cls = (
            "val-good"
            if nf == 0
            else ("val-warn" if m.get("flipped_pct", 0) <= 0.5 else "val-bad")
        )
        rows.append(
            f'<tr class="overview-row" data-hemi-idx="{idx}">'
            f'<td><span class="hemi-tag">{html.escape(hemi_u)}</span></td>'
            f"<td>{_status_badge(hd['qc_status'])}</td>"
            f'<td><span class="backend-chip {_tone_badge_class(hd.get("backend_tone"))}">'
            f"{html.escape(hd['backend'])}</span></td>"
            f'<td class="num">{_fmt_int(m.get("n_vertices"))}</td>'
            f'<td class="num">{_fmt_int(m.get("n_faces"))}</td>'
            f'<td class="num">{_fmt_int(m.get("euler_characteristic"))}</td>'
            f'<td class="num {flip_cls if has_flat else ""}">{_fmt_int(nf) if has_flat else "—"}</td>'
            f'<td class="num">{dist_str if has_flat else "—"}</td>'
            f'<td class="num">{_fmt_num(m.get("global_area_ratio"), ".3f") if has_flat else "—"}</td>'
            f'<td class="num">{_fmt_num(m.get("mean_angle_error_deg"), ".1f", "°") if has_flat else "—"}</td>'
            f'<td class="num">{html.escape(hd.get("elapsed_time") or "—")}</td>'
            f"</tr>"
        )

    th_euler = _tip_attrs(
        "Euler Characteristic (χ)",
        "Topological invariant χ = V − E + F. Equals 1 for a disk with no handles or internal holes.",
        "PASS: χ = 1  ·  FAIL: χ ≠ 1",
    )
    th_flip = _tip_attrs(
        "Flipped Triangles",
        "Number of 2D flatmap triangles with negative signed area (locally folded over).",
        "PASS: ≤ 0.05%  ·  WARN: 0.05–0.5%  ·  FAIL: > 0.5%",
    )
    th_dist = _tip_attrs(
        "Geodesic Distance Error",
        "Mean relative % discrepancy between 2D flatmap Euclidean distances and 3D cortical geodesic distances.",
        "PASS: < 18%  ·  WARN: 18–25%  ·  FAIL: ≥ 25%",
    )
    th_area = _tip_attrs(
        "Global Area Ratio (A₂D / A₃D)",
        "Ratio of total positive 2D flatmap area to total 3D cortical patch surface area (1.000 = identical total area).",
    )
    th_ang = _tip_attrs(
        "Mean Corner Angle Error",
        "Mean absolute difference |θ₂D − θ₃D| in degrees across all triangle corners (0° = perfectly conformal).",
    )

    return (
        '<section class="panel-card overview-card">'
        '<div class="section-header"><span>Hemisphere Comparison</span>'
        '<span class="count-chip">Click a row to inspect</span></div>'
        '<div class="table-wrap"><table class="data-table overview-table">'
        "<thead><tr>"
        "<th>Hemi</th><th>QC Status</th><th>Backend</th>"
        '<th class="num">Vertices</th><th class="num">Faces</th>'
        f'<th class="num has-tip" {th_euler}>Euler χ <span class="tip-dot">?</span></th>'
        f'<th class="num has-tip" {th_flip}>Flipped <span class="tip-dot">?</span></th>'
        f'<th class="num has-tip" {th_dist}>Dist. Error <span class="tip-dot">?</span></th>'
        f'<th class="num has-tip" {th_area}>Area A₂D/A₃D <span class="tip-dot">?</span></th>'
        f'<th class="num has-tip" {th_ang}>Angle Err <span class="tip-dot">?</span></th>'
        '<th class="num">Runtime</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div></section>"
    )


def _render_hemi_panel(hd: dict[str, Any], idx: int, active: bool) -> str:
    """Render all HTML sections for a single hemisphere tab."""
    hemi = hd["hemi"]
    hemi_name = "Left Hemisphere (lh)" if hemi == "lh" else "Right Hemisphere (rh)"
    m = hd["metrics"]
    has_flat = hd["has_flatmap"]
    active_cls = " active" if active else ""

    # QC check chips with rich floating hover tooltips
    checks_html = []
    for chk in hd["qc_checks"]:
        cls = f"qc-chip-{chk['status']}"
        tip = _tip_attrs(
            title=f"{chk['name']} — {chk['value']}",
            what=chk.get("what") or chk.get("detail", ""),
            thresholds=chk.get("thresholds", ""),
            guidance=chk.get("guidance") or chk.get("detail", ""),
        )
        checks_html.append(
            f'<div class="qc-chip {cls} has-tip" tabindex="0" {tip}>'
            f'<span class="dot"></span>'
            f'<span class="qc-name">{html.escape(chk["name"])}</span>'
            f'<span class="qc-val">{html.escape(chk["value"])}</span>'
            f'<span class="tip-dot">?</span>'
            f"</div>"
        )

    # KPI cards with hover tooltips explaining what each group measures
    kpi_cards = []
    pct_ret = _fmt_num(m.get("pct_retained"), ".1f", "%")
    tip_topo = _tip_attrs(
        "Patch Mesh & Topology",
        "Native mesh vertex/face counts after removing the medial wall and cuts. Disk topology requires Euler χ = 1 and exactly 1 continuous boundary loop.",
        "Expected: χ = 1, 1 boundary loop, 1 component",
    )
    kpi_cards.append(
        '<div class="kpi-card">'
        f'<div class="kpi-label has-tip" tabindex="0" {tip_topo}>'
        'Patch Mesh &amp; Topology <span class="tip-dot">?</span></div>'
        f'<div class="kpi-main">{_fmt_int(m.get("n_vertices"))} <span class="kpi-unit">verts</span></div>'
        '<div class="kpi-sub">'
        f'<span>{_fmt_int(m.get("n_faces"))} faces · Retained {pct_ret}</span>'
        f'<span>χ = {_fmt_int(m.get("euler_characteristic"))} · '
        f'{_fmt_int(m.get("n_boundary_loops"))} boundary loop(s)</span>'
        f'<span>Boundary perimeter: {_fmt_int(m.get("n_boundary_vertices"))} verts</span>'
        "</div></div>"
    )

    if has_flat:
        nf = m.get("n_flipped", 0)
        fpct = m.get("flipped_pct", 0.0)
        flip_cls = "val-good" if nf == 0 else ("val-warn" if fpct <= 0.5 else "val-bad")
        nc = m.get("n_boundary_self_intersections", 0)
        tip_inj = _tip_attrs(
            "Injectivity & Folding",
            "Checks both local injectivity (triangles with negative 2D signed area = local folds) and global boundary self-intersections (non-adjacent boundary edges crossing in 2D).",
            "Ideal: 0 flipped triangles, 0 degenerate faces, 0 boundary crossings",
            "Zero flipped triangles guarantees local injectivity; small boundary crossings (1–2) can still happen at tight cut notches.",
        )
        kpi_cards.append(
            '<div class="kpi-card">'
            f'<div class="kpi-label has-tip" tabindex="0" {tip_inj}>'
            'Injectivity &amp; Folding <span class="tip-dot">?</span></div>'
            f'<div class="kpi-main {flip_cls}">{_fmt_int(nf)} '
            f'<span class="kpi-unit">flipped ({fpct:.3f}%)</span></div>'
            '<div class="kpi-sub">'
            f'<span>Degenerate faces: {_fmt_int(m.get("n_degenerate"))}</span>'
            f'<span>Boundary crossings: {_fmt_int(nc)}</span>'
            + (
                f'<span>Init → Final flips: {_fmt_int(m["flipped_init"])} → {_fmt_int(nf)}</span>'
                if "flipped_init" in m
                else ""
            )
            + "</div></div>"
        )

        log_err = m.get("log_distance_error")
        primary_err = (
            log_err if log_err is not None else m.get("mean_abs_distortion", 0.0)
        )
        primary_lbl = "Log mean error" if log_err is not None else "2-ring mean error"
        tip_dist = _tip_attrs(
            "Geodesic Distance Distortion",
            "Measures how accurately 2D flatmap distances preserve 3D cortical geodesic distances: 100·|d₂D − d₃D|/d₃D. Signed bias indicates overall stretching (+) or compression (−).",
            "PASS: < 18%  ·  WARN: 18–25%  ·  FAIL: ≥ 25%",
            "Edge ratio l₂/l₃ near 1.0 with tight IQR confirms faithful local metric scaling.",
        )
        kpi_cards.append(
            '<div class="kpi-card">'
            f'<div class="kpi-label has-tip" tabindex="0" {tip_dist}>'
            'Geodesic Distance Distortion <span class="tip-dot">?</span></div>'
            f'<div class="kpi-main">{_fmt_num(primary_err, ".2f", "%")} '
            f'<span class="kpi-unit">{primary_lbl}</span></div>'
            '<div class="kpi-sub">'
            f'<span>2-ring mean: {_fmt_num(m.get("mean_abs_distortion"), ".2f", "%")} '
            f'(med {_fmt_num(m.get("median_abs_distortion"), ".2f", "%")})</span>'
            f'<span>Signed bias: {_fmt_num(m.get("mean_signed_distortion"), "+.2f", "%")}</span>'
            f'<span>Edge ratio l₂/l₃: {_fmt_num(m.get("edge_ratio_median"), ".3f")} '
            f'(IQR {_fmt_num(m.get("edge_ratio_iqr"), ".3f")})</span>'
            "</div></div>"
        )

        tip_area = _tip_attrs(
            "Area & Conformal Fidelity",
            "Tracks surface area preservation (A₂D/A₃D and local log₂ area ratio) alongside angular/conformal distortion (corner angle error |Δθ|, singular-value anisotropy σ₁/σ₂, and Symmetric Dirichlet energy).",
            "Ideal: A₂D/A₃D ≈ 1.0, |log₂ A| < 0.5, σ₁/σ₂ → 1.0, Sym. Dirichlet → 2.0",
        )
        kpi_cards.append(
            '<div class="kpi-card">'
            f'<div class="kpi-label has-tip" tabindex="0" {tip_area}>'
            'Area &amp; Conformal Fidelity <span class="tip-dot">?</span></div>'
            f'<div class="kpi-main">{_fmt_num(m.get("global_area_ratio"), ".3f")} '
            '<span class="kpi-unit">A₂D / A₃D</span></div>'
            '<div class="kpi-sub">'
            f'<span>Med |log₂ A|: {_fmt_num(m.get("median_abs_log2_area_ratio"), ".2f")} '
            f'({_fmt_num(m.get("pct_within_2x_area"), ".1f", "%")} within 2×)</span>'
            f'<span>Angle err: {_fmt_num(m.get("mean_angle_error_deg"), ".1f", "°")} '
            f'(σ₁/σ₂ med {_fmt_num(m.get("median_conformal_ratio"), ".2f")})</span>'
            f'<span>Sym. Dirichlet: {_fmt_num(m.get("mean_symmetric_dirichlet"), ".2f")}</span>'
            "</div></div>"
        )
    else:
        kpi_cards.append(
            '<div class="kpi-card">'
            '<div class="kpi-label">Removed Cut Region</div>'
            f'<div class="kpi-main">{_fmt_int(m.get("n_removed_vertices"))} '
            '<span class="kpi-unit">removed verts</span></div>'
            '<div class="kpi-sub">'
            f'<span>Full surface: {_fmt_int(m.get("n_full_vertices"))} verts</span>'
            f'<span>Boundary verts: {_fmt_int(m.get("n_boundary_vertices"))}</span>'
            f'<span>Template: {html.escape(hd.get("template_file") or "—")}</span>'
            "</div></div>"
        )

    # Full-Resolution Native-Mesh Flatmap Figures Gallery
    fullres_html = ""
    fullres_figs = hd.get("fullres_figures") or []
    if fullres_figs:
        fig_cards = []
        for f_idx, fig_item in enumerate(fullres_figs):
            fig_cards.append(
                f'<figure class="fullres-card" data-lightbox-hemi="{idx}" data-lightbox-idx="{f_idx}">'
                '<div class="fullres-head">'
                f'<span class="fullres-title">{html.escape(fig_item["title"])}</span>'
                '<span class="fullres-expand">⤢ Zoom</span>'
                "</div>"
                f'<img src="{fig_item["data_uri"]}" alt="{html.escape(fig_item["title"])}" loading="lazy"/>'
                f'<figcaption>{html.escape(fig_item["subtitle"])}</figcaption>'
                "</figure>"
            )
        fullres_html = (
            '<section class="panel-card fullres-section">'
            '<div class="section-header">'
            f'<span>Full-Resolution Flatmaps (Native {_fmt_int(m.get("n_vertices"))}v · {_fmt_int(m.get("n_faces"))}f Mesh)</span>'
            '<span class="count-chip">Undecimated · Click any panel to zoom</span>'
            "</div>"
            f'<div class="fullres-grid">{"".join(fig_cards)}</div>'
            "</section>"
        )

    # Interactive Viewers Panel (Studio Split-Pane Aesthetic)
    n_flips_val = m.get("n_flipped", 0)
    flip_focus_btn = (
        f'<button type="button" class="btn btn-sm btn-danger" data-action="focus-flip">'
        f"Focus Flip ({n_flips_val})</button>"
        if has_flat and n_flips_val > 0
        else ""
    )

    viewers_grid_cls = (
        "studio-viewports" if has_flat else "studio-viewports single-pane"
    )
    viewer_3d_html = """
    <div class="studio-pane-wrap">
      <div class="vp-stage studio-pane" data-role="stage-3d">
        <canvas class="vp-canvas" data-role="canvas-3d"></canvas>
        <canvas class="vp-hud" data-role="hud-3d"></canvas>
        <div class="pane-overlay-tl">
          <div class="pane-title">
            <span class="swatch-dot" style="background:#ef4444"></span>
            Input 3D Surface &amp; Cuts
            <span class="pane-sub" data-role="mesh3d-info"></span>
          </div>
        </div>
        <div class="pane-overlay-tr" data-role="cam-presets">
          <button type="button" class="cam-btn active" data-view="medial">Medial</button>
          <button type="button" class="cam-btn" data-view="lateral">Lateral</button>
          <button type="button" class="cam-btn" data-view="ventral">Ventral</button>
          <button type="button" class="cam-btn" data-view="dorsal">Dorsal</button>
          <button type="button" class="cam-btn" data-view="frontal">Frontal</button>
          <button type="button" class="cam-btn" data-view="occipital">Occipital</button>
        </div>
        <div class="pane-overlay-bl">
          <label class="vp-toggle"><input type="checkbox" data-role="toggle-cuts" checked> Show cuts</label>
        </div>
        <div class="pane-overlay-br">Drag: orbit · Scroll: zoom · Dbl-click: reset</div>
      </div>
    </div>
    """

    viewer_2d_html = ""
    if has_flat:
        viewer_2d_html = f"""
        <div class="studio-pane-wrap">
          <div class="studio-subbar">
            <select class="select-input vp-select" data-role="layer-select" aria-label="Color layer">
              <option value="sdist" selected>Signed Distortion (%)</option>
              <option value="curv">Curvature (Sulci/Gyri)</option>
              <option value="adist">Abs Distortion (%)</option>
              <option value="area">Area Ratio (log₂)</option>
              <option value="ang">Angle Error (°)</option>
            </select>
            <label class="vp-toggle"><input type="checkbox" data-role="toggle-shade"> Sulcal shade</label>
            <label class="vp-toggle"><input type="checkbox" data-role="toggle-bnd" checked> Boundary</label>
            <label class="vp-toggle"><input type="checkbox" data-role="toggle-flips" checked> Flips</label>
            {flip_focus_btn}
            <button type="button" class="btn btn-sm" data-action="reset-2d">Reset</button>
          </div>
          <div class="vp-stage studio-pane" data-role="stage-2d">
            <canvas class="vp-canvas" data-role="canvas-2d"></canvas>
            <canvas class="vp-hud" data-role="hud-2d"></canvas>
            <div class="pane-overlay-tl">
              <div class="pane-title">
                <span class="swatch-dot" style="background:#38bdf8"></span>
                Interactive 2D Flatmap
                <span class="pane-sub" data-role="mesh2d-info"></span>
              </div>
            </div>
            <div class="colorbar-overlay" data-role="colorbar">
              <span class="cb-min" data-role="cb-min"></span>
              <div class="cb-bar" data-role="cb-bar"></div>
              <span class="cb-max" data-role="cb-max"></span>
            </div>
            <div class="pane-overlay-br">Drag: pan · Scroll: zoom · Click: pin 3D</div>
          </div>
          <div class="inspector-bar" data-role="inspector">
            Hover or click on the 2D flatmap to inspect distortion and locate the vertex on the 3D surface.
          </div>
        </div>
        """

    # Distribution Charts (SVG)
    charts_html = ""
    hists = hd.get("histograms", {})
    if hists:
        hist_cards = "".join(
            f'<div class="chart-box">{svg}</div>' for svg in hists.values() if svg
        )
        conv_block = (
            f'<div class="chart-box chart-wide">{hd["convergence_svg"]}</div>'
            if hd.get("convergence_svg")
            else ""
        )
        charts_html = (
            '<section class="panel-card">'
            '<div class="section-header"><span>Distortion Distributions</span>'
            '<span class="count-chip">Computed on full native mesh</span></div>'
            f'<div class="charts-grid">{hist_cards}</div>'
            f"{conv_block}"
            "</section>"
        )

    # Detailed Metrics Table (with hover tooltip descriptions on every row)
    metric_rows = [
        (
            "Patch vertices",
            _fmt_int(m.get("n_vertices")),
            "Vertices included in patch",
            "Total vertices retained in the cortical patch after excluding the medial wall and cuts.",
        ),
        (
            "Patch faces",
            _fmt_int(m.get("n_faces")),
            "Triangles within patch",
            "Total triangular faces whose three vertices all belong to the patch.",
        ),
        (
            "Patch edges",
            _fmt_int(m.get("n_edges")),
            "Unique undirected mesh edges",
            "Count of unique undirected edges used in computing the Euler characteristic.",
        ),
        (
            "Full hemisphere vertices",
            _fmt_int(m.get("n_full_vertices")),
            f"{_fmt_num(m.get('pct_retained'), '.1f', '%')} retained, "
            f"{_fmt_int(m.get('n_removed_vertices'))} removed",
            "Full surface vertex count before medial wall and anatomical cuts are excluded.",
        ),
        (
            "Euler characteristic (χ)",
            _fmt_int(m.get("euler_characteristic")),
            "V − E + F (expected 1 for disk)",
            "Topological invariant χ = V − E + F. Must equal 1 for a disk homeomorphic to the 2D plane.",
        ),
        (
            "Boundary loops / vertices",
            f"{_fmt_int(m.get('n_boundary_loops'))} / {_fmt_int(m.get('n_boundary_vertices'))}",
            "Expected 1 continuous outer boundary",
            "Number of closed boundary loops (should be 1) and perimeter vertices along cuts + medial wall.",
        ),
        (
            "Connected components",
            _fmt_int(m.get("n_components")),
            "Expected 1 connected mesh",
            "Graph-connected components in the patch mesh. More than 1 means a cut split the hemisphere.",
        ),
    ]
    if has_flat:
        metric_rows.extend(
            [
                (
                    "Flipped triangles",
                    f"{_fmt_int(m.get('n_flipped'))} ({_fmt_num(m.get('flipped_pct'), '.4f', '%')})",
                    "Triangles with negative signed 2D area",
                    "Count and % of triangles whose 2D orientation reversed (folded over). Zero means strictly locally injective.",
                ),
                (
                    "Degenerate triangles",
                    _fmt_int(m.get("n_degenerate")),
                    "Non-negative triangles with near-zero area",
                    "Triangles collapsed to near-zero 2D area (≤ 1e-8 of mean triangle area).",
                ),
                (
                    "Boundary self-intersections",
                    _fmt_int(m.get("n_boundary_self_intersections")),
                    "Non-adjacent 2D boundary edge crossings",
                    "Exact segment-intersection count among non-adjacent perimeter edges; detects global overlaps or cut-notch pinches.",
                ),
                (
                    "Log % distance error",
                    _fmt_num(m.get("log_distance_error"), ".2f", "%"),
                    "Reported by backend (e.g., 7-ring geodesic)",
                    "Final mean % geodesic distance error logged by the flattening backend at its native neighborhood scale.",
                ),
                (
                    "2-ring geodesic distortion (mean / med / p95)",
                    f"{_fmt_num(m.get('mean_abs_distortion'), '.2f', '%')} / "
                    f"{_fmt_num(m.get('median_abs_distortion'), '.2f', '%')} / "
                    f"{_fmt_num(m.get('p95_abs_distortion'), '.2f', '%')}",
                    "100 × |d₂D − d₃D| / d₃D over 2-ring neighborhoods",
                    "Per-vertex magnitude error comparing 2D Euclidean vs. 3D geodesic distances across all 2-hop neighbors.",
                ),
                (
                    "2-ring signed distortion (mean / med)",
                    f"{_fmt_num(m.get('mean_signed_distortion'), '+.2f', '%')} / "
                    f"{_fmt_num(m.get('median_signed_distortion'), '+.2f', '%')}",
                    "+ stretched / − compressed",
                    "Signed relative distance error showing whether the flatmap is systematically stretched (+) or compressed (−).",
                ),
                (
                    "1-ring edge ratio l₂D / l₃D (med [p5–p95])",
                    f"{_fmt_num(m.get('edge_ratio_median'), '.3f')} "
                    f"[{_fmt_num(m.get('edge_ratio_p05'), '.3f')}–{_fmt_num(m.get('edge_ratio_p95'), '.3f')}]",
                    f"IQR = {_fmt_num(m.get('edge_ratio_iqr'), '.3f')}",
                    "Distribution of 2D-to-3D mesh edge length ratios. Ideal median is 1.000 with narrow IQR.",
                ),
                (
                    "Surface area 3D → 2D (mm²)",
                    f"{_fmt_num(m.get('area_3d'), ',.0f')} → {_fmt_num(m.get('area_2d'), ',.0f')}",
                    f"Global ratio A₂D/A₃D = {_fmt_num(m.get('global_area_ratio'), '.4f')}",
                    "Total 3D base surface area compared against total positive 2D flatmap area.",
                ),
                (
                    "Local area |log₂(A₂D/A₃D)| (med / p95)",
                    f"{_fmt_num(m.get('median_abs_log2_area_ratio'), '.3f')} / "
                    f"{_fmt_num(m.get('p95_abs_log2_area_ratio'), '.3f')}",
                    f"{_fmt_num(m.get('pct_within_2x_area'), '.1f', '%')} of faces within [0.5×, 2×] area",
                    "Log₂ ratio of local triangle area; 0 = exact area match, 1.0 = factor-of-2 expansion or compression.",
                ),
                (
                    "Corner angle error |Δθ| (mean / med / p95)",
                    f"{_fmt_num(m.get('mean_angle_error_deg'), '.2f', '°')} / "
                    f"{_fmt_num(m.get('median_angle_error_deg'), '.2f', '°')} / "
                    f"{_fmt_num(m.get('p95_angle_error_deg'), '.2f', '°')}",
                    "Absolute difference between 2D and 3D triangle angles",
                    "Average angular distortion across all 3F triangle corners in degrees (0° = perfectly angle-preserving).",
                ),
                (
                    "Conformal anisotropy σ₁/σ₂ (med / p95)",
                    f"{_fmt_num(m.get('median_conformal_ratio'), '.3f')} / "
                    f"{_fmt_num(m.get('p95_conformal_ratio'), '.3f')}",
                    "1.0 = perfectly conformal (angle-preserving)",
                    "Ratio of largest to smallest singular value of each triangle's 3D→2D Jacobian (1.0 = isotropic/conformal).",
                ),
                (
                    "Symmetric Dirichlet energy (area-weighted)",
                    _fmt_num(m.get("mean_symmetric_dirichlet"), ".3f"),
                    "2.0 = isometric; measures combined stretch & compression",
                    "Area-weighted mean of ½(σ₁² + σ₂² + σ₁⁻² + σ₂⁻²). Equals 2.0 for an exact isometry and penalizes both stretching and squashing.",
                ),
            ]
        )

    metrics_table_rows = "".join(
        f'<tr class="has-tip" {_tip_attrs(k, tip_txt)}>'
        f"<td>{html.escape(k)}</td>"
        f'<td class="num"><strong>{html.escape(v)}</strong></td>'
        f'<td class="muted-cell">{html.escape(d)}</td></tr>'
        for k, v, d, tip_txt in metric_rows
    )

    # Cuts & Backend provenance table
    prov_rows = [
        ("Backend", hd["backend_label"]),
        ("Runtime", hd.get("elapsed_time") or "—"),
    ]
    if hd.get("curv_source"):
        prov_rows.append(("Curvature source", hd["curv_source"]))
    if hd.get("template_file"):
        prov_rows.append(("Cut template", hd["template_file"]))
    if hd.get("refine_geodesic") is not None:
        prov_rows.append(
            ("Geodesic cut refinement", "Enabled" if hd["refine_geodesic"] else "Off")
        )
    for pk, pv in hd.get("backend_params", {}).items():
        prov_rows.append((f"Param · {pk}", pv))
    for fk, fv in hd.get("files", {}).items():
        if fv:
            prov_rows.append((fk.replace("_", " ").capitalize(), fv))

    prov_html_rows = "".join(
        f'<tr><td>{html.escape(k)}</td><td class="mono-cell">{html.escape(str(v))}</td></tr>'
        for k, v in prov_rows
    )

    cuts_section = ""
    if hd.get("cuts"):
        cut_pills = "".join(
            f'<div class="cut-pill"><span>{html.escape(k)}</span>'
            f"<strong>{v:,}</strong></div>"
            for k, v in hd["cuts"].items()
        )
        cuts_section = (
            '<div class="cuts-box">'
            '<div class="sub-section-title">Projected Cut Vertex Counts</div>'
            f'<div class="cut-pills">{cut_pills}</div></div>'
        )

    logs_html = ""
    log_blocks = []
    if hd["logs"].get("flatten"):
        log_blocks.append(
            '<details class="log-details"><summary>Flattening Log Excerpt</summary>'
            f"<pre>{html.escape(hd['logs']['flatten'])}</pre></details>"
        )
    if hd["logs"].get("projection"):
        log_blocks.append(
            '<details class="log-details"><summary>Projection Log Excerpt</summary>'
            f"<pre>{html.escape(hd['logs']['projection'])}</pre></details>"
        )
    if log_blocks:
        logs_html = '<div class="logs-wrap">' + "".join(log_blocks) + "</div>"

    return f"""
    <div class="hemi-panel{active_cls}" data-hemi-panel="{idx}" data-hemi="{html.escape(hemi)}">
      <div class="hemi-banner">
        <div class="hemi-banner-left">
          <div class="hemi-title-row">
            <h2>{html.escape(hemi_name)}</h2>
            <span class="backend-chip {_tone_badge_class(hd.get("backend_tone"))}">{html.escape(hd["backend_label"])}</span>
            {_status_badge(hd["qc_status"])}
          </div>
          <div class="qc-strip">{"".join(checks_html)}</div>
        </div>
      </div>

      <div class="kpi-grid">{"".join(kpi_cards)}</div>

      {fullres_html}

      <section class="panel-card viewers-section">
        <div class="section-header">
          <span>Interactive Surface Inspection (3D ↔ 2D Linked)</span>
          <span class="count-chip">Decimated WebGL preview · Exact full-res cuts, boundaries &amp; flips overlaid</span>
        </div>
        <div class="{viewers_grid_cls}">
          {viewer_3d_html}
          {viewer_2d_html}
        </div>
      </section>

      {charts_html}

      <div class="details-grid">
        <section class="panel-card">
          <div class="section-header"><span>Detailed QC Metrics</span><span class="count-chip">Hover any row for definition</span></div>
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Metric</th><th class="num">Value</th><th>Notes</th></tr></thead>
              <tbody>{metrics_table_rows}</tbody>
            </table>
          </div>
        </section>

        <section class="panel-card">
          <div class="section-header"><span>Run Provenance &amp; Configuration</span></div>
          {cuts_section}
          <div class="table-wrap">
            <table class="data-table">
              <thead><tr><th>Field</th><th>Value</th></tr></thead>
              <tbody>{prov_html_rows}</tbody>
            </table>
          </div>
          {logs_html}
        </section>
      </div>
    </div>
    """


def render_report_html(
    hemispheres_data: list[dict[str, Any]],
    subject: str | None = None,
    title: str | None = None,
    version: str = "",
    generated_at: str = "",
) -> str:
    """Render the full self-contained HTML QC report document."""
    subject_label = subject or "Cortical Surface"
    doc_title = title or f"AutoFlatten QC Report — {subject_label}"

    statuses = {hd["qc_status"] for hd in hemispheres_data}
    if "fail" in statuses:
        overall_status = "fail"
    elif "warn" in statuses:
        overall_status = "warn"
    else:
        overall_status = "pass"

    seen_backends: dict[str, tuple[str, str]] = {}
    for hd in hemispheres_data:
        b = hd["backend"]
        if b not in seen_backends:
            seen_backends[b] = (
                hd.get("backend_label", b),
                hd.get("backend_tone", "neutral"),
            )
    backend_badges = "".join(
        f'<span class="backend-chip {_tone_badge_class(tone)}">'
        f"{html.escape(hd_label)}</span>"
        for hd_label, tone in seen_backends.values()
    )

    # Compact telemetry strip in header (consistent with AutoFlatten Studio)
    hemi_count_lbl = ", ".join(hd["hemi"].upper() for hd in hemispheres_data)
    total_flips = sum(
        hd["metrics"].get("n_flipped", 0)
        for hd in hemispheres_data
        if hd["has_flatmap"]
    )
    has_any_flat = any(hd["has_flatmap"] for hd in hemispheres_data)
    flip_tele_cls = "good" if total_flips == 0 else "warn"
    tele_strip = (
        '<div class="telemetry-strip">'
        f'<div class="tele-badge"><span class="tele-label">Hemis</span>'
        f'<span class="tele-val">{html.escape(hemi_count_lbl)}</span></div>'
        + (
            f'<div class="tele-badge"><span class="tele-label">Total Flips</span>'
            f'<span class="tele-val {flip_tele_cls}">{total_flips:,}</span></div>'
            if has_any_flat
            else ""
        )
        + f'<div class="tele-badge"><span class="tele-label">Generated</span>'
        f'<span class="tele-val">{html.escape(generated_at.split(" ")[0] if generated_at else "—")}</span></div>'
        "</div>"
    )

    tabs_html = ""
    if len(hemispheres_data) > 1:
        tab_btns = []
        for idx, hd in enumerate(hemispheres_data):
            cls = " active" if idx == 0 else ""
            lbl = (
                "Left Hemisphere (lh)"
                if hd["hemi"] == "lh"
                else "Right Hemisphere (rh)"
            )
            tab_btns.append(
                f'<button type="button" class="hemi-tab{cls}" data-tab-idx="{idx}">'
                f"{html.escape(lbl)} {_status_badge(hd['qc_status'])}</button>"
            )
        tabs_html = (
            '<nav class="hemi-tabs" role="tablist">' + "".join(tab_btns) + "</nav>"
        )

    overview_html = _render_overview_table(hemispheres_data)
    panels_html = "".join(
        _render_hemi_panel(hd, idx, active=(idx == 0))
        for idx, hd in enumerate(hemispheres_data)
    )

    viewer_payload = [
        {
            "hemi": hd["hemi"],
            "has_flatmap": hd["has_flatmap"],
            "mesh_3d": hd["mesh_3d"],
            "mesh_2d": hd["mesh_2d"],
        }
        for hd in hemispheres_data
    ]
    payload_json = json.dumps(viewer_payload, separators=(",", ":")).replace(
        "</", "<\\/"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(doc_title)}</title>
<style>
{_REPORT_CSS}
</style>
</head>
<body>
<header class="topbar">
  <div class="brand-group">
    <span class="brand-title">AutoFlatten QC Report</span>
    <span class="subject-badge">{html.escape(subject_label)}</span>
    <span class="version-tag">v{html.escape(version)}</span>
  </div>
  <div class="topbar-right">
    {tele_strip}
    <div class="header-badges">
      {backend_badges}
      {_status_badge(overall_status, f"QC {overall_status.upper()}")}
    </div>
    <button type="button" class="btn btn-sm" id="theme-toggle" title="Toggle dark/light theme">◐ Light</button>
  </div>
</header>

<div class="app">
  <main class="content">
    {overview_html}
    {tabs_html}
    {panels_html}
  </main>

  <footer class="footer">
    Generated by <strong>AutoFlatten</strong> v{html.escape(version)} · {html.escape(generated_at)} · Self-contained offline QC report
  </footer>
</div>

<!-- Styled floating tooltip -->
<div id="af-tooltip" class="af-tooltip" role="tooltip" aria-hidden="true">
  <div class="af-tip-title"></div>
  <div class="af-tip-what"></div>
  <div class="af-tip-rule"></div>
  <div class="af-tip-guide"></div>
</div>

<!-- Full-resolution image lightbox -->
<div id="af-lightbox" class="af-lightbox" aria-hidden="true">
  <div class="af-lb-inner">
    <div class="af-lb-head">
      <div>
        <div class="af-lb-title"></div>
        <div class="af-lb-sub"></div>
      </div>
      <div class="af-lb-actions">
        <button type="button" class="btn btn-sm" id="lb-prev">← Prev</button>
        <button type="button" class="btn btn-sm" id="lb-next">Next →</button>
        <button type="button" class="btn btn-sm btn-danger" id="lb-close">✕ Close</button>
      </div>
    </div>
    <div class="af-lb-img-wrap">
      <img id="af-lb-img" alt=""/>
    </div>
  </div>
</div>

<script id="af-payload" type="application/json">{payload_json}</script>
<script>
{_REPORT_JS}
</script>
</body>
</html>
"""


_REPORT_CSS = r"""
:root {
  --bg: #0b0f17;
  --bg-panel: #111827;
  --bg-card: #161f30;
  --bg-elev: #1d283d;
  --border: #26334d;
  --border-hi: #384a6e;
  --text: #e5e7eb;
  --text-strong: #f8fafc;
  --text-dim: #94a3b8;
  --text-muted: #64748b;
  --accent: #38bdf8;
  --accent-dim: rgba(56, 189, 248, 0.16);
  --cyan: #22d3ee;
  --green: #22c55e;
  --green-dim: rgba(34, 197, 94, 0.15);
  --green-text: #86efac;
  --amber: #f59e0b;
  --amber-dim: rgba(245, 158, 11, 0.15);
  --amber-text: #fcd34d;
  --red: #ef4444;
  --red-dim: rgba(239, 68, 68, 0.16);
  --red-text: #fca5a5;
  --svg-ref-primary: #f8fafc;
  --svg-ref-secondary: #94a3b8;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
}
[data-theme="light"] {
  --bg: #f1f5f9;
  --bg-panel: #ffffff;
  --bg-card: #f8fafc;
  --bg-elev: #e2e8f0;
  --border: #cbd5e1;
  --border-hi: #94a3b8;
  --text: #0f172a;
  --text-strong: #020617;
  --text-dim: #475569;
  --text-muted: #64748b;
  --accent: #0284c7;
  --accent-dim: rgba(2, 132, 199, 0.12);
  --cyan: #0891b2;
  --green: #16a34a;
  --green-dim: rgba(22, 163, 74, 0.12);
  --green-text: #166534;
  --amber: #d97706;
  --amber-dim: rgba(217, 119, 6, 0.14);
  --amber-text: #92400e;
  --red: #dc2626;
  --red-dim: rgba(220, 38, 38, 0.12);
  --red-text: #991b1b;
  --svg-ref-primary: #0f172a;
  --svg-ref-secondary: #475569;
}

* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: var(--sans);
  background: var(--bg);
  color: var(--text);
  font-size: 13px;
  line-height: 1.45;
  -webkit-font-smoothing: antialiased;
}

/* --- Topbar (AutoFlatten Interactive Studio style) --- */
header.topbar {
  position: sticky;
  top: 0;
  z-index: 30;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 8px 18px;
  background: var(--bg-panel);
  border-bottom: 1px solid var(--border);
  min-height: 52px;
  flex-wrap: wrap;
}
.brand-group { display: flex; align-items: center; gap: 10px; min-width: 0; }
.brand-title {
  font-size: 14px; font-weight: 650; letter-spacing: 0.01em;
  color: var(--text-strong); white-space: nowrap;
}
.subject-badge {
  font-family: var(--mono); font-size: 11px; padding: 2px 9px;
  border-radius: 999px; background: var(--bg-elev);
  border: 1px solid var(--border-hi); color: var(--accent); white-space: nowrap;
}
.version-tag {
  font-family: var(--mono); font-size: 11px; color: var(--text-muted);
}
.topbar-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.header-badges { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }

.telemetry-strip { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.tele-badge {
  display: flex; flex-direction: column; padding: 2px 8px; border-radius: 6px;
  background: var(--bg-card); border: 1px solid var(--border); min-width: 64px;
}
.tele-label {
  font-size: 9px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--text-muted);
}
.tele-val { font-family: var(--mono); font-size: 11.5px; font-weight: 600; color: var(--text); }
.tele-val.good { color: var(--green-text); }
.tele-val.warn { color: var(--amber-text); }

/* --- Status Pills & Backend Badges --- */
.status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 10px; border-radius: 999px; font-size: 11px; font-weight: 600;
  border: 1px solid var(--border); background: var(--bg-card); white-space: nowrap;
}
.status-pill .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--text-muted); }
.status-pill.ready { border-color: rgba(34,197,94,0.35); background: var(--green-dim); color: var(--green-text); }
.status-pill.ready .dot { background: var(--green); }
.status-pill.warn { border-color: rgba(245,158,11,0.45); background: var(--amber-dim); color: var(--amber-text); }
.status-pill.warn .dot { background: var(--amber); }
.status-pill.error { border-color: rgba(239,68,68,0.45); background: var(--red-dim); color: var(--red-text); }
.status-pill.error .dot { background: var(--red); }

.backend-chip {
  display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px;
  font-size: 11px; font-weight: 600; border: 1px solid transparent; white-space: nowrap;
}
.badge-indigo { background: rgba(99,102,241,0.18); border-color: rgba(129,140,248,0.4); color: #a5b4fc; }
.badge-violet { background: rgba(139,92,246,0.18); border-color: rgba(167,139,250,0.4); color: #c4b5fd; }
.badge-emerald { background: rgba(16,185,129,0.18); border-color: rgba(52,211,153,0.45); color: #6ee7b7; }
.badge-amber { background: var(--amber-dim); border-color: rgba(245,158,11,0.4); color: var(--amber-text); }
.badge-sky { background: var(--accent-dim); border-color: rgba(56,189,248,0.4); color: var(--accent); }
.badge-neutral { background: var(--bg-elev); border-color: var(--border-hi); color: var(--text-dim); }
[data-theme="light"] .badge-indigo { background: #e0e7ff; color: #3730a3; border-color: #c7d2fe; }
[data-theme="light"] .badge-violet { background: #ede9fe; color: #5b21b6; border-color: #ddd6fe; }
[data-theme="light"] .badge-emerald { background: #d1fae5; color: #065f46; border-color: #a7f3d0; }

/* --- Buttons & Inputs --- */
.btn {
  appearance: none; border: 1px solid var(--border-hi); background: var(--bg-elev);
  color: var(--text); border-radius: 6px; padding: 5px 10px; font-size: 12px;
  font-weight: 550; cursor: pointer; display: inline-flex; align-items: center;
  justify-content: center; gap: 5px; transition: background 0.12s, border-color 0.12s;
  user-select: none;
}
.btn:hover { border-color: var(--accent); color: var(--text-strong); }
.btn-sm { padding: 3px 8px; font-size: 11px; }
.btn-danger { color: var(--red-text); border-color: rgba(239,68,68,0.4); background: var(--red-dim); }
.btn-danger:hover { border-color: var(--red); }
.select-input {
  background: var(--bg); border: 1px solid var(--border-hi); border-radius: 6px;
  padding: 4px 8px; color: var(--text); font-size: 11.5px; font-weight: 550;
  outline: none; cursor: pointer;
}
.select-input:focus { border-color: var(--accent); }

/* --- Layout Container --- */
.app { max-width: 1500px; margin: 0 auto; padding: 16px 20px 36px; }
.panel-card {
  background: var(--bg-panel); border: 1px solid var(--border);
  border-radius: 8px; padding: 14px 16px; margin-bottom: 14px;
}
.section-header {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--text-dim); margin-bottom: 12px; flex-wrap: wrap;
}
.sub-section-title {
  font-size: 11px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.05em; color: var(--text-dim); margin-bottom: 7px;
}
.count-chip {
  font-family: var(--mono); font-size: 10.5px; text-transform: none; letter-spacing: 0;
  font-weight: 500; padding: 2px 8px; border-radius: 999px;
  background: var(--bg-elev); color: var(--text-dim); border: 1px solid var(--border);
}

/* --- Hemisphere Tabs --- */
.hemi-tabs { display: flex; gap: 8px; margin-bottom: 14px; flex-wrap: wrap; }
.hemi-tab {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 7px 14px; border-radius: 7px; border: 1px solid var(--border);
  background: var(--bg-panel); color: var(--text-dim); font-weight: 600;
  font-size: 12.5px; cursor: pointer; transition: all 0.12s ease;
}
.hemi-tab:hover { border-color: var(--border-hi); color: var(--text); }
.hemi-tab.active {
  background: rgba(34, 211, 238, 0.14); border-color: var(--cyan);
  color: var(--text-strong); box-shadow: inset 0 0 0 1px rgba(34, 211, 238, 0.25);
}
.hemi-panel { display: none; }
.hemi-panel.active { display: block; }

/* --- Hemisphere Banner & QC Chips --- */
.hemi-banner { margin-bottom: 14px; }
.hemi-title-row {
  display: flex; align-items: center; gap: 9px; flex-wrap: wrap; margin-bottom: 9px;
}
.hemi-title-row h2 { margin: 0; font-size: 16px; font-weight: 700; color: var(--text-strong); }
.qc-strip { display: flex; flex-wrap: wrap; gap: 7px; }
.qc-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 6px; font-size: 11.5px;
  border: 1px solid var(--border); background: var(--bg-card);
  cursor: help; transition: border-color 0.12s, background 0.12s;
}
.qc-chip .dot { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }
.qc-chip .qc-name { color: var(--text-dim); }
.qc-chip .qc-val { font-family: var(--mono); font-weight: 650; color: var(--text-strong); }
.qc-chip-pass .dot { background: var(--green); }
.qc-chip-pass:hover { border-color: rgba(34,197,94,0.55); }
.qc-chip-warn { border-color: rgba(245,158,11,0.45); background: var(--amber-dim); }
.qc-chip-warn .dot { background: var(--amber); }
.qc-chip-warn:hover { border-color: var(--amber); }
.qc-chip-fail { border-color: rgba(239,68,68,0.5); background: var(--red-dim); }
.qc-chip-fail .dot { background: var(--red); }
.qc-chip-fail:hover { border-color: var(--red); }

.has-tip { cursor: help; }
.tip-dot {
  display: inline-flex; align-items: center; justify-content: center;
  width: 14px; height: 14px; border-radius: 50%; font-size: 9.5px; font-weight: 700;
  background: var(--bg-elev); border: 1px solid var(--border-hi);
  color: var(--text-dim); margin-left: 2px; vertical-align: middle; flex-shrink: 0;
}

/* --- KPI Grid --- */
.kpi-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 10px; margin-bottom: 14px;
}
.kpi-card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 8px; padding: 12px 14px;
}
.kpi-label {
  display: inline-flex; align-items: center; gap: 5px;
  font-size: 10.5px; font-weight: 700; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--text-dim); margin-bottom: 6px;
}
.kpi-main {
  font-family: var(--mono); font-size: 21px; font-weight: 700;
  color: var(--text-strong); margin-bottom: 7px; letter-spacing: -0.02em;
}
.kpi-unit { font-family: var(--sans); font-size: 12px; font-weight: 500; color: var(--text-dim); }
.val-good { color: var(--green-text); }
.val-warn { color: var(--amber-text); }
.val-bad { color: var(--red-text); }
.kpi-sub {
  display: flex; flex-direction: column; gap: 2px;
  font-family: var(--mono); font-size: 11px; color: var(--text-dim);
}

/* --- Full-Resolution Flatmaps Gallery --- */
.fullres-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px;
}
@media (max-width: 980px) { .fullres-grid { grid-template-columns: 1fr; } }
.fullres-card {
  margin: 0; background: #0b0f17; border: 1px solid var(--border);
  border-radius: 8px; overflow: hidden; cursor: zoom-in;
  display: flex; flex-direction: column;
  transition: border-color 0.14s, transform 0.12s;
}
.fullres-card:hover { border-color: var(--accent); transform: translateY(-1px); }
.fullres-head {
  display: flex; align-items: center; justify-content: space-between;
  padding: 7px 10px; background: var(--bg-card); border-bottom: 1px solid var(--border);
}
.fullres-title { font-size: 12px; font-weight: 650; color: var(--text-strong); }
.fullres-expand {
  font-family: var(--mono); font-size: 10.5px; color: var(--accent);
}
.fullres-card img {
  width: 100%; height: auto; display: block; background: #0b0f17;
}
.fullres-card figcaption {
  padding: 6px 10px; font-family: var(--mono); font-size: 10.5px;
  color: var(--text-dim); background: var(--bg-card); border-top: 1px solid var(--border);
}

/* --- Interactive Studio Split Viewports --- */
.studio-viewports {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  border: 1px solid var(--border); border-radius: 8px; overflow: hidden;
  background: #070a10;
}
.studio-viewports.single-pane { grid-template-columns: 1fr; }
@media (max-width: 980px) { .studio-viewports { grid-template-columns: 1fr; } }
.studio-pane-wrap {
  display: flex; flex-direction: column; min-width: 0;
}
.studio-pane-wrap + .studio-pane-wrap { border-left: 1px solid var(--border); }
@media (max-width: 980px) {
  .studio-pane-wrap + .studio-pane-wrap { border-left: none; border-top: 1px solid var(--border); }
}
.studio-subbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: 7px;
  padding: 7px 10px; background: var(--bg-card); border-bottom: 1px solid var(--border);
}
.vp-stage.studio-pane {
  position: relative; width: 100%; flex: 1; min-height: 440px;
  background: radial-gradient(circle at 50% 45%, #111929 0%, #080c14 78%);
  overflow: hidden; cursor: grab;
}
.vp-stage:active { cursor: grabbing; }
.vp-canvas, .vp-hud { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }
.vp-hud { pointer-events: none; }

.pane-overlay-tl {
  position: absolute; top: 10px; left: 10px; z-index: 4; pointer-events: none;
}
.pane-title {
  display: inline-flex; align-items: center; gap: 6px;
  background: rgba(11, 15, 23, 0.8); backdrop-filter: blur(6px);
  border: 1px solid #26334d; border-radius: 6px; padding: 4px 9px;
  font-size: 11.5px; font-weight: 600; color: #e2e8f0;
}
.pane-sub { font-family: var(--mono); font-weight: 400; font-size: 10.5px; color: #94a3b8; }
.swatch-dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }

.pane-overlay-tr {
  position: absolute; top: 10px; right: 10px; z-index: 4;
  display: flex; gap: 4px; flex-wrap: wrap; justify-content: flex-end; max-width: 58%;
}
.cam-btn {
  appearance: none; background: rgba(17, 24, 39, 0.84); backdrop-filter: blur(6px);
  border: 1px solid #384a6e; color: #94a3b8; font-size: 10.5px; font-weight: 600;
  padding: 3px 7px; border-radius: 5px; cursor: pointer;
}
.cam-btn:hover { color: #f8fafc; border-color: #38bdf8; }
.cam-btn.active {
  background: rgba(34, 211, 238, 0.22); border-color: #22d3ee; color: #67e8f9;
}

.pane-overlay-bl {
  position: absolute; bottom: 10px; left: 10px; z-index: 4;
  display: flex; align-items: center; gap: 8px;
  background: rgba(11, 15, 23, 0.78); border: 1px solid #26334d;
  border-radius: 6px; padding: 3px 8px; font-size: 11px; color: #cbd5e1;
}
.pane-overlay-br {
  position: absolute; bottom: 10px; right: 10px; z-index: 4; pointer-events: none;
  font-size: 10.5px; color: #94a3b8; background: rgba(11, 15, 23, 0.78);
  border: 1px solid #26334d; border-radius: 6px; padding: 3px 8px;
}
.colorbar-overlay {
  position: absolute; right: 10px; top: 10px; z-index: 4;
  display: flex; align-items: center; gap: 6px;
  background: rgba(11, 15, 23, 0.82); backdrop-filter: blur(6px);
  border: 1px solid #26334d; color: #e2e8f0;
  padding: 4px 9px; border-radius: 6px; font-family: var(--mono);
  font-size: 10.5px; pointer-events: none;
}
.cb-bar { width: 105px; height: 8px; border-radius: 999px; border: 1px solid rgba(255,255,255,0.2); }
.vp-toggle {
  display: inline-flex; align-items: center; gap: 4px; font-size: 11.5px;
  color: var(--text-dim); cursor: pointer; user-select: none;
}
.vp-toggle input { accent-color: var(--accent); cursor: pointer; }
.inspector-bar {
  padding: 7px 11px; font-family: var(--mono); font-size: 11px; color: var(--text-dim);
  border-top: 1px solid var(--border); background: var(--bg-card); min-height: 32px;
}
.inspector-bar strong { color: var(--cyan); }

/* --- Charts & Tables --- */
.charts-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 10px;
}
.chart-box {
  border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; background: var(--bg-card);
}
.chart-wide { margin-top: 10px; }
.hist-svg, .conv-svg { width: 100%; height: auto; display: block; }
.svg-title { font-size: 11.5px; font-weight: 700; fill: var(--text-strong); }
.svg-tick { font-family: var(--mono); font-size: 9.5px; fill: var(--text-dim); }
.svg-xlabel { font-size: 10px; fill: var(--text-dim); }
.svg-legend { font-family: var(--mono); font-size: 9.5px; font-weight: 600; }
.svg-axis { stroke: var(--border-hi); stroke-width: 1; }
.svg-muted { font-size: 12px; fill: var(--text-muted); }

.details-grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 14px; }
@media (max-width: 980px) { .details-grid { grid-template-columns: 1fr; } }
.table-wrap { overflow-x: auto; }
.data-table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
.data-table th, .data-table td {
  padding: 7px 9px; border-bottom: 1px solid var(--border); text-align: left;
}
.data-table th {
  font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.05em;
  color: var(--text-dim); font-weight: 700; background: var(--bg-card);
}
.data-table td.num, .data-table th.num {
  text-align: right; font-family: var(--mono); white-space: nowrap;
}
.data-table tbody tr:hover { background: var(--bg-card); }
.overview-row { cursor: pointer; }
.hemi-tag {
  font-family: var(--mono); font-weight: 700; padding: 2px 7px; border-radius: 4px;
  background: var(--bg-elev); border: 1px solid var(--border-hi); color: var(--accent);
}
.muted-cell { color: var(--text-dim); font-size: 11.5px; }
.mono-cell {
  font-family: var(--mono); font-size: 11px; word-break: break-all; color: var(--text-dim);
}

.cuts-box { margin-bottom: 12px; }
.cut-pills { display: flex; flex-wrap: wrap; gap: 6px; }
.cut-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 3px 9px; border-radius: 6px; background: var(--bg-card);
  border: 1px solid var(--border); font-size: 11.5px;
}
.cut-pill span { color: var(--text-dim); }
.cut-pill strong { font-family: var(--mono); color: var(--text-strong); }

.logs-wrap { margin-top: 12px; display: flex; flex-direction: column; gap: 8px; }
.log-details {
  border: 1px solid var(--border); border-radius: 6px; background: var(--bg-card);
}
.log-details summary {
  padding: 7px 11px; cursor: pointer; font-weight: 600; font-size: 12px; color: var(--text);
}
.log-details pre {
  margin: 0; padding: 10px 11px; border-top: 1px solid var(--border);
  font-family: var(--mono); font-size: 10.5px; color: var(--text-dim);
  overflow-x: auto; max-height: 260px; white-space: pre;
}

/* --- Floating Styled QC Tooltip --- */
.af-tooltip {
  position: fixed;
  z-index: 9999;
  max-width: 330px;
  padding: 10px 12px;
  border-radius: 8px;
  background: #0d1424;
  border: 1px solid #38bdf8;
  box-shadow: 0 12px 28px rgba(0, 0, 0, 0.55);
  color: #e5e7eb;
  font-size: 12px;
  line-height: 1.4;
  pointer-events: none;
  opacity: 0;
  transform: translateY(4px);
  transition: opacity 0.12s ease, transform 0.12s ease;
}
.af-tooltip.visible { opacity: 1; transform: translateY(0); }
.af-tip-title { font-weight: 700; color: #38bdf8; margin-bottom: 4px; font-size: 12px; }
.af-tip-what { color: #e2e8f0; margin-bottom: 5px; }
.af-tip-rule {
  font-family: var(--mono); font-size: 10.5px; color: #fcd34d;
  background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(245, 158, 11, 0.3);
  border-radius: 5px; padding: 3px 7px; margin-bottom: 5px;
}
.af-tip-guide { color: #94a3b8; font-size: 11.5px; }
.af-tip-rule:empty, .af-tip-guide:empty { display: none; }

/* --- Lightbox Modal --- */
.af-lightbox {
  position: fixed; inset: 0; z-index: 10000;
  background: rgba(5, 8, 15, 0.88); backdrop-filter: blur(8px);
  display: none; align-items: center; justify-content: center; padding: 20px;
}
.af-lightbox.open { display: flex; }
.af-lb-inner {
  width: min(1040px, 95vw); max-height: 92vh;
  background: var(--bg-panel); border: 1px solid var(--border-hi);
  border-radius: 10px; overflow: hidden; display: flex; flex-direction: column;
  box-shadow: 0 24px 60px rgba(0, 0, 0, 0.7);
}
.af-lb-head {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  padding: 10px 14px; background: var(--bg-card); border-bottom: 1px solid var(--border);
}
.af-lb-title { font-weight: 700; font-size: 14px; color: var(--text-strong); }
.af-lb-sub { font-family: var(--mono); font-size: 11px; color: var(--text-dim); margin-top: 2px; }
.af-lb-actions { display: flex; gap: 6px; flex-shrink: 0; }
.af-lb-img-wrap {
  flex: 1; min-height: 0; overflow: auto; display: flex;
  align-items: center; justify-content: center; background: #0b0f17; padding: 12px;
}
#af-lb-img { max-width: 100%; max-height: 78vh; height: auto; display: block; border-radius: 4px; }

.footer {
  text-align: center; color: var(--text-muted); font-size: 11.5px; margin-top: 12px;
}
"""


_REPORT_JS = r"""
(function () {
  "use strict";

  // --- Theme toggle (default: AutoFlatten Studio Dark) ---
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      document.documentElement.setAttribute("data-theme", isLight ? "dark" : "light");
      themeBtn.textContent = isLight ? "◐ Light" : "◐ Dark";
    });
  }

  // --- Rich Floating Hover Tooltips ---
  const tooltip = document.getElementById("af-tooltip");
  if (tooltip) {
    const tTitle = tooltip.querySelector(".af-tip-title");
    const tWhat = tooltip.querySelector(".af-tip-what");
    const tRule = tooltip.querySelector(".af-tip-rule");
    const tGuide = tooltip.querySelector(".af-tip-guide");
    let activeTarget = null;

    function positionTip(x, y) {
      const pad = 14;
      const vw = window.innerWidth, vh = window.innerHeight;
      const rect = tooltip.getBoundingClientRect();
      let left = x + 14;
      let top = y + 16;
      if (left + rect.width + pad > vw) left = Math.max(pad, x - rect.width - 14);
      if (top + rect.height + pad > vh) top = Math.max(pad, y - rect.height - 14);
      tooltip.style.left = left + "px";
      tooltip.style.top = top + "px";
    }

    function showTip(el, clientX, clientY) {
      activeTarget = el;
      tTitle.textContent = el.dataset.tipTitle || "";
      tWhat.textContent = el.dataset.tipWhat || "";
      tRule.textContent = el.dataset.tipRule || "";
      tGuide.textContent = el.dataset.tipGuide || "";
      tooltip.classList.add("visible");
      tooltip.setAttribute("aria-hidden", "false");
      positionTip(clientX, clientY);
    }

    function hideTip() {
      activeTarget = null;
      tooltip.classList.remove("visible");
      tooltip.setAttribute("aria-hidden", "true");
    }

    document.addEventListener("pointerover", (e) => {
      const el = e.target.closest("[data-tip-title]");
      if (el) showTip(el, e.clientX, e.clientY);
    });
    document.addEventListener("pointermove", (e) => {
      if (activeTarget) positionTip(e.clientX, e.clientY);
    });
    document.addEventListener("pointerout", (e) => {
      if (!activeTarget) return;
      const rel = e.relatedTarget;
      if (!rel || !activeTarget.contains(rel)) {
        const next = rel && rel.closest ? rel.closest("[data-tip-title]") : null;
        if (next) showTip(next, e.clientX, e.clientY);
        else hideTip();
      }
    });
    document.addEventListener("focusin", (e) => {
      const el = e.target.closest("[data-tip-title]");
      if (el) {
        const r = el.getBoundingClientRect();
        showTip(el, r.left + r.width / 2, r.bottom);
      }
    });
    document.addEventListener("focusout", () => hideTip());
  }

  // --- Full-Resolution Flatmap Lightbox ---
  const lb = document.getElementById("af-lightbox");
  if (lb) {
    const lbImg = document.getElementById("af-lb-img");
    const lbTitle = lb.querySelector(".af-lb-title");
    const lbSub = lb.querySelector(".af-lb-sub");
    let lbCards = [];
    let lbIdx = 0;

    function openLightbox(hemiIdx, figIdx) {
      const panel = document.querySelector(`[data-hemi-panel="${hemiIdx}"]`);
      if (!panel) return;
      lbCards = Array.from(panel.querySelectorAll(".fullres-card"));
      if (!lbCards.length) return;
      lbIdx = ((figIdx % lbCards.length) + lbCards.length) % lbCards.length;
      showLbSlide();
      lb.classList.add("open");
      lb.setAttribute("aria-hidden", "false");
    }
    function showLbSlide() {
      const card = lbCards[lbIdx];
      if (!card) return;
      const img = card.querySelector("img");
      lbImg.src = img.src;
      lbImg.alt = img.alt;
      lbTitle.textContent = card.querySelector(".fullres-title").textContent;
      lbSub.textContent = card.querySelector("figcaption").textContent;
    }
    function closeLightbox() {
      lb.classList.remove("open");
      lb.setAttribute("aria-hidden", "true");
    }

    document.addEventListener("click", (e) => {
      const card = e.target.closest(".fullres-card");
      if (card) {
        openLightbox(Number(card.dataset.lightboxHemi), Number(card.dataset.lightboxIdx));
      }
    });
    lb.addEventListener("click", (e) => {
      if (e.target === lb) closeLightbox();
    });
    document.getElementById("lb-close").addEventListener("click", closeLightbox);
    document.getElementById("lb-prev").addEventListener("click", () => {
      if (!lbCards.length) return;
      lbIdx = (lbIdx - 1 + lbCards.length) % lbCards.length;
      showLbSlide();
    });
    document.getElementById("lb-next").addEventListener("click", () => {
      if (!lbCards.length) return;
      lbIdx = (lbIdx + 1) % lbCards.length;
      showLbSlide();
    });
    document.addEventListener("keydown", (e) => {
      if (!lb.classList.contains("open")) return;
      if (e.key === "Escape") closeLightbox();
      else if (e.key === "ArrowLeft") {
        lbIdx = (lbIdx - 1 + lbCards.length) % lbCards.length; showLbSlide();
      } else if (e.key === "ArrowRight") {
        lbIdx = (lbIdx + 1) % lbCards.length; showLbSlide();
      }
    });
  }

  // --- Binary Decompression (RFC 1950 zlib via native DecompressionStream) ---
  async function inflateBase64(b64) {
    const binStr = atob(b64);
    const bytes = new Uint8Array(binStr.length);
    for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
    if (typeof DecompressionStream !== "undefined") {
      const ds = new DecompressionStream("deflate");
      const writer = ds.writable.getWriter();
      writer.write(bytes);
      writer.close();
      const buf = await new Response(ds.readable).arrayBuffer();
      return new Uint8Array(buf);
    }
    throw new Error("Browser does not support DecompressionStream('deflate').");
  }

  function sliceView(raw, off, dtype) {
    const [start, len] = off;
    const sub = raw.buffer.slice(raw.byteOffset + start, raw.byteOffset + start + len);
    if (dtype === "u16") return new Uint16Array(sub);
    if (dtype === "u32") return new Uint32Array(sub);
    return new Uint8Array(sub);
  }

  function dequantize(qArr, vmin, vmax, dim) {
    const n = qArr.length / dim;
    const out = new Float32Array(qArr.length);
    const span = vmin.map((mn, d) => (vmax[d] - mn) || 1.0);
    const inv = 1.0 / 65535.0;
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < dim; d++) {
        out[i * dim + d] = vmin[d] + qArr[i * dim + d] * inv * span[d];
      }
    }
    return out;
  }

  function decodeDeltaCoords(qArr, vmin, vmax, dim) {
    const n = qArr.length / dim;
    const out = new Float32Array(qArr.length);
    const inv = 1.0 / 65535.0;
    for (let d = 0; d < dim; d++) {
      const mn = vmin[d], sp = (vmax[d] - mn) || 1.0;
      let acc = 0;
      const base = d * n;
      for (let i = 0; i < n; i++) {
        acc = (acc + qArr[base + i]) & 0xFFFF;
        out[i * dim + d] = mn + acc * inv * sp;
      }
    }
    return out;
  }

  function decodeDeltaFaces(qArr, idxType) {
    const isU32 = idxType === "u32";
    const nf = qArr.length / 3;
    const out = isU32 ? new Uint32Array(qArr.length) : new Uint16Array(qArr.length);
    let f0 = 0;
    for (let i = 0; i < nf; i++) {
      f0 = isU32 ? ((f0 + qArr[i]) >>> 0) : ((f0 + qArr[i]) & 0xFFFF);
      out[i * 3] = f0;
      out[i * 3 + 1] = isU32 ? ((f0 + qArr[nf + i]) >>> 0) : ((f0 + qArr[nf + i]) & 0xFFFF);
      out[i * 3 + 2] = isU32 ? ((f0 + qArr[2 * nf + i]) >>> 0) : ((f0 + qArr[2 * nf + i]) & 0xFFFF);
    }
    return out;
  }

  // --- Canonical Colormaps (exact match to AutoFlatten Interactive Studio, Matplotlib RdBu_r, & SVG histograms) ---
  const RDBU_R_STOPS = [
    [5, 48, 97],     // #053061
    [33, 102, 172],  // #2166ac
    [67, 147, 195],  // #4393c3
    [146, 197, 222], // #92c5de
    [209, 229, 240], // #d1e5f0
    [247, 247, 247], // #f7f7f7
    [253, 219, 199], // #fddbc7
    [244, 165, 130], // #f4a582
    [214, 96, 77],   // #d6604d
    [178, 24, 43],   // #b2182b
    [103, 0, 31],    // #67001f
  ];
  const VIRIDIS_STOPS = [
    [68, 1, 84],     // #440154
    [59, 82, 139],   // #3b528b
    [33, 145, 140],  // #21918c
    [94, 201, 98],   // #5ec962
    [253, 231, 37],  // #fde725
  ];

  function interpStops(t, stops) {
    t = Math.max(0, Math.min(1, t));
    const x = t * (stops.length - 1);
    const idx = Math.min(stops.length - 2, Math.floor(x));
    const u = x - idx;
    const a = stops[idx], b = stops[idx + 1];
    return [
      (a[0] + (b[0] - a[0]) * u) / 255,
      (a[1] + (b[1] - a[1]) * u) / 255,
      (a[2] + (b[2] - a[2]) * u) / 255,
    ];
  }
  function cmapRdBu(t) { return interpStops(t, RDBU_R_STOPS); }
  function cmapViridis(t) { return interpStops(t, VIRIDIS_STOPS); }
  function cmapCurv(t) {
    // Exact Interactive Studio sigmoid ramp: gyrus (#c7cdd6: 199,205,214) -> sulcus (#4d535e: 77,83,94)
    const c = Math.max(0, Math.min(1, t)) - 0.5;
    const s = 1.0 / (1.0 + Math.exp(-Math.max(-20, Math.min(20, c * 12.0))));
    return [(199 + (77 - 199) * s) / 255, (205 + (83 - 205) * s) / 255, (214 + (94 - 214) * s) / 255];
  }

  function cssGradient(layer) {
    if (layer === "sdist" || layer === "area") {
      return "linear-gradient(90deg, #053061 0%, #2166ac 10%, #4393c3 20%, #92c5de 30%, #d1e5f0 40%, #f7f7f7 50%, #fddbc7 60%, #f4a582 70%, #d6604d 80%, #b2182b 90%, #67001f 100%)";
    }
    if (layer === "adist" || layer === "ang") {
      return "linear-gradient(90deg, #440154 0%, #3b528b 25%, #21918c 50%, #5ec962 75%, #fde725 100%)";
    }
    return "linear-gradient(90deg, #c7cdd6 0%, #4d535e 100%)";
  }

  function compileShader(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function createProgram(gl, vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl, gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl, gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  }

  function computeNormals(verts, faces) {
    const nrm = new Float32Array(verts.length);
    for (let i = 0; i < faces.length; i += 3) {
      const i0 = faces[i] * 3, i1 = faces[i + 1] * 3, i2 = faces[i + 2] * 3;
      const ax = verts[i1] - verts[i0], ay = verts[i1 + 1] - verts[i0 + 1], az = verts[i1 + 2] - verts[i0 + 2];
      const bx = verts[i2] - verts[i0], by = verts[i2 + 1] - verts[i0 + 1], bz = verts[i2 + 2] - verts[i0 + 2];
      const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
      nrm[i0] += nx; nrm[i0 + 1] += ny; nrm[i0 + 2] += nz;
      nrm[i1] += nx; nrm[i1 + 1] += ny; nrm[i1 + 2] += nz;
      nrm[i2] += nx; nrm[i2 + 1] += ny; nrm[i2 + 2] += nz;
    }
    for (let i = 0; i < nrm.length; i += 3) {
      const l = Math.hypot(nrm[i], nrm[i + 1], nrm[i + 2]) || 1.0;
      nrm[i] /= l; nrm[i + 1] /= l; nrm[i + 2] /= l;
    }
    return nrm;
  }

  // --- Interactive 3D Viewer ---
  async function init3DViewer(panelEl, hemi, meshMeta) {
    const stage = panelEl.querySelector('[data-role="stage-3d"]');
    const canvas = panelEl.querySelector('[data-role="canvas-3d"]');
    const hud = panelEl.querySelector('[data-role="hud-3d"]');
    const infoEl = panelEl.querySelector('[data-role="mesh3d-info"]');
    const cutsToggle = panelEl.querySelector('[data-role="toggle-cuts"]');
    const presetWrap = panelEl.querySelector('[data-role="cam-presets"]');
    if (!stage || !canvas || !meshMeta) return null;

    if (infoEl) infoEl.textContent = `${meshMeta.n_verts.toLocaleString()}v · ${meshMeta.n_faces.toLocaleString()}f`;

    const raw = await inflateBase64(meshMeta.blob);
    const vQ = sliceView(raw, meshMeta.offsets.v, "u16");
    const vertsRaw = decodeDeltaCoords(vQ, meshMeta.vmin, meshMeta.vmax, 3);
    const facesQ = sliceView(raw, meshMeta.offsets.f, meshMeta.idx_type);
    const faces = decodeDeltaFaces(facesQ, meshMeta.idx_type);
    const curvU8 = sliceView(raw, meshMeta.offsets.curv, "u8");
    const cutU8 = sliceView(raw, meshMeta.offsets.cut, "u8");
    const bndQ = meshMeta.offsets.bnd[1] > 0 ? sliceView(raw, meshMeta.offsets.bnd, "u16") : new Uint16Array(0);
    const bndRaw = bndQ.length ? dequantize(bndQ, meshMeta.bmin, meshMeta.bmax, 3) : new Float32Array(0);

    const center = [
      0.5 * (meshMeta.vmin[0] + meshMeta.vmax[0]),
      0.5 * (meshMeta.vmin[1] + meshMeta.vmax[1]),
      0.5 * (meshMeta.vmin[2] + meshMeta.vmax[2]),
    ];
    const verts = new Float32Array(vertsRaw.length);
    let maxR = 1e-3;
    for (let i = 0; i < vertsRaw.length; i += 3) {
      const x = vertsRaw[i] - center[0];
      const y = vertsRaw[i + 1] - center[1];
      const z = vertsRaw[i + 2] - center[2];
      verts[i] = x; verts[i + 1] = y; verts[i + 2] = z;
      const r = Math.hypot(x, y, z);
      if (r > maxR) maxR = r;
    }
    const bndVerts = new Float32Array(bndRaw.length);
    for (let i = 0; i < bndRaw.length; i += 3) {
      bndVerts[i] = bndRaw[i] - center[0];
      bndVerts[i + 1] = bndRaw[i + 1] - center[1];
      bndVerts[i + 2] = bndRaw[i + 2] - center[2];
    }

    const normals = computeNormals(verts, faces);

    const colorsWithCuts = new Float32Array(meshMeta.n_verts * 3);
    const colorsNoCuts = new Float32Array(meshMeta.n_verts * 3);
    for (let i = 0; i < meshMeta.n_verts; i++) {
      const c = cmapCurv(curvU8[i] / 255);
      colorsNoCuts[i * 3] = c[0]; colorsNoCuts[i * 3 + 1] = c[1]; colorsNoCuts[i * 3 + 2] = c[2];
      if (cutU8[i]) {
        colorsWithCuts[i * 3] = 0.88; colorsWithCuts[i * 3 + 1] = 0.16; colorsWithCuts[i * 3 + 2] = 0.18;
      } else {
        colorsWithCuts[i * 3] = c[0]; colorsWithCuts[i * 3 + 1] = c[1]; colorsWithCuts[i * 3 + 2] = c[2];
      }
    }

    const defaultYaw = hemi === "lh" ? 0.0 : Math.PI;
    const state = { yaw: defaultYaw, pitch: 0.0, zoom: 1.0, showCuts: true, pin3d: null };

    function getBasis() {
      const cp = Math.cos(state.pitch), sp = Math.sin(state.pitch);
      const cy = Math.cos(state.yaw), sy = Math.sin(state.yaw);
      const ex = cp * cy, ey = cp * sy, ez = sp;
      const fx = -ex, fy = -ey, fz = -ez;
      const sl = Math.hypot(fy, -fx) || 1.0;
      const sx = fy / sl, sy2 = -fx / sl, sz = 0.0;
      const ux = sy2 * fz - sz * fy;
      const uy = sz * fx - sx * fz;
      const uz = sx * fy - sy2 * fx;
      return { s: [sx, sy2, sz], u: [ux, uy, uz], f: [fx, fy, fz] };
    }

    const gl = canvas.getContext("webgl", { antialias: true, alpha: true, preserveDrawingBuffer: true });
    let glCtx = null;
    if (gl) {
      const useU32 = meshMeta.idx_type === "u32";
      if (!useU32 || gl.getExtension("OES_element_index_uint")) {
        const vs = `
          attribute vec3 aPos;
          attribute vec3 aNorm;
          attribute vec3 aCol;
          uniform vec3 uRight, uUp, uFwd;
          uniform float uScale, uAspect, uBoundR;
          varying vec3 vCol;
          varying vec3 vNormView;
          void main() {
            float vx = dot(aPos, uRight);
            float vy = dot(aPos, uUp);
            float vz = dot(aPos, uFwd);
            gl_Position = vec4(vx / (uScale * uAspect), vy / uScale, vz / (2.2 * uBoundR), 1.0);
            vCol = aCol;
            vNormView = normalize(vec3(dot(aNorm, uRight), dot(aNorm, uUp), -dot(aNorm, uFwd)));
          }
        `;
        const fs = `
          precision mediump float;
          varying vec3 vCol;
          varying vec3 vNormView;
          void main() {
            vec3 n = normalize(vNormView);
            if (!gl_FrontFacing) n = -n;
            vec3 l1 = normalize(vec3(0.32, 0.52, 0.79));
            vec3 l2 = normalize(vec3(-0.5, -0.25, 0.45));
            float d1 = max(dot(n, l1), 0.0);
            float d2 = max(dot(n, l2), 0.0);
            float spec = pow(max(dot(reflect(-l1, n), vec3(0.0, 0.0, 1.0)), 0.0), 22.0) * 0.14;
            float lit = 0.34 + 0.58 * d1 + 0.16 * d2;
            gl_FragColor = vec4(clamp(vCol * lit + vec3(spec), 0.0, 1.0), 1.0);
          }
        `;
        const lineVs = `
          attribute vec3 aPos;
          uniform vec3 uRight, uUp, uFwd;
          uniform float uScale, uAspect, uBoundR;
          void main() {
            float vx = dot(aPos, uRight);
            float vy = dot(aPos, uUp);
            float vz = dot(aPos, uFwd);
            gl_Position = vec4(vx / (uScale * uAspect), vy / uScale, (vz - 0.004 * uBoundR) / (2.2 * uBoundR), 1.0);
          }
        `;
        const lineFs = `precision mediump float; void main() { gl_FragColor = vec4(0.98, 0.25, 0.25, 1.0); }`;
        const prog = createProgram(gl, vs, fs);
        const lineProg = createProgram(gl, lineVs, lineFs);

        const posBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);

        const nrmBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, nrmBuf);
        gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);

        const colCutBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, colCutBuf);
        gl.bufferData(gl.ARRAY_BUFFER, colorsWithCuts, gl.STATIC_DRAW);

        const colNoCutBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, colNoCutBuf);
        gl.bufferData(gl.ARRAY_BUFFER, colorsNoCuts, gl.STATIC_DRAW);

        const idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);

        const bndBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, bndBuf);
        gl.bufferData(gl.ARRAY_BUFFER, bndVerts, gl.STATIC_DRAW);

        glCtx = {
          prog, lineProg, posBuf, nrmBuf, colCutBuf, colNoCutBuf, idxBuf, bndBuf,
          idxEnum: useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
          loc: {
            aPos: gl.getAttribLocation(prog, "aPos"),
            aNorm: gl.getAttribLocation(prog, "aNorm"),
            aCol: gl.getAttribLocation(prog, "aCol"),
            uRight: gl.getUniformLocation(prog, "uRight"),
            uUp: gl.getUniformLocation(prog, "uUp"),
            uFwd: gl.getUniformLocation(prog, "uFwd"),
            uScale: gl.getUniformLocation(prog, "uScale"),
            uAspect: gl.getUniformLocation(prog, "uAspect"),
            uBoundR: gl.getUniformLocation(prog, "uBoundR"),
          },
          lLoc: {
            aPos: gl.getAttribLocation(lineProg, "aPos"),
            uRight: gl.getUniformLocation(lineProg, "uRight"),
            uUp: gl.getUniformLocation(lineProg, "uUp"),
            uFwd: gl.getUniformLocation(lineProg, "uFwd"),
            uScale: gl.getUniformLocation(lineProg, "uScale"),
            uAspect: gl.getUniformLocation(lineProg, "uAspect"),
            uBoundR: gl.getUniformLocation(lineProg, "uBoundR"),
          }
        };
      }
    }

    function drawHud(w, h, dpr, basis, scale, aspect) {
      const ctx = hud.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      if (!state.pin3d) return;
      const px = state.pin3d[0] - center[0];
      const py = state.pin3d[1] - center[1];
      const pz = state.pin3d[2] - center[2];
      const vx = px * basis.s[0] + py * basis.s[1] + pz * basis.s[2];
      const vy = px * basis.u[0] + py * basis.u[1] + pz * basis.u[2];
      const vz = px * basis.f[0] + py * basis.f[1] + pz * basis.f[2];
      const sx = (0.5 + 0.5 * (vx / (scale * aspect))) * w;
      const sy = (0.5 - 0.5 * (vy / scale)) * h;
      const back = vz > 0.1 * maxR;
      ctx.save();
      ctx.globalAlpha = back ? 0.45 : 1.0;
      ctx.beginPath();
      ctx.arc(sx, sy, 8, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(34, 211, 238, 0.28)";
      ctx.fill();
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = "#22d3ee";
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx, sy, 2.8, 0, Math.PI * 2);
      ctx.fillStyle = "#ffffff";
      ctx.fill();
      if (back) {
        ctx.font = "10px monospace";
        ctx.fillStyle = "#94a3b8";
        ctx.fillText("(far side)", sx + 11, sy + 4);
      }
      ctx.restore();
    }

    function renderFallback2D(w, h, dpr, basis, scale, aspect) {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const colArr = state.showCuts ? colorsWithCuts : colorsNoCuts;
      const tris = [];
      for (let i = 0; i < faces.length; i += 3) {
        const i0 = faces[i], i1 = faces[i + 1], i2 = faces[i + 2];
        const z0 = verts[i0 * 3] * basis.f[0] + verts[i0 * 3 + 1] * basis.f[1] + verts[i0 * 3 + 2] * basis.f[2];
        const z1 = verts[i1 * 3] * basis.f[0] + verts[i1 * 3 + 1] * basis.f[1] + verts[i1 * 3 + 2] * basis.f[2];
        const z2 = verts[i2 * 3] * basis.f[0] + verts[i2 * 3 + 1] * basis.f[1] + verts[i2 * 3 + 2] * basis.f[2];
        const nz = -(
          (normals[i0 * 3] + normals[i1 * 3] + normals[i2 * 3]) * basis.f[0] +
          (normals[i0 * 3 + 1] + normals[i1 * 3 + 1] + normals[i2 * 3 + 1]) * basis.f[1] +
          (normals[i0 * 3 + 2] + normals[i1 * 3 + 2] + normals[i2 * 3 + 2]) * basis.f[2]
        );
        if (nz < -0.15) continue;
        tris.push([i0, i1, i2, (z0 + z1 + z2) / 3, Math.max(0.35, Math.min(1.0, 0.4 + 0.22 * nz))]);
      }
      tris.sort((a, b) => b[3] - a[3]);
      for (let k = 0; k < tris.length; k++) {
        const [i0, i1, i2, , lit] = tris[k];
        const p = (idx) => {
          const x = verts[idx * 3], y = verts[idx * 3 + 1], z = verts[idx * 3 + 2];
          const vx = x * basis.s[0] + y * basis.s[1] + z * basis.s[2];
          const vy = x * basis.u[0] + y * basis.u[1] + z * basis.u[2];
          return [(0.5 + 0.5 * (vx / (scale * aspect))) * w, (0.5 - 0.5 * (vy / scale)) * h];
        };
        const p0 = p(i0), p1 = p(i1), p2 = p(i2);
        ctx.fillStyle = `rgb(${Math.round(colArr[i0 * 3] * lit * 255)},${Math.round(colArr[i0 * 3 + 1] * lit * 255)},${Math.round(colArr[i0 * 3 + 2] * lit * 255)})`;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
        ctx.closePath(); ctx.fill();
      }
    }

    function render() {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.round(rect.width * dpr);
      const ch = Math.round(rect.height * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw; canvas.height = ch;
        hud.width = cw; hud.height = ch;
      }
      const aspect = rect.width / rect.height;
      const scale = (maxR * 1.15) / state.zoom;
      const basis = getBasis();

      if (gl && glCtx) {
        gl.viewport(0, 0, cw, ch);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST);
        gl.depthFunc(gl.LESS);

        gl.useProgram(glCtx.prog);
        gl.uniform3fv(glCtx.loc.uRight, basis.s);
        gl.uniform3fv(glCtx.loc.uUp, basis.u);
        gl.uniform3fv(glCtx.loc.uFwd, basis.f);
        gl.uniform1f(glCtx.loc.uScale, scale);
        gl.uniform1f(glCtx.loc.uAspect, aspect);
        gl.uniform1f(glCtx.loc.uBoundR, maxR);

        gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.posBuf);
        gl.enableVertexAttribArray(glCtx.loc.aPos);
        gl.vertexAttribPointer(glCtx.loc.aPos, 3, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.nrmBuf);
        gl.enableVertexAttribArray(glCtx.loc.aNorm);
        gl.vertexAttribPointer(glCtx.loc.aNorm, 3, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, state.showCuts ? glCtx.colCutBuf : glCtx.colNoCutBuf);
        gl.enableVertexAttribArray(glCtx.loc.aCol);
        gl.vertexAttribPointer(glCtx.loc.aCol, 3, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glCtx.idxBuf);
        gl.drawElements(gl.TRIANGLES, faces.length, glCtx.idxEnum, 0);

        if (state.showCuts && bndVerts.length > 0 && meshMeta.loop_lengths.length > 0) {
          gl.useProgram(glCtx.lineProg);
          gl.uniform3fv(glCtx.lLoc.uRight, basis.s);
          gl.uniform3fv(glCtx.lLoc.uUp, basis.u);
          gl.uniform3fv(glCtx.lLoc.uFwd, basis.f);
          gl.uniform1f(glCtx.lLoc.uScale, scale);
          gl.uniform1f(glCtx.lLoc.uAspect, aspect);
          gl.uniform1f(glCtx.lLoc.uBoundR, maxR);
          gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.bndBuf);
          gl.enableVertexAttribArray(glCtx.lLoc.aPos);
          gl.vertexAttribPointer(glCtx.lLoc.aPos, 3, gl.FLOAT, false, 0, 0);
          let off = 0;
          for (const len of meshMeta.loop_lengths) {
            if (len >= 2) gl.drawArrays(gl.LINE_LOOP, off, len);
            off += len;
          }
        }
      } else {
        renderFallback2D(rect.width, rect.height, dpr, basis, scale, aspect);
      }
      drawHud(rect.width, rect.height, dpr, basis, scale, aspect);
    }

    const isOverlayTarget = (el) =>
      !!(el && el.closest("button, label, input, select, .pane-overlay-bl, .pane-overlay-tr, .pane-overlay-tl, .pane-overlay-br"));

    stage.querySelectorAll(".pane-overlay-bl, .pane-overlay-tr").forEach((ov) => {
      ov.addEventListener("pointerdown", (e) => e.stopPropagation());
      ov.addEventListener("dblclick", (e) => e.stopPropagation());
    });

    let dragging = false, lx = 0, ly = 0;
    stage.addEventListener("pointerdown", (e) => {
      if (isOverlayTarget(e.target)) return;
      dragging = true; lx = e.clientX; ly = e.clientY;
      stage.setPointerCapture(e.pointerId);
    });
    stage.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      state.yaw -= (e.clientX - lx) * 0.008;
      state.pitch = Math.max(-1.53, Math.min(1.53, state.pitch + (e.clientY - ly) * 0.008));
      lx = e.clientX; ly = e.clientY;
      if (presetWrap) presetWrap.querySelectorAll(".cam-btn").forEach((b) => b.classList.remove("active"));
      requestAnimationFrame(render);
    });
    stage.addEventListener("pointerup", () => { dragging = false; });
    stage.addEventListener("wheel", (e) => {
      if (isOverlayTarget(e.target)) return;
      e.preventDefault();
      state.zoom = Math.max(0.45, Math.min(6.0, state.zoom * (e.deltaY > 0 ? 0.9 : 1.11)));
      requestAnimationFrame(render);
    }, { passive: false });
    stage.addEventListener("dblclick", (e) => {
      if (isOverlayTarget(e.target)) return;
      state.yaw = defaultYaw; state.pitch = 0.0; state.zoom = 1.0;
      if (presetWrap) {
        presetWrap.querySelectorAll(".cam-btn").forEach((b) =>
          b.classList.toggle("active", b.dataset.view === "medial")
        );
      }
      requestAnimationFrame(render);
    });

    if (cutsToggle) {
      cutsToggle.addEventListener("change", () => {
        state.showCuts = cutsToggle.checked;
        requestAnimationFrame(render);
      });
    }

    if (presetWrap) {
      const views = {
        medial: [hemi === "lh" ? 0.0 : Math.PI, 0.0],
        lateral: [hemi === "lh" ? Math.PI : 0.0, 0.0],
        ventral: [hemi === "lh" ? 0.0 : Math.PI, -1.52],
        dorsal: [hemi === "lh" ? 0.0 : Math.PI, 1.52],
        frontal: [Math.PI / 2, 0.0],
        occipital: [-Math.PI / 2, 0.0],
      };
      presetWrap.addEventListener("click", (e) => {
        const btn = e.target.closest("button[data-view]");
        if (!btn) return;
        const v = views[btn.dataset.view];
        if (!v) return;
        state.yaw = v[0]; state.pitch = v[1]; state.zoom = 1.0;
        presetWrap.querySelectorAll(".cam-btn").forEach((b) => b.classList.toggle("active", b === btn));
        requestAnimationFrame(render);
      });
    }

    render();
    return { render, setPin3D(pt) { state.pin3d = pt; requestAnimationFrame(render); } };
  }

  // --- Interactive 2D Flatmap Viewer ---
  async function init2DViewer(panelEl, meshMeta, viewer3d) {
    const stage = panelEl.querySelector('[data-role="stage-2d"]');
    const canvas = panelEl.querySelector('[data-role="canvas-2d"]');
    const hud = panelEl.querySelector('[data-role="hud-2d"]');
    const infoEl = panelEl.querySelector('[data-role="mesh2d-info"]');
    const layerSel = panelEl.querySelector('[data-role="layer-select"]');
    const shadeToggle = panelEl.querySelector('[data-role="toggle-shade"]');
    const bndToggle = panelEl.querySelector('[data-role="toggle-bnd"]');
    const flipsToggle = panelEl.querySelector('[data-role="toggle-flips"]');
    const resetBtn = panelEl.querySelector('[data-action="reset-2d"]');
    const focusFlipBtn = panelEl.querySelector('[data-action="focus-flip"]');
    const cbMin = panelEl.querySelector('[data-role="cb-min"]');
    const cbMax = panelEl.querySelector('[data-role="cb-max"]');
    const cbBar = panelEl.querySelector('[data-role="cb-bar"]');
    const inspector = panelEl.querySelector('[data-role="inspector"]');
    if (!stage || !canvas || !meshMeta) return null;

    if (infoEl) infoEl.textContent = `${meshMeta.n_verts.toLocaleString()}v · ${meshMeta.n_faces.toLocaleString()}f`;

    const raw = await inflateBase64(meshMeta.blob);
    const uvQ = sliceView(raw, meshMeta.offsets.uv, "u16");
    const uv = decodeDeltaCoords(uvQ, meshMeta.uv_min, meshMeta.uv_max, 2);
    const facesQ = sliceView(raw, meshMeta.offsets.f, meshMeta.idx_type);
    const faces = decodeDeltaFaces(facesQ, meshMeta.idx_type);
    const layers = {
      curv: sliceView(raw, meshMeta.offsets.curv, "u8"),
      sdist: sliceView(raw, meshMeta.offsets.sdist, "u8"),
      adist: sliceView(raw, meshMeta.offsets.adist, "u8"),
      area: sliceView(raw, meshMeta.offsets.area, "u8"),
      ang: sliceView(raw, meshMeta.offsets.ang, "u8"),
    };
    const link3dU8 = meshMeta.offsets.link3d[1] > 0 ? sliceView(raw, meshMeta.offsets.link3d, "u8") : null;
    const bndQ = meshMeta.offsets.bnd[1] > 0 ? sliceView(raw, meshMeta.offsets.bnd, "u16") : new Uint16Array(0);
    const bndPts = bndQ.length ? dequantize(bndQ, meshMeta.bnd_min, meshMeta.bnd_max, 2) : new Float32Array(0);

    const cx0 = 0.5 * (meshMeta.uv_min[0] + meshMeta.uv_max[0]);
    const cy0 = 0.5 * (meshMeta.uv_min[1] + meshMeta.uv_max[1]);
    const halfW = Math.max(1e-3, 0.5 * (meshMeta.uv_max[0] - meshMeta.uv_min[0]));
    const halfH = Math.max(1e-3, 0.5 * (meshMeta.uv_max[1] - meshMeta.uv_min[1]));

    const G = 48;
    const grid = Array.from({ length: G * G }, () => []);
    const spanX = (meshMeta.uv_max[0] - meshMeta.uv_min[0]) || 1.0;
    const spanY = (meshMeta.uv_max[1] - meshMeta.uv_min[1]) || 1.0;
    for (let i = 0; i < meshMeta.n_verts; i++) {
      const gx = Math.min(G - 1, Math.max(0, Math.floor(((uv[i * 2] - meshMeta.uv_min[0]) / spanX) * G)));
      const gy = Math.min(G - 1, Math.max(0, Math.floor(((uv[i * 2 + 1] - meshMeta.uv_min[1]) / spanY) * G)));
      grid[gy * G + gx].push(i);
    }

    function nearestVertex(wx, wy) {
      const gx = Math.min(G - 1, Math.max(0, Math.floor(((wx - meshMeta.uv_min[0]) / spanX) * G)));
      const gy = Math.min(G - 1, Math.max(0, Math.floor(((wy - meshMeta.uv_min[1]) / spanY) * G)));
      let best = -1, bestD2 = Infinity;
      for (let dy = -1; dy <= 1; dy++) {
        for (let dx = -1; dx <= 1; dx++) {
          const nx = gx + dx, ny = gy + dy;
          if (nx < 0 || ny < 0 || nx >= G || ny >= G) continue;
          const cell = grid[ny * G + nx];
          for (let k = 0; k < cell.length; k++) {
            const vi = cell[k];
            const d2 = (uv[vi * 2] - wx) ** 2 + (uv[vi * 2 + 1] - wy) ** 2;
            if (d2 < bestD2) { bestD2 = d2; best = vi; }
          }
        }
      }
      const thresh = (Math.max(spanX, spanY) * 0.04) ** 2;
      return bestD2 <= thresh ? best : -1;
    }

    const state = {
      cx: cx0, cy: cy0, zoom: 1.0, layer: "sdist", sulcalShade: false,
      showBnd: true, showFlips: true, pinnedVert: -1, hoverVert: -1, flipFocusIdx: 0,
    };

    const colors = new Float32Array(meshMeta.n_verts * 3);
    function rebuildColors() {
      const arr = layers[state.layer] || layers.sdist;
      const curv = layers.curv;
      for (let i = 0; i < meshMeta.n_verts; i++) {
        const t = arr[i] / 255;
        let rgb;
        if (state.layer === "curv") rgb = cmapCurv(t);
        else if (state.layer === "sdist" || state.layer === "area") rgb = cmapRdBu(t);
        else rgb = cmapViridis(t);
        if (state.sulcalShade && state.layer !== "curv") {
          const shade = curv[i] > 128 ? 0.84 : 1.04;
          rgb = [Math.min(1, rgb[0] * shade), Math.min(1, rgb[1] * shade), Math.min(1, rgb[2] * shade)];
        }
        colors[i * 3] = rgb[0]; colors[i * 3 + 1] = rgb[1]; colors[i * 3 + 2] = rgb[2];
      }
      if (cbBar && cbMin && cbMax) {
        cbBar.style.background = cssGradient(state.layer);
        const rng = meshMeta.ranges[state.layer] || [0, 1];
        const unit = state.layer === "sdist" || state.layer === "adist" ? "%" : (state.layer === "ang" ? "°" : "");
        if (state.layer === "curv") {
          cbMin.textContent = "Gyrus"; cbMax.textContent = "Sulcus";
        } else {
          cbMin.textContent = `${rng[0].toFixed(1)}${unit}`;
          cbMax.textContent = `${rng[1] >= 0 && (state.layer === "sdist" || state.layer === "area") ? "+" : ""}${rng[1].toFixed(1)}${unit}`;
        }
      }
    }

    const gl = canvas.getContext("webgl", { antialias: true, alpha: true, preserveDrawingBuffer: true });
    let glCtx = null;
    if (gl) {
      const useU32 = meshMeta.idx_type === "u32";
      if (!useU32 || gl.getExtension("OES_element_index_uint")) {
        const vs = `
          attribute vec2 aPos;
          attribute vec3 aCol;
          uniform vec2 uCenter;
          uniform vec2 uHalf;
          varying vec3 vCol;
          void main() {
            vec2 p = (aPos - uCenter) / uHalf;
            gl_Position = vec4(p, 0.0, 1.0);
            vCol = aCol;
          }
        `;
        const fs = `precision mediump float; varying vec3 vCol; void main() { gl_FragColor = vec4(vCol, 1.0); }`;
        const prog = createProgram(gl, vs, fs);
        const posBuf = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
        gl.bufferData(gl.ARRAY_BUFFER, uv, gl.STATIC_DRAW);
        const colBuf = gl.createBuffer();
        const idxBuf = gl.createBuffer();
        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, faces, gl.STATIC_DRAW);
        glCtx = {
          prog, posBuf, colBuf, idxBuf,
          idxEnum: useU32 ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT,
          loc: {
            aPos: gl.getAttribLocation(prog, "aPos"),
            aCol: gl.getAttribLocation(prog, "aCol"),
            uCenter: gl.getUniformLocation(prog, "uCenter"),
            uHalf: gl.getUniformLocation(prog, "uHalf"),
          }
        };
      }
    }

    function uploadColors() {
      rebuildColors();
      if (gl && glCtx) {
        gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.colBuf);
        gl.bufferData(gl.ARRAY_BUFFER, colors, gl.DYNAMIC_DRAW);
      }
    }

    function getViewHalf(rect) {
      const aspect = rect.width / Math.max(rect.height, 1);
      const baseHalf = Math.max(halfH, halfW / aspect) * 1.15;
      const hy = baseHalf / state.zoom;
      return [hy * aspect, hy];
    }
    function worldToScreen(wx, wy, rect, hx, hy) {
      return [
        (0.5 + 0.5 * (wx - state.cx) / hx) * rect.width,
        (0.5 - 0.5 * (wy - state.cy) / hy) * rect.height,
      ];
    }
    function screenToWorld(sx, sy, rect) {
      const [hx, hy] = getViewHalf(rect);
      return [
        state.cx + ((sx / rect.width) * 2 - 1) * hx,
        state.cy + (1 - (sy / rect.height) * 2) * hy,
      ];
    }

    function drawHud(rect, dpr, hx, hy) {
      const ctx = hud.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      if (state.showBnd && bndPts.length > 0 && meshMeta.bnd_lengths.length > 0) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
        ctx.lineWidth = 1.35;
        let off = 0;
        for (const len of meshMeta.bnd_lengths) {
          if (len < 2) { off += len; continue; }
          ctx.beginPath();
          for (let i = 0; i < len; i++) {
            const [sx, sy] = worldToScreen(bndPts[(off + i) * 2], bndPts[(off + i) * 2 + 1], rect, hx, hy);
            if (i === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
          }
          ctx.closePath();
          ctx.stroke();
          off += len;
        }
      }

      if (state.showFlips && meshMeta.n_flipped_total > 0) {
        if (meshMeta.flip_tris.length > 0) {
          ctx.fillStyle = "rgba(239, 68, 68, 0.85)";
          ctx.strokeStyle = "#7f1d1d";
          ctx.lineWidth = 0.9;
          for (const tri of meshMeta.flip_tris) {
            const p0 = worldToScreen(tri[0], tri[1], rect, hx, hy);
            const p1 = worldToScreen(tri[2], tri[3], rect, hx, hy);
            const p2 = worldToScreen(tri[4], tri[5], rect, hx, hy);
            ctx.beginPath();
            ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
            ctx.closePath(); ctx.fill(); ctx.stroke();
          }
        }
        ctx.fillStyle = "#facc15";
        ctx.strokeStyle = "#dc2626";
        ctx.lineWidth = 1.4;
        for (const c of meshMeta.flip_centroids) {
          const [sx, sy] = worldToScreen(c[0], c[1], rect, hx, hy);
          if (sx < -10 || sy < -10 || sx > rect.width + 10 || sy > rect.height + 10) continue;
          ctx.beginPath();
          ctx.arc(sx, sy, 3.6, 0, Math.PI * 2);
          ctx.fill(); ctx.stroke();
        }
      }

      if (meshMeta.crossings && meshMeta.crossings.length > 0) {
        ctx.strokeStyle = "#ff3df0";
        ctx.lineWidth = 2;
        for (const pt of meshMeta.crossings) {
          const [sx, sy] = worldToScreen(pt[0], pt[1], rect, hx, hy);
          ctx.beginPath();
          ctx.moveTo(sx - 5, sy - 5); ctx.lineTo(sx + 5, sy + 5);
          ctx.moveTo(sx + 5, sy - 5); ctx.lineTo(sx - 5, sy + 5);
          ctx.stroke();
        }
      }

      const activeV = state.pinnedVert >= 0 ? state.pinnedVert : state.hoverVert;
      if (activeV >= 0) {
        const [sx, sy] = worldToScreen(uv[activeV * 2], uv[activeV * 2 + 1], rect, hx, hy);
        ctx.beginPath();
        ctx.arc(sx, sy, 7.5, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(34, 211, 238, 0.25)";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = state.pinnedVert >= 0 ? "#fbbf24" : "#22d3ee";
        ctx.stroke();
      }
    }

    function renderFallback2D(rect, dpr, hx, hy) {
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);
      for (let i = 0; i < faces.length; i += 3) {
        const i0 = faces[i], i1 = faces[i + 1], i2 = faces[i + 2];
        const p0 = worldToScreen(uv[i0 * 2], uv[i0 * 2 + 1], rect, hx, hy);
        const p1 = worldToScreen(uv[i1 * 2], uv[i1 * 2 + 1], rect, hx, hy);
        const p2 = worldToScreen(uv[i2 * 2], uv[i2 * 2 + 1], rect, hx, hy);
        ctx.fillStyle = `rgb(${Math.round(colors[i0 * 3] * 255)},${Math.round(colors[i0 * 3 + 1] * 255)},${Math.round(colors[i0 * 3 + 2] * 255)})`;
        ctx.beginPath();
        ctx.moveTo(p0[0], p0[1]); ctx.lineTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]);
        ctx.closePath(); ctx.fill();
      }
    }

    function render() {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.round(rect.width * dpr);
      const ch = Math.round(rect.height * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw; canvas.height = ch;
        hud.width = cw; hud.height = ch;
      }
      const [hx, hy] = getViewHalf(rect);

      if (gl && glCtx) {
        gl.viewport(0, 0, cw, ch);
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.disable(gl.DEPTH_TEST);
        gl.useProgram(glCtx.prog);
        gl.uniform2f(glCtx.loc.uCenter, state.cx, state.cy);
        gl.uniform2f(glCtx.loc.uHalf, hx, hy);

        gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.posBuf);
        gl.enableVertexAttribArray(glCtx.loc.aPos);
        gl.vertexAttribPointer(glCtx.loc.aPos, 2, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ARRAY_BUFFER, glCtx.colBuf);
        gl.enableVertexAttribArray(glCtx.loc.aCol);
        gl.vertexAttribPointer(glCtx.loc.aCol, 3, gl.FLOAT, false, 0, 0);

        gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, glCtx.idxBuf);
        gl.drawElements(gl.TRIANGLES, faces.length, glCtx.idxEnum, 0);
      } else {
        renderFallback2D(rect, dpr, hx, hy);
      }
      drawHud(rect, dpr, hx, hy);
    }

    function updateInspector(vi, pinned) {
      if (!inspector) return;
      if (vi < 0) {
        inspector.textContent = "Hover or click on the 2D flatmap to inspect distortion and locate the vertex on the 3D surface.";
        if (viewer3d) viewer3d.setPin3D(null);
        return;
      }
      const decode = (key) => {
        const [mn, mx] = meshMeta.ranges[key];
        return mn + (layers[key][vi] / 255) * (mx - mn);
      };
      const sd = decode("sdist"), ad = decode("adist"), ar = decode("area"), ang = decode("ang");
      const ux = uv[vi * 2], uy = uv[vi * 2 + 1];
      const tag = pinned ? "<strong>[Pinned]</strong> " : "";
      inspector.innerHTML =
        `${tag}UV: <strong>(${ux.toFixed(1)}, ${uy.toFixed(1)}) mm</strong> · ` +
        `Signed: <strong>${sd >= 0 ? "+" : ""}${sd.toFixed(1)}%</strong> · ` +
        `Abs: <strong>${ad.toFixed(1)}%</strong> · ` +
        `Area log₂: <strong>${ar >= 0 ? "+" : ""}${ar.toFixed(2)}</strong> · ` +
        `Angle: <strong>${ang.toFixed(1)}°</strong>`;
      if (viewer3d && link3dU8) {
        const lmin = meshMeta.link3d_min, lmax = meshMeta.link3d_max;
        const nv = meshMeta.n_verts;
        const p3 = [
          lmin[0] + (link3dU8[vi] / 255) * (lmax[0] - lmin[0]),
          lmin[1] + (link3dU8[nv + vi] / 255) * (lmax[1] - lmin[1]),
          lmin[2] + (link3dU8[2 * nv + vi] / 255) * (lmax[2] - lmin[2]),
        ];
        viewer3d.setPin3D(p3);
      }
    }

    let dragging = false, moved = false, lx = 0, ly = 0;
    stage.addEventListener("pointerdown", (e) => {
      dragging = true; moved = false; lx = e.clientX; ly = e.clientY;
      stage.setPointerCapture(e.pointerId);
    });
    stage.addEventListener("pointermove", (e) => {
      const rect = stage.getBoundingClientRect();
      if (dragging) {
        const dx = e.clientX - lx, dy = e.clientY - ly;
        if (Math.hypot(dx, dy) > 2) moved = true;
        const [hx, hy] = getViewHalf(rect);
        state.cx -= (dx / rect.width) * 2 * hx;
        state.cy += (dy / rect.height) * 2 * hy;
        lx = e.clientX; ly = e.clientY;
        requestAnimationFrame(render);
        return;
      }
      if (state.pinnedVert >= 0) return;
      const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, rect);
      const vi = nearestVertex(wx, wy);
      if (vi !== state.hoverVert) {
        state.hoverVert = vi;
        updateInspector(vi, false);
        requestAnimationFrame(render);
      }
    });
    stage.addEventListener("pointerup", (e) => {
      if (dragging && !moved) {
        const rect = stage.getBoundingClientRect();
        const [wx, wy] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, rect);
        const vi = nearestVertex(wx, wy);
        if (vi >= 0 && vi === state.pinnedVert) {
          state.pinnedVert = -1;
          updateInspector(-1, false);
        } else {
          state.pinnedVert = vi;
          updateInspector(vi, vi >= 0);
        }
        requestAnimationFrame(render);
      }
      dragging = false;
    });
    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const rect = stage.getBoundingClientRect();
      const [wx0, wy0] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, rect);
      state.zoom = Math.max(0.5, Math.min(25.0, state.zoom * (e.deltaY > 0 ? 0.86 : 1.16)));
      const [wx1, wy1] = screenToWorld(e.clientX - rect.left, e.clientY - rect.top, rect);
      state.cx += (wx0 - wx1);
      state.cy += (wy0 - wy1);
      requestAnimationFrame(render);
    }, { passive: false });
    stage.addEventListener("dblclick", () => {
      state.cx = cx0; state.cy = cy0; state.zoom = 1.0;
      requestAnimationFrame(render);
    });

    if (layerSel) {
      layerSel.addEventListener("change", () => {
        state.layer = layerSel.value; uploadColors(); requestAnimationFrame(render);
      });
    }
    if (shadeToggle) {
      shadeToggle.addEventListener("change", () => {
        state.sulcalShade = shadeToggle.checked; uploadColors(); requestAnimationFrame(render);
      });
    }
    if (bndToggle) {
      bndToggle.addEventListener("change", () => {
        state.showBnd = bndToggle.checked; requestAnimationFrame(render);
      });
    }
    if (flipsToggle) {
      flipsToggle.addEventListener("change", () => {
        state.showFlips = flipsToggle.checked; requestAnimationFrame(render);
      });
    }
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        state.cx = cx0; state.cy = cy0; state.zoom = 1.0; state.pinnedVert = -1;
        updateInspector(-1, false); requestAnimationFrame(render);
      });
    }
    if (focusFlipBtn && meshMeta.flip_centroids.length > 0) {
      focusFlipBtn.addEventListener("click", () => {
        const idx = state.flipFocusIdx % meshMeta.flip_centroids.length;
        state.flipFocusIdx++;
        const c = meshMeta.flip_centroids[idx];
        state.cx = c[0]; state.cy = c[1]; state.zoom = 7.0;
        state.showFlips = true;
        if (flipsToggle) flipsToggle.checked = true;
        if (viewer3d && meshMeta.flip_3d && meshMeta.flip_3d[idx]) viewer3d.setPin3D(meshMeta.flip_3d[idx]);
        if (inspector) {
          inspector.innerHTML = `<strong>Flipped triangle ${idx + 1}/${meshMeta.flip_centroids.length}</strong> at UV (${c[0].toFixed(1)}, ${c[1].toFixed(1)}) mm`;
        }
        requestAnimationFrame(render);
      });
    }

    uploadColors();
    render();
    return { render };
  }

  // --- Bootstrap hemispheres lazily on tab activation ---
  const payloadEl = document.getElementById("af-payload");
  if (!payloadEl) return;
  const hemispheres = JSON.parse(payloadEl.textContent);
  const initialized = new Map();

  async function ensurePanelInit(idx) {
    if (initialized.has(idx)) {
      const entry = initialized.get(idx);
      if (entry.v3d) entry.v3d.render();
      if (entry.v2d) entry.v2d.render();
      return;
    }
    const panel = document.querySelector(`[data-hemi-panel="${idx}"]`);
    const data = hemispheres[idx];
    if (!panel || !data) return;
    const entry = { v3d: null, v2d: null };
    initialized.set(idx, entry);
    try {
      entry.v3d = await init3DViewer(panel, data.hemi, data.mesh_3d);
      if (data.has_flatmap && data.mesh_2d) {
        entry.v2d = await init2DViewer(panel, data.mesh_2d, entry.v3d);
      }
    } catch (err) {
      console.error("AutoFlatten viewer init failed:", err);
    }
  }

  function activateTab(idx) {
    document.querySelectorAll(".hemi-tab").forEach((t) => {
      t.classList.toggle("active", Number(t.dataset.tabIdx) === idx);
    });
    document.querySelectorAll(".hemi-panel").forEach((p) => {
      p.classList.toggle("active", Number(p.dataset.hemiPanel) === idx);
    });
    ensurePanelInit(idx);
  }

  document.querySelectorAll(".hemi-tab").forEach((btn) => {
    btn.addEventListener("click", () => activateTab(Number(btn.dataset.tabIdx)));
  });
  document.querySelectorAll(".overview-row").forEach((row) => {
    row.addEventListener("click", () => activateTab(Number(row.dataset.hemiIdx)));
  });

  window.addEventListener("resize", () => {
    initialized.forEach((entry) => {
      if (entry.v3d) entry.v3d.render();
      if (entry.v2d) entry.v2d.render();
    });
  });

  ensurePanelInit(0);
})();
"""
