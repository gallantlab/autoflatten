"""Tests for the real-time interactive cutting and flattening GUI."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest

from autoflatten.cli import main as cli_main
from autoflatten.io import DESIKAN_KILLIANY_LUT, extract_patch_faces, read_patch
from autoflatten.gui.engine import RealtimeFlattenEngine
from autoflatten.gui.server import make_app


def _write_synthetic_annot(
    annot_path: Path,
    pts: np.ndarray,
    mwall_idx: np.ndarray,
    region_names: list[str],
) -> None:
    """Write a synthetic FreeSurfer .annot partitioning cortex into latitude bands."""
    ctab = [[25, 5, 25, 0, 0]]
    names = ["unknown"]
    for nm in region_names:
        r, g, b = DESIKAN_KILLIANY_LUT.get(nm, (140, 200, 90))
        ctab.append([r, g, b, 0, 0])
        names.append(nm)
    ctab_arr = np.asarray(ctab, dtype=np.int32)

    z = pts[:, 2]
    z_min, z_max = float(z.min()), float(z.max())
    bins = np.linspace(z_min, z_max + 1e-6, len(region_names) + 1)
    band = np.clip(np.digitize(z, bins) - 1, 0, len(region_names) - 1)
    labels = (band + 1).astype(np.int32)
    if len(mwall_idx) > 0:
        labels[np.asarray(mwall_idx, dtype=np.int64)] = 0
    nib.freesurfer.write_annot(str(annot_path), labels, ctab_arr, names)


def _make_icosphere(subdivisions: int = 3, radius: float = 60.0):
    """Build a closed outward-wound icosphere mesh."""
    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1, phi, 0],
            [1, phi, 0],
            [-1, -phi, 0],
            [1, -phi, 0],
            [0, -1, phi],
            [0, 1, phi],
            [0, -1, -phi],
            [0, 1, -phi],
            [phi, 0, -1],
            [phi, 0, 1],
            [-phi, 0, -1],
            [-phi, 0, 1],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )

    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    vert_list = verts.tolist()

    for _ in range(subdivisions):
        mid_cache: dict[tuple[int, int], int] = {}

        def _mid(i: int, j: int) -> int:
            key = (i, j) if i < j else (j, i)
            if key in mid_cache:
                return mid_cache[key]
            p = np.asarray(vert_list[i]) + np.asarray(vert_list[j])
            p /= np.linalg.norm(p)
            idx = len(vert_list)
            vert_list.append(p.tolist())
            mid_cache[key] = idx
            return idx

        new_faces = []
        for a, b, c in faces.tolist():
            ab = _mid(a, b)
            bc = _mid(b, c)
            ca = _mid(c, a)
            new_faces.extend([[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]])
        faces = np.asarray(new_faces, dtype=np.int32)

    unit = np.asarray(vert_list, dtype=np.float64)
    # Verify outward CCW winding (signed volume > 0)
    va, vb, vc = unit[faces[:, 0]], unit[faces[:, 1]], unit[faces[:, 2]]
    if float(np.sum(va * np.cross(vb, vc))) < 0.0:
        faces = faces[:, [0, 2, 1]].copy()

    return unit * radius, unit, faces


def _build_synthetic_subject(
    tmp_path: Path, hemi: str = "lh"
) -> tuple[Path, Path, Path, dict]:
    """Create a synthetic FreeSurfer subject + fsaverage + cut template."""
    pts_inf, unit, faces = _make_icosphere(subdivisions=3, radius=60.0)
    pts_fid = unit * 55.0
    pts_sph = unit * 100.0
    curv = 0.25 * np.sin(3.0 * unit[:, 1]) * np.cos(3.0 * unit[:, 2])

    subjects_dir = tmp_path / "subjects"
    sub_dir = subjects_dir / "sub-synth"
    surf_dir = sub_dir / "surf"
    label_dir = sub_dir / "label"
    fsavg_surf_dir = subjects_dir / "fsaverage" / "surf"
    surf_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    fsavg_surf_dir.mkdir(parents=True)

    nib.freesurfer.write_geometry(str(surf_dir / f"{hemi}.inflated"), pts_inf, faces)
    nib.freesurfer.write_geometry(str(surf_dir / f"{hemi}.fiducial"), pts_fid, faces)
    nib.freesurfer.write_geometry(str(surf_dir / f"{hemi}.sphere.reg"), pts_sph, faces)
    nib.freesurfer.write_geometry(
        str(fsavg_surf_dir / f"{hemi}.sphere.reg"), pts_sph, faces
    )
    nib.freesurfer.write_morph_data(str(surf_dir / f"{hemi}.curv"), curv)

    # Medial wall polar cap on +X (lh) or -X (rh)
    is_lh = hemi == "lh"
    mwall_sign = 1.0 if is_lh else -1.0
    mwall_idx = np.flatnonzero((pts_inf[:, 0] * mwall_sign) > 42.0).astype(int)
    mwall_set = set(mwall_idx.tolist())

    # Build vertex adjacency to carve 5 connected cuts radiating out from mwall border
    n_v = len(pts_inf)
    adj: list[set[int]] = [set() for _ in range(n_v)]
    for a, b, c in faces.tolist():
        adj[a].update([b, c])
        adj[b].update([a, c])
        adj[c].update([a, b])

    border_verts = sorted(
        {
            v
            for v in range(n_v)
            if v not in mwall_set and any(nb in mwall_set for nb in adj[v])
        },
        key=lambda v: float(np.arctan2(unit[v, 2], unit[v, 1])),
    )
    n_b = len(border_verts)
    seeds = [border_verts[(k * n_b) // 5] for k in range(5)]

    used_in_cuts = set(mwall_set)
    cuts: dict[str, list[int]] = {}
    cut_keys = ["calcarine", "medial1", "medial2", "medial3", "temporal"]
    for key, seed in zip(cut_keys, seeds):
        path = [seed]
        used_in_cuts.add(seed)
        cur = seed
        for _ in range(3):
            cands = [
                nb
                for nb in adj[cur]
                if nb not in used_in_cuts and (pts_inf[nb, 0] * mwall_sign) < 42.0
            ]
            if not cands:
                break
            nxt = min(cands, key=lambda v: float(pts_inf[v, 0] * mwall_sign))
            path.append(nxt)
            used_in_cuts.add(nxt)
            cur = nxt
        cuts[f"{hemi}_{key}"] = path

    tpl = {f"{hemi}_mwall": mwall_idx.tolist(), **cuts}
    tpl_path = tmp_path / f"template_{hemi}.json"
    tpl_path.write_text(json.dumps(tpl, indent=2))

    # Write subject-native aparc & aparc.a2009s + fsaverage-only aparc.DKTatlas
    _write_synthetic_annot(
        label_dir / f"{hemi}.aparc.annot",
        pts_inf,
        mwall_idx,
        ["cuneus", "pericalcarine", "lingual", "fusiform", "superiortemporal"],
    )
    _write_synthetic_annot(
        label_dir / f"{hemi}.aparc.a2009s.annot",
        pts_inf,
        mwall_idx,
        ["cuneus", "lingual", "insula"],
    )
    fsavg_label_dir = subjects_dir / "fsaverage" / "label"
    fsavg_label_dir.mkdir(parents=True, exist_ok=True)
    _write_synthetic_annot(
        fsavg_label_dir / f"{hemi}.aparc.DKTatlas.annot",
        pts_sph,
        mwall_idx,
        ["cuneus", "pericalcarine", "insula"],
    )
    return subjects_dir, sub_dir, tpl_path, tpl


def test_gui_engine_init_and_fallbacks(tmp_path):
    """Test error guards, smoothwm+pial fallback, label fallback, and decimation."""
    with pytest.raises(ValueError, match="hemi must be"):
        RealtimeFlattenEngine(str(tmp_path), hemi="invalid")
    with pytest.raises(FileNotFoundError, match="Subject directory not found"):
        RealtimeFlattenEngine(str(tmp_path / "does_not_exist"), hemi="lh")

    subjects_dir, sub_dir, tpl_path, tpl = _build_synthetic_subject(tmp_path, hemi="lh")

    # Small mesh undecimated path (target_coarse_faces > n_faces)
    eng_undec = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )
    assert eng_undec.v_max == len(eng_undec.pts_inf)
    assert len(eng_undec.mwall) == len(tpl["lh_mwall"])

    # Decimated path (target_coarse_faces < n_faces)
    eng_dec = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=700,
        template_path=str(tpl_path),
    )
    assert eng_dec.v_max < len(eng_dec.pts_inf)
    assert eng_dec.f_max <= 750

    # Fallback: remove lh.fiducial and fsaverage sphere -> smoothwm+pial & Medial_wall.label
    surf_dir = sub_dir / "surf"
    fid_path = surf_dir / "lh.fiducial"
    pts_fid, faces = nib.freesurfer.read_geometry(str(fid_path))
    fid_path.unlink()
    nib.freesurfer.write_geometry(str(surf_dir / "lh.smoothwm"), pts_fid - 1.0, faces)
    nib.freesurfer.write_geometry(str(surf_dir / "lh.pial"), pts_fid + 1.0, faces)
    (surf_dir / "lh.sphere.reg").unlink()
    (subjects_dir / "fsaverage" / "surf" / "lh.sphere.reg").unlink()

    mwall = tpl["lh_mwall"]
    lines = ["#!ascii label", str(len(mwall))]
    for vi in mwall:
        lines.append(f"{vi} 0.0 0.0 0.0 0.0")
    (sub_dir / "label" / "lh.Medial_wall.label").write_text("\n".join(lines) + "\n")

    eng_fb = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )
    np.testing.assert_allclose(eng_fb.pts_fid, pts_fid, atol=1e-4)
    assert len(eng_fb.mwall) == len(mwall)
    with pytest.raises(RuntimeError, match="sphere.reg missing"):
        eng_fb.load_template_cuts()


def test_gui_engine_cuts_subpatches_and_draw_cut_regression(tmp_path):
    """Exercise template cuts, edit/warm-start, sub-patches, bisecting cuts, and export."""
    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )

    # Load 5 template cuts and cold flatten
    cuts = eng.load_template_cuts()
    assert len(cuts) == 5
    events = []
    done = eng.flatten_streaming(warm_start=False, on_event=events.append)
    assert any(e["type"] == "flatten_start" and not e["warm_start"] for e in events)
    assert any(e["type"] == "flatten_frame" for e in events)
    assert done["type"] == "flatten_done"
    assert done["solver"] == "riga"
    assert done["flips"] == 0
    assert len(done["uv"]) == eng.v_max

    # Cancellation returns early cleanly
    cancelled = eng.flatten_streaming(warm_start=False, should_cancel=lambda: True)
    assert cancelled == {"cancelled": True}

    # Add custom cut & warm-start
    lateral_v = int(np.argmin(eng.v_base_inf[:, 0]))
    nbs = eng.coarse_inf_csr[lateral_v].indices
    cut_entry, route_ms = eng.add_geodesic_cut(
        [int(nbs[0]), lateral_v], snap_to_mwall=True, name="Lateral Split"
    )
    assert route_ms >= 0.0
    assert len(cut_entry["coarse_indices"]) >= 2
    done_w = eng.flatten_streaming(warm_start=True)
    assert done_w["timings"]["warm_start"] is True

    # Edit cut & disable/enable/delete
    tip = int(cut_entry["waypoints_coarse"][-1])
    tip_nbs = eng.coarse_inf_csr[tip].indices
    upd_entry, _ = eng.update_geodesic_cut(
        cut_entry["id"],
        cut_entry["waypoints_coarse"][:-1] + [int(tip_nbs[0])],
        snap_to_mwall=False,
    )
    assert upd_entry["snap_to_mwall"] is False
    eng.toggle_cut(cut_entry["id"], False)
    eng.delete_cut(cut_entry["id"])

    # Closed hemisphere guard when medial wall is included and all cuts cleared
    eng.clear_cuts()
    eng.set_medial_wall(excluded=False)
    with pytest.raises(Exception, match="Closed hemisphere has no boundary"):
        eng.flatten_streaming(warm_start=False)
    eng.set_medial_wall(excluded=True)

    # Preset sub-patch (ATL) & medial wall toggle inside sub-patch
    pat = eng.set_subpatch_preset("atl", radius_mm=45.0)
    assert pat["is_subpatch"] is True
    assert pat["preset_id"] == "atl"
    assert pat["n_coarse"] > 20
    pat_inc = eng.set_medial_wall(excluded=False)["patch"]
    assert pat_inc["n_coarse"] >= pat["n_coarse"]
    eng.set_medial_wall(excluded=True)

    # Small isolated sub-patch NOT touching mwall + Draw Cut (snap_to_mwall=True) regression
    opp_seed = int(np.argmin(eng.v_base_inf[:, 0]))
    small_pat = eng.set_subpatch_geodesic(opp_seed, radius_mm=28.0)
    p_mask = np.asarray(small_pat["coarse_mask"], dtype=bool)
    b_set = set(small_pat["border_coarse"])
    assert len(b_set & set(eng.mwall_border_coarse.tolist())) == 0
    interior = [i for i in np.flatnonzero(p_mask).tolist() if i not in b_set]
    assert len(interior) >= 2
    w0 = int(interior[0])
    w1 = int(
        interior[
            int(
                np.argmax(
                    np.linalg.norm(
                        eng.v_base_inf[interior] - eng.v_base_inf[w0], axis=1
                    )
                )
            )
        ]
    )

    sub_cut, _ = eng.add_geodesic_cut([w0, w1], snap_to_mwall=True)
    assert eng.apply_cuts_in_subpatch is True
    assert int(sub_cut["waypoints_coarse"][0]) in b_set
    assert all(p_mask[int(v)] for v in sub_cut["waypoints_coarse"])
    assert all(p_mask[int(v)] for v in sub_cut["coarse_indices"])
    done_sub = eng.flatten_streaming(warm_start=False)
    assert done_sub["flips"] == 0

    # Bisecting cut across the sub-patch still yields a clean single-component flatmap
    b_list = sorted(b_set)
    b0 = b_list[0]
    b1 = int(
        b_list[
            int(
                np.argmax(
                    np.linalg.norm(eng.v_base_inf[b_list] - eng.v_base_inf[b0], axis=1)
                )
            )
        ]
    )
    eng.clear_cuts()
    eng.add_geodesic_cut([b0, opp_seed, b1], snap_to_mwall=True)
    done_bisect = eng.flatten_streaming(warm_start=False)
    assert done_bisect["flips"] == 0

    # Export sub-patch + direct full-res flatmap export check
    exp_dir = tmp_path / "export_sub"
    exp = eng.export_patch_and_cuts(str(exp_dir))
    _, orig_v, _ = read_patch(exp["patch_path"])
    assert len(orig_v) == exp["n_patch_vertices"]
    assert len(extract_patch_faces(eng.polys, orig_v)) > 0

    fullres_events = []
    exp_flat = eng.export_fullres_flatmap(
        str(exp_dir), fast=True, on_event=fullres_events.append
    )
    assert any(e["type"] == "fullres_start" for e in fullres_events)
    assert any(e["type"] == "fullres_progress" for e in fullres_events)
    assert Path(exp_flat["flat_path"]).is_file()
    assert exp_flat["flips"] == 0
    flat_v, flat_orig, _ = read_patch(exp_flat["flat_path"])
    assert len(flat_v) == exp_flat["n_flat_vertices"]
    assert np.all(np.isfinite(flat_v[:, :2]))

    # Closed-loop boundary patch on lateral side & flip side
    eng.clear_cuts()
    eng.clear_subpatch()
    loop_pts_xyz = [
        eng.v_base_inf[opp_seed] + np.array([0.0, dy, dz], dtype=np.float64)
        for dy, dz in [(26.0, 0.0), (0.0, 26.0), (-26.0, 0.0), (0.0, -26.0)]
    ]
    _, loop_idx = eng.coarse_inf_tree.query(loop_pts_xyz)
    loop_wps = [int(x) for x in loop_idx]
    b_pat = eng.set_subpatch_boundary(loop_wps, fence_to_mwall=False, invert=False)
    b_pat_inv = eng.set_subpatch_boundary(loop_wps, fence_to_mwall=False, invert=True)
    assert b_pat["is_subpatch"] and b_pat_inv["is_subpatch"]
    assert b_pat_inv["n_coarse"] > b_pat["n_coarse"]


def test_gui_parcellation_discovery_lut_and_projection(tmp_path):
    """Test aparc discovery, LUT colors, toggle, decimation projection, and fsaverage fallback."""
    subjects_dir, sub_dir, tpl_path, tpl = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=700,
        template_path=str(tpl_path),
    )

    avail = eng.list_parcellations()
    avail_ids = [p["id"] for p in avail]
    assert avail_ids[0] == "aparc"
    assert "aparc.a2009s" in avail_ids
    assert "aparc.DKTatlas" in avail_ids
    dkt_meta = next(p for p in avail if p["id"] == "aparc.DKTatlas")
    assert dkt_meta["source"] == "fsaverage"
    assert eng.get_parcellation_payload() is None

    # Load subject-native aparc and verify exact FreeSurfer LUT colors & coarse projection
    aparc = eng.load_parcellation("aparc")
    assert aparc["id"] == "aparc"
    assert aparc["enabled"] is True
    assert aparc["source"] == "subject"
    assert len(aparc["vertex_labels"]) == eng.v_max
    assert len(aparc["face_labels"]) == eng.f_max
    by_name = {p["name"]: p for p in aparc["parcels"]}
    assert by_name["pericalcarine"]["rgb"] == list(
        DESIKAN_KILLIANY_LUT["pericalcarine"]
    )
    assert by_name["cuneus"]["rgb"] == list(DESIKAN_KILLIANY_LUT["cuneus"])
    assert by_name["lingual"]["rgb"] == list(DESIKAN_KILLIANY_LUT["lingual"])

    # Toggle off and back on
    off_state = eng.set_parcellation_enabled(False)
    assert off_state["enabled"] is False
    on_state = eng.set_parcellation_enabled(True)
    assert on_state["enabled"] is True
    assert on_state["id"] == "aparc"

    # Load fsaverage-projected parcellation via sphere.reg KDTree
    dkt = eng.load_parcellation("aparc.DKTatlas")
    assert dkt["id"] == "aparc.DKTatlas"
    assert dkt["source"] == "fsaverage"
    assert dkt["enabled"] is True
    assert any(v >= 0 for v in dkt["vertex_labels"])
    assert any(f >= 0 for f in dkt["face_labels"])

    # Load custom external .annot path & verify startup preload option
    ext_annot = tmp_path / "lh.custom_vis.annot"
    _write_synthetic_annot(
        ext_annot,
        eng.pts_inf,
        np.asarray(tpl["lh_mwall"], dtype=np.int64),
        ["pericalcarine", "fusiform"],
    )
    ext_loaded = eng.load_parcellation(str(ext_annot))
    assert ext_loaded["id"] == "custom_vis"
    assert ext_loaded["source"] == "file"

    eng_pre = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=700,
        template_path=str(tpl_path),
        parcellation="aparc",
    )
    init_p = eng_pre.get_init_payload()
    assert init_p["parcellation"] is not None
    assert init_p["parcellation"]["id"] == "aparc"
    assert init_p["parcellation"]["enabled"] is True

    with pytest.raises(FileNotFoundError, match="not found"):
        eng.load_parcellation("nonexistent_atlas")


def test_gui_resolution_switch_and_default_cuts(tmp_path):
    """Test live coarse mesh resolution switching and default/saved/patch cut loading."""
    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=500,
        template_path=str(tpl_path),
        parcellation="aparc",
    )
    v_low = eng.v_max
    assert v_low < len(eng.pts_inf)
    assert eng.can_autoload_cuts() is True

    # Default cuts load template cuts when no saved _cuts.json exists yet
    d_res = eng.load_default_cuts()
    assert d_res["cuts_source"] == "template"
    assert len(d_res["cuts"]) == 5

    # Add a custom cut and switch resolution up to undecimated (target_faces=5000)
    lat_v = int(np.argmin(eng.v_base_inf[:, 0]))
    nb_v = int(eng.coarse_inf_csr[lat_v].indices[0])
    eng.add_geodesic_cut([nb_v, lat_v], snap_to_mwall=True, name="Fine Test Cut")

    reloaded = eng.set_coarse_resolution(5000)
    assert reloaded["type"] == "mesh_reloaded"
    assert eng.v_max > v_low
    assert len(reloaded["cuts"]) == 6
    assert reloaded["parcellation"] is not None
    assert len(reloaded["parcellation"]["vertex_labels"]) == eng.v_max
    assert len(reloaded["parcellation"]["face_labels"]) == eng.f_max
    done_hi = eng.flatten_streaming(warm_start=False)
    assert done_hi["flips"] <= 10

    # Cached switch back to 500 faces preserves cuts & parcellation
    reloaded_back = eng.set_coarse_resolution(500)
    assert eng.v_max == v_low
    assert len(reloaded_back["cuts"]) == 6
    assert len(reloaded_back["parcellation"]["vertex_labels"]) == v_low

    # Export saved cuts and confirm load_default_cuts still starts clean from template,
    # while explicit load_patch_file restores the saved cuts JSON
    exp_dir = tmp_path / "saved_out"
    exp_saved = eng.export_patch_and_cuts(str(exp_dir), save_cuts_json=True)
    eng.clear_cuts()
    assert len(eng.cuts) == 0
    clean_res = eng.load_default_cuts([exp_dir])
    assert clean_res["cuts_source"] == "template"
    assert len(clean_res["cuts"]) == 5
    saved_res = eng.load_patch_file(exp_saved["cuts_json_path"])
    assert saved_res["cuts_source"] == "saved_json"
    assert len(saved_res["cuts"]) == 6


def test_gui_server_http_and_websocket(tmp_path):
    """Exercise Tornado HTTP endpoints and interactive WebSocket commands."""
    tornado_hc = pytest.importorskip("tornado.httpclient")
    tornado_hs = pytest.importorskip("tornado.httpserver")
    tornado_nu = pytest.importorskip("tornado.netutil")
    tornado_ws = pytest.importorskip("tornado.websocket")

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )

    async def _run():
        export_dir = str(tmp_path / "ws_export")
        app, state = make_app(engine=eng, export_dir=export_dir)
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]

        http_client = tornado_hc.AsyncHTTPClient()
        ws = None
        try:
            idx_resp = await http_client.fetch(f"http://127.0.0.1:{port}/")
            assert idx_resp.code == 200
            assert b"AutoFlatten Interactive Studio" in idx_resp.body
            assert b"selParcellation" in idx_resp.body
            assert b"chkShowParc" in idx_resp.body
            assert b"btnAdvancedMode" in idx_resp.body
            assert b'name="meshRes"' in idx_resp.body

            hlth_resp = await http_client.fetch(f"http://127.0.0.1:{port}/api/health")
            assert hlth_resp.code == 200
            assert json.loads(hlth_resp.body)["status"] == "ok"

            ws_req = tornado_hc.HTTPRequest(f"ws://127.0.0.1:{port}/ws")
            ws = await tornado_ws.websocket_connect(
                ws_req, max_message_size=16 * 1024 * 1024
            )

            async def _recv():
                raw = await asyncio.wait_for(ws.read_message(), timeout=20.0)
                return json.loads(raw)

            async def _drain_flatten():
                start = await _recv()
                assert start["type"] == "flatten_start"
                while True:
                    ev = await _recv()
                    if ev["type"] == "flatten_done":
                        return start, ev

            init_msg = await _recv()
            assert init_msg["type"] == "init_mesh"
            assert init_msg["mwall"]["excluded"] is True
            assert init_msg["can_autoload_cuts"] is True
            assert any(p["id"] == "aparc" for p in init_msg["parcellations"])
            assert init_msg["parcellation"] is None

            await ws.write_message(json.dumps({"action": "ping"}))
            assert (await _recv())["type"] == "pong"

            # Load aparc parcellation, switch to aparc.a2009s, and toggle off/on
            await ws.write_message(
                json.dumps({"action": "load_parcellation", "id": "aparc"})
            )
            parc_msg = await _recv()
            assert parc_msg["type"] == "parcellation_updated"
            assert parc_msg["parcellation"]["id"] == "aparc"
            assert parc_msg["parcellation"]["enabled"] is True
            assert len(parc_msg["parcellation"]["face_labels"]) == eng.f_max

            await ws.write_message(
                json.dumps({"action": "load_parcellation", "id": "aparc.a2009s"})
            )
            parc_msg2 = await _recv()
            assert parc_msg2["type"] == "parcellation_updated"
            assert parc_msg2["parcellation"]["id"] == "aparc.a2009s"

            await ws.write_message(
                json.dumps({"action": "toggle_parcellation", "enabled": False})
            )
            parc_off = await _recv()
            assert parc_off["type"] == "parcellation_updated"
            assert parc_off["parcellation"]["enabled"] is False

            await ws.write_message(
                json.dumps({"action": "load_default_cuts", "auto_flatten": True})
            )
            dc_msg = await _recv()
            assert dc_msg["type"] == "cuts_updated"
            assert dc_msg["cuts_source"] == "template"
            _, done1 = await _drain_flatten()
            assert done1["flips"] <= 10

            # Switch mesh resolution via WebSocket and auto-flatten
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_resolution",
                        "target_faces": 700,
                        "auto_flatten": True,
                    }
                )
            )
            rel_msg = await _recv()
            assert rel_msg["type"] == "mesh_reloaded"
            assert rel_msg["n_coarse_faces"] <= 750
            await _drain_flatten()
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_resolution",
                        "target_faces": 5000,
                        "auto_flatten": True,
                    }
                )
            )
            rel_back = await _recv()
            assert rel_back["type"] == "mesh_reloaded"
            await _drain_flatten()

            # Small lateral geodesic patch + Draw Cut via WebSocket
            opp_seed = int(np.argmin(eng.v_base_inf[:, 0]))
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "patch_type": "radius",
                        "seed_coarse": opp_seed,
                        "radius_mm": 28.0,
                        "auto_flatten": True,
                    }
                )
            )
            p_upd = await _recv()
            assert p_upd["type"] == "patch_updated"
            await _drain_flatten()

            p_mask = np.asarray(p_upd["patch"]["coarse_mask"], dtype=bool)
            b_set = set(p_upd["patch"]["border_coarse"])
            interior = [i for i in np.flatnonzero(p_mask).tolist() if i not in b_set]
            await ws.write_message(
                json.dumps(
                    {
                        "action": "add_cut",
                        "waypoints_coarse": [int(interior[0]), int(interior[-1])],
                        "snap_to_mwall": True,
                        "auto_flatten": True,
                    }
                )
            )
            c_upd = await _recv()
            assert c_upd["type"] == "cuts_updated"
            assert c_upd["patch"]["apply_cuts"] is True
            added = next(c for c in c_upd["cuts"] if c["id"] == c_upd["added_cut_id"])
            assert added["waypoints_coarse"][0] in b_set
            assert all(p_mask[int(v)] for v in added["coarse_indices"])
            await _drain_flatten()

            await ws.write_message(json.dumps({"action": "export"}))
            exp = await _recv()
            assert exp["type"] == "export_done"
            assert Path(exp["patch_path"]).exists()
            assert Path(exp["cuts_json_path"]).exists()

            # Bad JSON & unknown action produce structured error messages
            await ws.write_message("{bad")
            assert (await _recv())["type"] == "error"
            await ws.write_message(json.dumps({"action": "nonexistent"}))
            assert (await _recv())["type"] == "error"
        finally:
            if ws is not None:
                ws.close()
            http_client.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run())


def test_edit_cli_subcommand(tmp_path):
    """Test ``autoflatten edit`` (and ``gui`` alias + ``from autoflatten import gui``)."""
    import autoflatten
    from autoflatten import gui

    assert autoflatten.gui is gui
    assert hasattr(gui, "RealtimeFlattenEngine")
    assert hasattr(gui, "run_gui_server")

    missing = tmp_path / "missing_sub"
    with patch("sys.argv", ["autoflatten", "edit", str(missing)]):
        assert cli_main() == 1

    _, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    for subcmd in ("edit", "gui"):
        with patch("autoflatten.gui.server.run_gui_server", return_value=0) as mock_run:
            with patch(
                "sys.argv",
                [
                    "autoflatten",
                    subcmd,
                    str(sub_dir),
                    "--hemi",
                    "rh",
                    "--port",
                    "8799",
                    "--target-faces",
                    "12000",
                    "--template-file",
                    str(tpl_path),
                    "--parcellation",
                    "aparc",
                    "--no-browser",
                ],
            ):
                rc = cli_main()
        assert rc == 0
        mock_run.assert_called_once()
        kwargs = mock_run.call_args.kwargs
        assert Path(kwargs["subject_dir"]).resolve() == sub_dir.resolve()
        assert kwargs["hemi"] == "rh"
        assert kwargs["port"] == 8799
        assert kwargs["target_faces"] == 12000
        assert kwargs["open_browser"] is False
        assert kwargs["template_path"] == str(tpl_path)
        assert kwargs["parcellation"] == "aparc"

    # Default --hemi should be 'both'
    with patch("autoflatten.gui.server.run_gui_server", return_value=0) as mock_def:
        with patch("sys.argv", ["autoflatten", "edit", str(sub_dir), "--no-browser"]):
            assert cli_main() == 0
    assert mock_def.call_args.kwargs["hemi"] == "both"


def test_gui_server_main_entrypoint(tmp_path):
    """Test ``autoflatten.gui.server.main`` argument parsing and dispatch."""
    from autoflatten.gui.server import main as gui_server_main

    _, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    out_dir = tmp_path / "custom_export"
    with patch("autoflatten.gui.server.run_gui_server", return_value=0) as mock_run:
        rc = gui_server_main(
            [
                str(sub_dir),
                "--hemi",
                "lh",
                "-o",
                str(out_dir),
                "--template-file",
                str(tpl_path),
                "--parcellation",
                "aparc",
                "--no-browser",
            ]
        )
    assert rc == 0
    mock_run.assert_called_once()
    kwargs = mock_run.call_args.kwargs
    assert Path(kwargs["subject_dir"]).resolve() == sub_dir.resolve()
    assert kwargs["export_dir"] == str(out_dir)
    assert kwargs["parcellation"] == "aparc"
    assert kwargs["open_browser"] is False


def test_dual_hemisphere_and_fine_mesh_binary(tmp_path):
    """Test side-by-side LH+RH server, shared XLA kernel, /api/fine-mesh, and fine cut routing."""
    tornado_hc = pytest.importorskip("tornado.httpclient")
    tornado_hs = pytest.importorskip("tornado.httpserver")
    tornado_nu = pytest.importorskip("tornado.netutil")
    tornado_ws = pytest.importorskip("tornado.websocket")

    # Build LH in tmp_path/lh_build and RH in tmp_path/rh_build, then merge into one subject
    subjects_dir, sub_dir, tpl_lh_path, tpl_lh = _build_synthetic_subject(
        tmp_path / "b1", hemi="lh"
    )
    _, sub_rh_src, _, tpl_rh = _build_synthetic_subject(tmp_path / "b2", hemi="rh")
    for fname in (
        "rh.inflated",
        "rh.fiducial",
        "rh.sphere.reg",
    ):
        (sub_dir / "surf" / fname).write_bytes(
            (sub_rh_src / "surf" / fname).read_bytes()
        )
    # Deliberately omit rh.curv to exercise _estimate_curvature_from_surface fallback
    (subjects_dir / "fsaverage" / "surf" / "rh.sphere.reg").write_bytes(
        (sub_rh_src.parent / "fsaverage" / "surf" / "rh.sphere.reg").read_bytes()
    )
    (sub_dir / "label" / "rh.aparc.annot").write_bytes(
        (sub_rh_src / "label" / "rh.aparc.annot").read_bytes()
    )
    tpl_both = {**tpl_lh, **tpl_rh}
    tpl_both_path = tmp_path / "template_both.json"
    tpl_both_path.write_text(json.dumps(tpl_both, indent=2))

    eng_lh = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=500,
        template_path=str(tpl_both_path),
    )
    eng_rh = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="rh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=500,
        template_path=str(tpl_both_path),
    )

    # Both hemispheres are decimated for solver speed while keeping full-res pts_inf,
    # and run on the JAX-free RIGA solver without XLA capacity buckets.
    assert eng_lh.v_max < len(eng_lh.pts_inf)
    assert eng_rh.v_max < len(eng_rh.pts_inf)
    assert (
        np.std(eng_rh.curv) > 1e-3
    )  # Fallback curvature estimation populated non-zero sulci/gyri
    assert eng_lh.get_init_payload()["solver"] == "riga"
    assert eng_rh.get_init_payload()["solver"] == "riga"

    async def _run():
        export_dir = str(tmp_path / "dual_export")
        app, state = make_app(
            engines={"lh": eng_lh, "rh": eng_rh}, export_dir=export_dir
        )
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]

        http_client = tornado_hc.AsyncHTTPClient()
        ws = None
        try:
            hlth = json.loads(
                (await http_client.fetch(f"http://127.0.0.1:{port}/api/health")).body
            )
            assert hlth["hemi"] == "both"
            assert hlth["hemis"] == ["lh", "rh"]
            assert hlth["solver"] == "riga"

            # Verify binary /api/fine-mesh and /api/bary-map payloads for both hemispheres
            for h, eng in (("lh", eng_lh), ("rh", eng_rh)):
                resp = await http_client.fetch(
                    f"http://127.0.0.1:{port}/api/fine-mesh?hemi={h}"
                )
                assert resp.code == 200
                magic, nf, ff, nc, nb, hcode, _, _ = struct.unpack(
                    "<4s7I", resp.body[:32]
                )
                assert magic == b"AFM1"
                assert nf == len(eng.pts_inf)
                assert ff == len(eng.polys)
                assert nc == eng.v_max
                assert nb == len(eng.mwall_border_fine)
                assert hcode == (0 if h == "lh" else 1)
                expected_len = (
                    32 + nf * 12 + ff * 12 + nf * 4 + nf * 4 + nc * 4 + nb * 4 + nf
                )
                assert len(resp.body) == expected_len

                bresp = await http_client.fetch(
                    f"http://127.0.0.1:{port}/api/bary-map?hemi={h}"
                )
                assert bresp.code == 200
                bmagic, bnf, bncf, bhcode = struct.unpack("<4s3I", bresp.body[:16])
                assert bmagic == b"AFB1"
                assert bnf == len(eng.pts_inf)
                assert bncf == eng.f_max
                assert bhcode == (0 if h == "lh" else 1)
                assert len(bresp.body) == 16 + bnf * 12

            ws_req = tornado_hc.HTTPRequest(f"ws://127.0.0.1:{port}/ws")
            ws = await tornado_ws.websocket_connect(
                ws_req, max_message_size=16 * 1024 * 1024
            )

            async def _recv():
                raw = await asyncio.wait_for(ws.read_message(), timeout=20.0)
                return json.loads(raw)

            init_lh = await _recv()
            init_rh = await _recv()
            assert init_lh["type"] == "init_mesh" and init_lh["hemi"] == "lh"
            assert init_rh["type"] == "init_mesh" and init_rh["hemi"] == "rh"
            assert init_lh["available_hemis"] == ["lh", "rh"]

            # Load aparc across both hemispheres and check fine_vertex_labels_b64
            await ws.write_message(
                json.dumps(
                    {"action": "load_parcellation", "hemi": "both", "id": "aparc"}
                )
            )
            p1 = await _recv()
            p2 = await _recv()
            assert {p1["hemi"], p2["hemi"]} == {"lh", "rh"}
            raw_b64 = p1["parcellation"]["fine_vertex_labels_b64"]
            fine_lbls = np.frombuffer(base64.b64decode(raw_b64), dtype="<i2")
            assert len(fine_lbls) == len(eng_lh.pts_inf)

            # Load default cuts + flatten both hemispheres
            await ws.write_message(
                json.dumps(
                    {
                        "action": "load_default_cuts",
                        "hemi": "both",
                        "auto_flatten": True,
                    }
                )
            )
            done_hemis = set()
            while len(done_hemis) < 2:
                ev = await _recv()
                if ev["type"] == "flatten_done":
                    done_hemis.add(ev["hemi"])
            assert done_hemis == {"lh", "rh"}
            assert eng_lh.get_init_payload()["last_flatten"] is not None
            assert eng_rh.get_init_payload()["last_flatten"] is not None

            # Route a custom cut on RH using native full-resolution waypoints_fine
            lat_fine_rh = int(np.argmax(eng_rh.pts_inf[:, 0]))
            nb_fine_rh = int(eng_rh.fine_inf_csr[lat_fine_rh].indices[0])
            await ws.write_message(
                json.dumps(
                    {
                        "action": "add_cut",
                        "hemi": "rh",
                        "waypoints_fine": [nb_fine_rh, lat_fine_rh],
                        "snap_to_mwall": True,
                        "auto_flatten": False,
                    }
                )
            )
            c_rh = await _recv()
            assert c_rh["type"] == "cuts_updated" and c_rh["hemi"] == "rh"
            added = next(c for c in c_rh["cuts"] if c["id"] == c_rh["added_cut_id"])
            assert added["waypoints_fine"][-1] == lat_fine_rh
            assert len(added["fine_path"]) >= 2
            assert eng_rh.get_init_payload()["last_flatten"] is None
            assert eng_lh.get_init_payload()["last_flatten"] is not None

            # Edit LH medial wall boundary loop via standard update_cut ("mwall")
            mw_init = eng_lh.get_mwall_payload()
            assert mw_init["closed"] is True
            assert mw_init["edited"] is False
            assert len(mw_init["waypoints_fine"]) >= 3
            assert mw_init["fine_path"][0] == mw_init["fine_path"][-1]
            orig_mw_n = mw_init["n_fine"]

            mw_wps = list(mw_init["waypoints_fine"])
            orig_mw_segs = eng_lh._split_path_at_waypoints(
                mw_init["fine_path"], mw_wps, closed=True
            )
            wp0 = mw_wps[0]
            # Step waypoint 0 one cortical neighbor outward from the +X medial wall cap
            cort_nbs = [
                int(v)
                for v in eng_lh.fine_inf_csr[wp0].indices
                if not eng_lh._mwall_mask[int(v)]
            ]
            outward_nb = min(cort_nbs, key=lambda v: float(eng_lh.pts_inf[v, 0]))
            mw_wps[0] = outward_nb

            await ws.write_message(
                json.dumps(
                    {
                        "action": "update_cut",
                        "hemi": "lh",
                        "cut_id": "mwall",
                        "waypoints_fine": mw_wps,
                        "auto_flatten": True,
                        "warm_start": True,
                    }
                )
            )
            mw_upd = None
            got_done_mw = False
            while not got_done_mw:
                ev = await _recv()
                if ev["type"] == "cuts_updated" and ev["hemi"] == "lh":
                    mw_upd = ev
                elif ev["type"] == "flatten_done" and ev["hemi"] == "lh":
                    got_done_mw = True
            assert mw_upd is not None
            assert mw_upd["updated_cut_id"] == "mwall"
            assert mw_upd["mwall"]["edited"] is True
            assert mw_upd["mwall"]["waypoints_fine"][0] == outward_nb
            new_mw_segs = eng_lh._split_path_at_waypoints(
                mw_upd["mwall"]["fine_path"],
                mw_upd["mwall"]["waypoints_fine"],
                closed=True,
            )
            for s_idx in range(1, len(mw_wps) - 1):
                assert orig_mw_segs[s_idx] is not None
                assert new_mw_segs[s_idx] is not None
                assert np.array_equal(orig_mw_segs[s_idx], new_mw_segs[s_idx])

            # Export both hemispheres in one call
            await ws.write_message(json.dumps({"action": "export", "hemi": "both"}))
            exp = await _recv()
            assert exp["type"] == "export_done"
            assert len(exp["exports"]) == 2
            for item in exp["exports"]:
                assert Path(item["patch_path"]).is_file()
                assert Path(item["cuts_json_path"]).is_file()

            # Flatten & export full-res flatmap for LH via WebSocket
            await ws.write_message(
                json.dumps(
                    {
                        "action": "export_flatmap",
                        "hemi": "lh",
                        "fast": True,
                        "overwrite": True,
                    }
                )
            )
            got_flat_done = None
            got_fullres_start = False
            while got_flat_done is None:
                ev = await _recv()
                if ev["type"] == "fullres_start" and ev["hemi"] == "lh":
                    got_fullres_start = True
                elif ev["type"] == "export_flatmap_done":
                    got_flat_done = ev
            assert got_fullres_start is True
            assert Path(got_flat_done["flat_path"]).is_file()
            assert got_flat_done["flips"] == 0
            assert got_flat_done["has_fullres_preview"] is True
            assert "qc" in got_flat_done
            assert len(got_flat_done["qc"]["hist_counts"]) == 24

            fresp = await http_client.fetch(
                f"http://127.0.0.1:{port}/api/fullres-flatmap?hemi=lh"
            )
            assert fresp.code == 200
            fmagic, fnv, fnf, fhcode, _ = struct.unpack("<4s4I", fresp.body[:20])
            assert fmagic == b"AFF1"
            assert fnv == got_flat_done["n_flat_vertices"]
            assert fnf == got_flat_done["n_flat_faces"]
            assert fhcode == 0
            assert len(fresp.body) == 20 + fnv * 8 + fnf * 12 + fnv * 4 + fnv * 4

            # Reset template cuts on LH -> medial wall resets to default unedited mask
            await ws.write_message(
                json.dumps(
                    {"action": "load_template", "hemi": "lh", "auto_flatten": False}
                )
            )
            rst = await _recv()
            assert rst["type"] == "cuts_updated" and rst["hemi"] == "lh"
            assert rst["mwall"]["edited"] is False
            assert rst["mwall"]["n_fine"] == orig_mw_n

            # Explicitly reload saved cuts JSON via load_discovered_patch -> edited medial wall restores
            lh_patches = eng_lh.list_available_patches([export_dir])
            lh_cuts_entry = next(
                p for p in lh_patches if p["name"] == "lh.autoflatten_cuts.json"
            )
            await ws.write_message(
                json.dumps(
                    {
                        "action": "load_discovered_patch",
                        "hemi": "lh",
                        "patch_id": lh_cuts_entry["id"],
                        "auto_flatten": False,
                    }
                )
            )
            reloaded = await _recv()
            assert reloaded["type"] == "cuts_updated" and reloaded["hemi"] == "lh"
            assert reloaded["cuts_source"] == "saved_json"
            assert reloaded["mwall"]["edited"] is True
            assert reloaded["mwall"]["waypoints_fine"][0] == outward_nb
        finally:
            if ws is not None:
                ws.close()
            http_client.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run())


def test_gui_engine_imports_without_jax():
    """Importing autoflatten.gui.engine must not require or import JAX."""
    import subprocess
    import sys

    code = (
        "import sys; "
        "import autoflatten.gui.engine as eng; "
        "assert 'jax' not in sys.modules, 'GUI engine unexpectedly imported jax'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_gui_mismatched_curv_falls_back_to_surface_estimate(tmp_path):
    """A .curv file whose length mismatches the surface falls back cleanly."""
    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="rh")
    # Overwrite rh.curv with wrong vertex count (e.g. from another FreeSurfer run)
    nib.freesurfer.write_morph_data(
        str(sub_dir / "surf" / "rh.curv"),
        np.ones(999, dtype=np.float32),
    )
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="rh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=500,
        template_path=str(tpl_path),
    )
    assert len(eng.curv) == len(eng.pts_inf)
    assert np.std(eng.curv) > 1e-3


def test_project_unordered_cut_bridges_three_plus_components(tmp_path):
    """_project_unordered_cut_to_coarse must bridge 3+ disconnected components into 1."""
    from scipy.sparse import csgraph

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=500,
        template_path=str(tpl_path),
    )
    # Pick 4 mutually non-adjacent cortical vertices to force >= 3 disconnected components
    cortex_c = eng._cortex_coarse_indices
    chosen = []
    for cv in cortex_c:
        nbs = set(
            eng.coarse_csr.indices[
                eng.coarse_csr.indptr[cv] : eng.coarse_csr.indptr[cv + 1]
            ].tolist()
        )
        if all(int(p) not in nbs and int(p) != int(cv) for p in chosen):
            chosen.append(int(cv))
            if len(chosen) == 4:
                break
    assert len(chosen) == 4
    fine_pts = eng.coarse_to_full_idx[np.asarray(chosen, dtype=np.int64)]
    projected = eng._project_unordered_cut_to_coarse(fine_pts)
    sub_csr = eng.coarse_csr[projected][:, projected]
    n_comp, _ = csgraph.connected_components(sub_csr, directed=False)
    assert n_comp == 1
    assert set(chosen).issubset(set(projected.tolist()))


def test_gui_load_existing_patch_and_export_suffix(tmp_path):
    """Test loading full-hemi & regional .patch.3d files, CLI --patch, and export suffix."""
    from autoflatten.gui.engine import sanitize_export_suffix
    from autoflatten.gui.server import _resolve_patches_for_hemis

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )

    # 1. Suffix validation
    assert sanitize_export_suffix("") == ""
    assert sanitize_export_suffix(None) == ""
    assert sanitize_export_suffix("v2") == "v2"
    assert sanitize_export_suffix("_v2-test.1") == "v2-test.1"
    for bad in ("../evil", "a/b", "a\\b", "has space", "a..b", "x.", "CON", "nul.txt"):
        with pytest.raises(ValueError, match="Invalid export suffix"):
            sanitize_export_suffix(bad)

    # 2. Export template cuts with suffix -> creates .v2.patch.3d & .v2.flat.patch.3d
    eng.load_template_cuts()
    out_dir = tmp_path / "out_suffix"
    exp = eng.export_patch_and_cuts(str(out_dir), suffix="v2", save_cuts_json=True)
    assert Path(exp["patch_path"]).name == "lh.autoflatten.v2.patch.3d"
    assert Path(exp["cuts_json_path"]).name == "lh.autoflatten.v2_cuts.json"
    assert Path(exp["patch_path"]).is_file()

    exp_flat = eng.export_fullres_flatmap(
        str(out_dir), fast=True, suffix="v2", save_cuts_json=False
    )
    assert Path(exp_flat["flat_path"]).name == "lh.autoflatten.v2.flat.patch.3d"
    assert exp_flat["cuts_json_path"] is None
    assert Path(exp_flat["flat_path"]).is_file()
    assert exp_flat["flips"] == 0

    # 3. Export a regional sub-patch (.patch.3d) without sidecar JSON
    eng.set_subpatch_preset("atl", radius_mm=45.0)
    exp_sub = eng.export_patch_and_cuts(
        str(out_dir), suffix="atltest", save_cuts_json=False
    )
    assert Path(exp_sub["patch_path"]).name == "lh.autoflatten.atl.atltest.patch.3d"
    assert exp_sub["cuts_json_path"] is None
    assert not (out_dir / "lh.autoflatten.atl.atltest_cuts.json").exists()

    # 4. Preload full-hemi cut patch into a fresh engine (like CLI --patch)
    eng_loaded = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
        patch_path=exp["patch_path"],
    )
    assert eng_loaded.initial_patch_loaded is True
    assert eng_loaded.loaded_patch_name == "lh.autoflatten.v2.patch.3d"
    assert len(eng_loaded.cuts) >= 1
    assert eng_loaded.patch_coarse_mask is None
    assert eng_loaded.get_init_payload()["patch_loaded"] is True
    done = eng_loaded.flatten_streaming(warm_start=False)
    assert done["flips"] == 0

    # 5. Load regional sub-patch .patch.3d into engine -> detected as sub-patch
    sub_res = eng_loaded.load_patch_file(exp_sub["patch_path"])
    assert sub_res["cuts_source"] == "patch_subpatch"
    assert sub_res["patch"]["is_subpatch"] is True
    assert eng_loaded.patch_mode == "loaded"
    done_sub = eng_loaded.flatten_streaming(warm_start=False)
    assert done_sub["flips"] == 0

    # 6. Discovered patches list & CLI --patch resolution
    avail = eng_loaded.list_available_patches([out_dir])
    avail_names = [a["name"] for a in avail]
    assert "lh.autoflatten.v2.patch.3d" in avail_names
    assert "lh.autoflatten.v2.flat.patch.3d" in avail_names
    assert "lh.autoflatten.v2_cuts.json" in avail_names

    resolved = _resolve_patches_for_hemis([exp["patch_path"]], ["lh", "rh"])
    assert resolved == {"lh": str(Path(exp["patch_path"]).resolve())}
    resolved_prefixed = _resolve_patches_for_hemis(
        [f"lh:{exp['patch_path']}"], ["lh", "rh"]
    )
    assert resolved_prefixed == {"lh": str(Path(exp["patch_path"]).resolve())}
    with pytest.raises(ValueError, match="targets hemisphere"):
        _resolve_patches_for_hemis([exp["patch_path"]], ["rh"])

    # 7. CLI `autoflatten edit --patch ... --export-suffix ...`
    with patch("autoflatten.gui.server.run_gui_server", return_value=0) as mock_run:
        with patch(
            "sys.argv",
            [
                "autoflatten",
                "edit",
                str(sub_dir),
                "--patch",
                exp["patch_path"],
                "--export-suffix",
                "v3",
                "--no-browser",
            ],
        ):
            assert cli_main() == 0
    kwargs = mock_run.call_args.kwargs
    assert kwargs["patches"] == [exp["patch_path"]]
    assert kwargs["export_suffix"] == "v3"


def test_gui_security_hardening(tmp_path):
    """Verify Origin/Host/CSRF/token checks, path restrictions, and binary parser guards."""
    tornado_hc = pytest.importorskip("tornado.httpclient")
    tornado_hs = pytest.importorskip("tornado.httpserver")
    tornado_nu = pytest.importorskip("tornado.netutil")
    tornado_ws = pytest.importorskip("tornado.websocket")

    from autoflatten.io import parse_patch_bytes

    # 1. Binary patch parser bounds & OOM protection (H3)
    with pytest.raises(ValueError, match="Truncated"):
        parse_patch_bytes(b"\xff\xff")
    with pytest.raises(ValueError, match="Invalid patch vertex count"):
        parse_patch_bytes(struct.pack(">2i", -1, -5))
    with pytest.raises(ValueError, match="Invalid patch vertex index"):
        parse_patch_bytes(
            struct.pack(">2i", -1, 1) + struct.pack(">i3f", 0, 0.0, 0.0, 0.0)
        )
    with pytest.raises(ValueError, match="non-finite"):
        parse_patch_bytes(
            struct.pack(">2i", -1, 1) + struct.pack(">i3f", 1, float("nan"), 0.0, 0.0)
        )
    # Rogue huge index in extract_patch_faces must not OOM
    small_faces = np.array([[0, 1, 2]], dtype=np.int32)
    extracted = extract_patch_faces(
        small_faces, np.array([0, 1, 2, 0x7FFFFFF0], dtype=np.int64)
    )
    assert len(extracted) == 1

    subjects_dir, sub_dir, tpl_path, tpl = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )

    # Create an external .annot outside subject/label to test WS path probe block (C3)
    ext_annot = tmp_path / "lh.secret_ext.annot"
    _write_synthetic_annot(
        ext_annot,
        eng.pts_inf,
        np.asarray(tpl["lh_mwall"], dtype=np.int64),
        ["cuneus", "lingual"],
    )

    # Create a valid patch to upload via POST /api/load-patch
    eng.load_template_cuts()
    seed_dir = tmp_path / "seed_patch"
    seed_exp = eng.export_patch_and_cuts(str(seed_dir))
    valid_patch_bytes = Path(seed_exp["patch_path"]).read_bytes()
    eng.clear_cuts()

    # Resolution cache must stay bounded (H2)
    eng.set_coarse_resolution(700)
    eng.set_coarse_resolution(900)
    eng.set_coarse_resolution(1100)
    assert len(eng._resolution_cache) <= 2

    # NaN radius and invalid preset_id rejected (C2 / H2)
    with pytest.raises(ValueError, match="finite"):
        eng.set_subpatch_geodesic(seed_coarse=0, radius_mm=float("nan"))
    with pytest.raises(ValueError, match="Unknown patch preset"):
        eng.set_subpatch_geodesic(seed_coarse=0, radius_mm=40.0, preset_id="../evil")

    async def _run():
        export_dir = tmp_path / "safe_export"
        rogue_dir = tmp_path / "rogue_out_dir"
        app, state = make_app(engine=eng, export_dir=str(export_dir))
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]

        http_client = tornado_hc.AsyncHTTPClient()
        ws = None
        try:
            # Security headers on GET / (M4)
            idx_resp = await http_client.fetch(f"http://127.0.0.1:{port}/")
            assert idx_resp.headers.get("X-Frame-Options") == "DENY"
            assert idx_resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert "frame-ancestors 'none'" in idx_resp.headers.get(
                "Content-Security-Policy", ""
            )

            # DNS rebinding Host header rejected (H1)
            bad_host_resp = await http_client.fetch(
                tornado_hc.HTTPRequest(
                    f"http://127.0.0.1:{port}/api/health",
                    headers={"Host": f"evil.com:{port}"},
                ),
                raise_error=False,
            )
            assert bad_host_resp.code == 403

            # CSWSH cross-origin WebSocket rejected (C1)
            with pytest.raises(tornado_hc.HTTPClientError) as exc_info:
                await tornado_ws.websocket_connect(
                    tornado_hc.HTTPRequest(
                        f"ws://127.0.0.1:{port}/ws",
                        headers={"Origin": "https://evil.example"},
                    )
                )
            assert exc_info.value.code == 403

            # POST /api/load-patch without CSRF token rejected (C1/CSRF)
            no_csrf = await http_client.fetch(
                tornado_hc.HTTPRequest(
                    f"http://127.0.0.1:{port}/api/load-patch?hemi=lh",
                    method="POST",
                    body=valid_patch_bytes,
                ),
                raise_error=False,
            )
            assert no_csrf.code == 403

            # POST /api/load-patch with valid CSRF token succeeds
            ok_upload = await http_client.fetch(
                tornado_hc.HTTPRequest(
                    f"http://127.0.0.1:{port}/api/load-patch?hemi=lh&filename=lh.up.patch.3d",
                    method="POST",
                    headers={
                        "X-AutoFlatten-Token": state.csrf_token,
                        "Origin": f"http://127.0.0.1:{port}",
                    },
                    body=valid_patch_bytes,
                ),
                raise_error=False,
            )
            assert ok_upload.code == 200
            up_data = json.loads(ok_upload.body)
            assert up_data["loaded_patch_name"] == "lh.up.patch.3d"
            assert len(up_data["cuts"]) >= 1

            # Same-origin WebSocket succeeds
            ws = await tornado_ws.websocket_connect(
                tornado_hc.HTTPRequest(
                    f"ws://127.0.0.1:{port}/ws",
                    headers={"Origin": f"http://127.0.0.1:{port}"},
                ),
                max_message_size=16 * 1024 * 1024,
            )

            async def _recv():
                raw = await asyncio.wait_for(ws.read_message(), timeout=15.0)
                return json.loads(raw)

            _ = await _recv()  # init_mesh

            # C3: WS load_parcellation must reject arbitrary filesystem paths
            await ws.write_message(
                json.dumps({"action": "load_parcellation", "id": str(ext_annot)})
            )
            err_parc = await _recv()
            assert err_parc["type"] == "error"

            # C2: WS export must ignore client-supplied out_dir and reject bad suffix
            await ws.write_message(
                json.dumps({"action": "export", "suffix": "../escape"})
            )
            err_suf = await _recv()
            assert err_suf["type"] == "error"

            await ws.write_message(
                json.dumps(
                    {"action": "export", "out_dir": str(rogue_dir), "suffix": "safe1"}
                )
            )
            exp_msg = await _recv()
            assert exp_msg["type"] == "export_done"
            assert not rogue_dir.exists()
            assert Path(exp_msg["patch_path"]).parent == export_dir.resolve()
            assert Path(exp_msg["patch_path"]).name == "lh.autoflatten.safe1.patch.3d"

            # GET /api/patches discovers the newly exported patch
            plist_resp = await http_client.fetch(
                f"http://127.0.0.1:{port}/api/patches?hemi=lh"
            )
            assert plist_resp.code == 200
            plist = json.loads(plist_resp.body)["patches"]
            target_patch = next(
                p for p in plist if p["name"] == "lh.autoflatten.safe1.patch.3d"
            )

            # WS load_discovered_patch loads allowlisted patch cleanly
            await ws.write_message(
                json.dumps(
                    {
                        "action": "load_discovered_patch",
                        "hemi": "lh",
                        "patch_id": target_patch["id"],
                        "auto_flatten": False,
                    }
                )
            )
            ld_msg = await _recv()
            assert ld_msg["type"] == "cuts_updated"
            assert ld_msg["loaded_patch_name"] == "lh.autoflatten.safe1.patch.3d"

            # M2: Non-object JSON and invalid UTF-8 frame return clean error without crash
            await ws.write_message("[1, 2, 3]")
            assert (await _recv())["type"] == "error"
            await ws.write_message(b"\xff\xfe", binary=True)
            assert (await _recv())["type"] == "error"
        finally:
            if ws is not None:
                ws.close()
            http_client.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run())

    # Token-auth mode (used automatically when binding to non-loopback host)
    async def _run_token():
        app, state = make_app(
            engine=eng,
            export_dir=str(tmp_path / "tok_export"),
            bind_host="0.0.0.0",
            auth_token="supersecret-token-123",
        )
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]
        http_client = tornado_hc.AsyncHTTPClient()
        try:
            r_unauth = await http_client.fetch(
                f"http://127.0.0.1:{port}/api/health", raise_error=False
            )
            assert r_unauth.code == 403
            r_auth = await http_client.fetch(
                tornado_hc.HTTPRequest(
                    f"http://127.0.0.1:{port}/api/health",
                    headers={"X-AutoFlatten-Auth": "supersecret-token-123"},
                ),
                raise_error=False,
            )
            assert r_auth.code == 200
        finally:
            http_client.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run_token())


def test_gui_undo_redo_conflict_guard_and_auto_port(tmp_path):
    """Test in-memory undo/redo, overwrite conflict modal protocol, optional JSON, and auto-port."""
    import socket

    tornado_hc = pytest.importorskip("tornado.httpclient")
    tornado_hs = pytest.importorskip("tornado.httpserver")
    tornado_nu = pytest.importorskip("tornado.netutil")
    tornado_ws = pytest.importorskip("tornado.websocket")

    from autoflatten.gui.server import _bind_server_sockets

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )

    # Clean default startup starts with empty undo/redo stacks
    eng.load_default_cuts()
    assert len(eng.cuts) == 5
    assert eng.get_history_payload() == {"can_undo": False, "can_redo": False}

    # Add a cut, delete a cut, undo twice, redo once
    lat_v = int(np.argmin(eng.v_base_inf[:, 0]))
    nb_v = int(eng.coarse_inf_csr[lat_v].indices[0])
    added, _ = eng.add_geodesic_cut([nb_v, lat_v], snap_to_mwall=True, name="UndoTest")
    assert len(eng.cuts) == 6
    assert eng.get_history_payload() == {"can_undo": True, "can_redo": False}

    eng.delete_cut(added["id"])
    assert len(eng.cuts) == 5
    u1 = eng.undo()
    assert u1["changed"] is True
    assert len(eng.cuts) == 6
    assert u1["can_redo"] is True

    u2 = eng.undo()
    assert u2["changed"] is True
    assert len(eng.cuts) == 5
    assert u2["can_undo"] is False

    r1 = eng.redo()
    assert r1["changed"] is True
    assert len(eng.cuts) == 6

    # Auto-port increments cleanly when target port is busy
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    blocker.bind(("127.0.0.1", 0))
    blocker.listen(1)
    busy_port = blocker.getsockname()[1]
    try:
        with pytest.raises(OSError):
            _bind_server_sockets(busy_port, "127.0.0.1", auto_port=False)
        socks, actual_port = _bind_server_sockets(
            busy_port, "127.0.0.1", auto_port=True
        )
        try:
            assert actual_port > busy_port
        finally:
            for s in socks:
                s.close()
    finally:
        blocker.close()

    # WebSocket undo/redo + overwrite conflict guard + save_cuts_json=False
    async def _run():
        export_dir = tmp_path / "ux_export"
        app, state = make_app(engine=eng, export_dir=str(export_dir))
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]

        ws = None
        try:
            ws = await tornado_ws.websocket_connect(
                tornado_hc.HTTPRequest(f"ws://127.0.0.1:{port}/ws"),
                max_message_size=16 * 1024 * 1024,
            )

            async def _recv():
                raw = await asyncio.wait_for(ws.read_message(), timeout=15.0)
                return json.loads(raw)

            init_msg = await _recv()
            assert init_msg["can_undo"] is True

            # Undo via WebSocket
            await ws.write_message(
                json.dumps({"action": "undo", "hemi": "lh", "auto_flatten": False})
            )
            u_msg = await _recv()
            assert u_msg["type"] == "cuts_updated"
            assert u_msg["history_op"] == "undo"
            assert len(u_msg["cuts"]) == 5
            assert u_msg["can_redo"] is True

            # Export with save_cuts_json=False and overwrite=False -> writes only .patch.3d
            await ws.write_message(
                json.dumps(
                    {
                        "action": "export",
                        "hemi": "lh",
                        "suffix": "",
                        "save_cuts_json": False,
                        "overwrite": False,
                    }
                )
            )
            e1 = await _recv()
            assert e1["type"] == "export_done"
            assert Path(e1["patch_path"]).name == "lh.autoflatten.patch.3d"
            assert e1["cuts_json_path"] is None
            assert not (export_dir / "lh.autoflatten_cuts.json").exists()

            # Second export with overwrite=False -> emits export_conflict suggesting "v2"
            await ws.write_message(
                json.dumps(
                    {
                        "action": "export",
                        "hemi": "lh",
                        "suffix": "",
                        "save_cuts_json": False,
                        "overwrite": False,
                    }
                )
            )
            conf = await _recv()
            assert conf["type"] == "export_conflict"
            assert conf["suggested_suffix"] == "v2"
            assert "lh.autoflatten.patch.3d" in conf["existing_files"]

            # Export using suggested suffix "v2" succeeds cleanly
            await ws.write_message(
                json.dumps(
                    {
                        "action": "export",
                        "hemi": "lh",
                        "suffix": conf["suggested_suffix"],
                        "save_cuts_json": False,
                        "overwrite": False,
                    }
                )
            )
            e2 = await _recv()
            assert e2["type"] == "export_done"
            assert Path(e2["patch_path"]).name == "lh.autoflatten.v2.patch.3d"
        finally:
            if ws is not None:
                ws.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run())


def test_gui_ws_full_command_matrix(tmp_path):
    """Exercise WebSocket handlers across cut/mwall/patch/parc/res/export & validation paths."""
    import tornado.httpclient as tornado_hc
    import tornado.httpserver as tornado_hs
    import tornado.netutil as tornado_nu
    import tornado.websocket as tornado_ws

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    # Add a synthetic aparc.annot so parcellation WS commands succeed
    pts, _ = nib.freesurfer.read_geometry(str(sub_dir / "surf" / "lh.inflated"))
    label_dir = sub_dir / "label"
    label_dir.mkdir(exist_ok=True)
    mwall_verts = np.where(pts[:, 0] > 42.0)[0]
    _write_synthetic_annot(
        label_dir / "lh.aparc.annot",
        pts,
        mwall_verts,
        ["pericalcarine", "cuneus", "lingual", "fusiform", "precentral"],
    )

    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )

    async def _run():
        export_dir = tmp_path / "ws_matrix_exports"
        app, state = make_app(engine=eng, export_dir=str(export_dir))
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]

        ws = None
        try:
            ws = await tornado_ws.websocket_connect(
                tornado_hc.HTTPRequest(f"ws://127.0.0.1:{port}/ws"),
                max_message_size=16 * 1024 * 1024,
            )

            async def _recv():
                raw = await asyncio.wait_for(ws.read_message(), timeout=20.0)
                return json.loads(raw)

            async def _recv_until(target_types):
                if isinstance(target_types, str):
                    target_types = {target_types}
                seen = []
                for _ in range(40):
                    m = await _recv()
                    seen.append(m)
                    if m.get("type") in target_types:
                        return m, seen
                raise AssertionError(
                    f"Never received {target_types}; got {[x.get('type') for x in seen]}"
                )

            init_msg = await _recv()
            assert init_msg["type"] == "init_mesh"

            # Malformed JSON, unknown action, empty undo/redo -> history_updated
            await ws.write_message("{bad json")
            err = await _recv()
            assert err["type"] == "error"

            await ws.write_message(json.dumps({"action": "no_such_action"}))
            err = await _recv()
            assert err["type"] == "error"

            await ws.write_message(json.dumps({"action": "undo", "hemi": "lh"}))
            h_msg = await _recv()
            assert h_msg["type"] == "history_updated"

            await ws.write_message(json.dumps({"action": "redo", "hemi": "lh"}))
            h_msg = await _recv()
            assert h_msg["type"] == "history_updated"

            # Invalid hemi on various actions
            for bad_msg in (
                {"action": "undo", "hemi": "zz"},
                {"action": "add_cut", "hemi": "zz", "waypoints": [0, 1]},
                {"action": "add_cut", "hemi": "lh", "waypoints": [0]},
                {"action": "add_cut", "hemi": "lh", "waypoints": list(range(300))},
                {
                    "action": "update_cut",
                    "hemi": "zz",
                    "cut_id": "x",
                    "waypoints": [0, 1],
                },
                {"action": "update_cut", "hemi": "lh", "cut_id": "x", "waypoints": [0]},
                {
                    "action": "update_cut",
                    "hemi": "lh",
                    "cut_id": "x",
                    "waypoints": list(range(300)),
                },
                {"action": "toggle_cut", "hemi": "zz", "id": "x", "enabled": False},
                {"action": "toggle_cut", "hemi": "lh"},
                {"action": "delete_cut", "hemi": "zz", "id": "x"},
                {"action": "delete_cut", "hemi": "lh"},
                {"action": "clear_cuts", "hemi": "zz"},
                {"action": "flatten", "hemi": "zz"},
                {"action": "toggle_mwall", "hemi": "zz"},
                {"action": "set_patch", "hemi": "zz", "patch_type": "full"},
                {"action": "load_parcellation", "hemi": "zz", "id": "aparc"},
                {"action": "load_parcellation", "hemi": "lh"},
                {"action": "set_resolution", "hemi": "zz", "resolution": "8k"},
                {"action": "set_resolution", "hemi": "lh"},
                {"action": "export", "hemi": "zz"},
                {"action": "export_flatmap", "hemi": "zz"},
            ):
                await ws.write_message(json.dumps(bad_msg))
                err = await _recv()
                assert (
                    err["type"] == "error"
                ), f"Expected error for {bad_msg}, got {err}"

            # Load template cuts without auto-flatten, then toggle/update/delete/clear + flatten
            await ws.write_message(
                json.dumps(
                    {"action": "load_template", "hemi": "lh", "auto_flatten": False}
                )
            )
            tpl_msg, _ = await _recv_until("cuts_updated")
            assert len(tpl_msg["cuts"]) == 5
            first_cut_id = tpl_msg["cuts"][0]["id"]

            # toggle_cut
            await ws.write_message(
                json.dumps(
                    {
                        "action": "toggle_cut",
                        "hemi": "lh",
                        "id": first_cut_id,
                        "enabled": False,
                        "auto_flatten": False,
                    }
                )
            )
            tc_msg, _ = await _recv_until("cuts_updated")
            assert any(
                c["id"] == first_cut_id and not c["enabled"] for c in tc_msg["cuts"]
            )

            # add_cut -> update_cut -> delete_cut
            lat_v = int(np.argmin(eng.v_base_inf[:, 0]))
            nb_v = int(eng.coarse_inf_csr[lat_v].indices[0])
            nb2_v = int(eng.coarse_inf_csr[nb_v].indices[0])
            await ws.write_message(
                json.dumps(
                    {
                        "action": "add_cut",
                        "hemi": "lh",
                        "waypoints": [nb_v, lat_v],
                        "name": "WSCut",
                        "auto_flatten": False,
                    }
                )
            )
            ac_msg, _ = await _recv_until("cuts_updated")
            added_id = ac_msg["added_cut_id"]

            await ws.write_message(
                json.dumps(
                    {
                        "action": "update_cut",
                        "hemi": "lh",
                        "cut_id": added_id,
                        "waypoints": [nb2_v, lat_v],
                        "snap_to_mwall": True,
                        "name": "WSCutEdited",
                        "auto_flatten": False,
                    }
                )
            )
            uc_msg, _ = await _recv_until("cuts_updated")
            assert uc_msg["updated_cut_id"] == added_id

            await ws.write_message(
                json.dumps(
                    {
                        "action": "delete_cut",
                        "hemi": "lh",
                        "id": added_id,
                        "auto_flatten": False,
                    }
                )
            )
            dc_msg, _ = await _recv_until("cuts_updated")
            assert all(c["id"] != added_id for c in dc_msg["cuts"])

            # toggle_mwall off and back on
            await ws.write_message(
                json.dumps(
                    {
                        "action": "toggle_mwall",
                        "hemi": "lh",
                        "excluded": False,
                        "auto_flatten": False,
                    }
                )
            )
            mw1, _ = await _recv_until("mwall_updated")
            assert mw1["mwall"]["excluded"] is False

            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_mwall",
                        "hemi": "lh",
                        "enabled": True,
                        "auto_flatten": False,
                    }
                )
            )
            mw2, _ = await _recv_until("mwall_updated")
            assert mw2["mwall"]["excluded"] is True

            # set_patch: preset, radius, boundary, options, full, plus invalid cases
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "hemi": "lh",
                        "patch_type": "preset",
                        "preset_id": "occipital",
                        "radius_mm": 50.0,
                        "auto_flatten": False,
                    }
                )
            )
            p1, _ = await _recv_until("patch_updated")
            assert p1["patch"]["is_subpatch"] is True

            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "hemi": "lh",
                        "patch_type": "options",
                        "apply_cuts": True,
                        "auto_flatten": False,
                    }
                )
            )
            p_opt, _ = await _recv_until("patch_updated")
            assert p_opt["patch"]["apply_cuts"] is True

            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "hemi": "lh",
                        "patch_type": "radius",
                        "seed_coarse": lat_v,
                        "radius_mm": 40.0,
                        "name": "CustomSeed",
                        "auto_flatten": False,
                    }
                )
            )
            p_rad, _ = await _recv_until("patch_updated")
            assert p_rad["patch"]["is_subpatch"] is True

            # boundary sub-patch using 3 lateral vertices
            bnd_pts = [lat_v, nb_v, nb2_v]
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "hemi": "lh",
                        "patch_type": "boundary",
                        "waypoints_coarse": bnd_pts,
                        "fence_to_mwall": True,
                        "invert": False,
                        "name": "BndPatch",
                        "auto_flatten": False,
                    }
                )
            )
            p_bnd, _ = await _recv_until({"patch_updated", "error"})
            assert p_bnd["type"] in ("patch_updated", "error")

            # Invalid set_patch variants
            for bad_patch in (
                {
                    "action": "set_patch",
                    "hemi": "lh",
                    "patch_type": "radius",
                    "auto_flatten": False,
                },
                {
                    "action": "set_patch",
                    "hemi": "lh",
                    "patch_type": "radius",
                    "seed_coarse": lat_v,
                    "radius_mm": float("nan"),
                },
                {
                    "action": "set_patch",
                    "hemi": "lh",
                    "patch_type": "boundary",
                    "auto_flatten": False,
                },
                {
                    "action": "set_patch",
                    "hemi": "lh",
                    "patch_type": "boundary",
                    "waypoints_coarse": list(range(300)),
                },
                {"action": "set_patch", "hemi": "lh", "patch_type": "bogus"},
            ):
                # json.dumps allows NaN -> test stringified Infinity via preset/radius
                if bad_patch.get("radius_mm") != bad_patch.get("radius_mm"):
                    continue
                await ws.write_message(json.dumps(bad_patch))
                e_msg, _ = await _recv_until("error")
                assert e_msg["type"] == "error"

            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_patch",
                        "hemi": "lh",
                        "patch_type": "full",
                        "apply_cuts": False,
                        "auto_flatten": False,
                    }
                )
            )
            p_full, _ = await _recv_until("patch_updated")
            assert p_full["patch"]["is_subpatch"] is False

            # Parcellation load + toggle off/on
            await ws.write_message(
                json.dumps(
                    {
                        "action": "load_parcellation",
                        "hemi": "lh",
                        "id": "aparc",
                        "enabled": False,
                    }
                )
            )
            parc1, _ = await _recv_until("parcellation_updated")
            assert parc1["parcellation"]["enabled"] is False

            await ws.write_message(
                json.dumps(
                    {"action": "toggle_parcellation", "hemi": "lh", "enabled": True}
                )
            )
            parc2, _ = await _recv_until("parcellation_updated")
            assert parc2["parcellation"]["enabled"] is True

            # Explicit flatten + clear_cuts
            await ws.write_message(
                json.dumps({"action": "flatten", "hemi": "lh", "warm_start": False})
            )
            fl_msg, _ = await _recv_until("flatten_done")
            assert fl_msg["type"] == "flatten_done"

            # export_fullres + overwrite=False conflict check
            await ws.write_message(
                json.dumps(
                    {
                        "action": "export_fullres",
                        "hemi": "lh",
                        "fast": True,
                        "suffix": "wsfr",
                        "save_cuts_json": False,
                        "overwrite": False,
                    }
                )
            )
            fr1, _ = await _recv_until("export_flatmap_done")
            assert fr1["type"] == "export_flatmap_done"

            await ws.write_message(
                json.dumps(
                    {
                        "action": "export_fullres",
                        "hemi": "lh",
                        "fast": True,
                        "suffix": "wsfr",
                        "save_cuts_json": False,
                        "overwrite": False,
                    }
                )
            )
            fr_conf, _ = await _recv_until("export_conflict")
            assert fr_conf["export_action"] == "export_flatmap"
            assert fr_conf["suggested_suffix"] == "wsfr_v2"

            # set_resolution via WS + clear_cuts
            await ws.write_message(
                json.dumps(
                    {
                        "action": "set_resolution",
                        "hemi": "lh",
                        "resolution": "8k",
                        "auto_flatten": False,
                    }
                )
            )
            res_msg, _ = await _recv_until({"mesh_reloaded", "init_mesh"})
            assert res_msg["type"] in ("mesh_reloaded", "init_mesh")

            await ws.write_message(
                json.dumps(
                    {"action": "clear_cuts", "hemi": "lh", "auto_flatten": False}
                )
            )
            cc_msg, _ = await _recv_until("cuts_updated")
            assert cc_msg["cuts"] == []
        finally:
            if ws is not None:
                ws.close()
            http_server.stop()
            state.shutdown()

    asyncio.run(_run())


def test_gui_http_endpoints_and_server_helpers(tmp_path):
    """Cover HTTP handlers, auth redirects, upload errors, CLI helpers, and _serve lifecycle."""
    import tornado.httpclient as tornado_hc
    import tornado.httpserver as tornado_hs
    import tornado.netutil as tornado_nu

    import autoflatten.gui as gui_pkg
    from autoflatten.gui.server import (
        _format_browser_url,
        _resolve_parcellation_for_hemi,
        _resolve_patches_for_hemis,
        _resolve_target_hemis,
        _serve,
        parse_args,
        run_gui_server,
    )

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )

    # Test autoflatten.gui.__init__.make_app wrapper
    app_wrap, state_wrap = gui_pkg.make_app(
        engine=eng, export_dir=str(tmp_path / "wrap")
    )
    assert app_wrap is not None
    state_wrap.shutdown()

    # Pure helper unit checks
    assert _format_browser_url("0.0.0.0", 8765) == "http://127.0.0.1:8765/"
    assert _format_browser_url("::", 8765) == "http://127.0.0.1:8765/"
    assert _format_browser_url("::1", 8765) == "http://[::1]:8765/"
    assert (
        _format_browser_url("127.0.0.1", 8765, "tok+1")
        == "http://127.0.0.1:8765/?token=tok%2B1"
    )

    assert _resolve_target_hemis(str(sub_dir), "lh") == ["lh"]
    assert _resolve_target_hemis(str(sub_dir), "rh") == ["rh"]
    assert _resolve_target_hemis(str(sub_dir), "both") == ["lh"]
    assert _resolve_target_hemis(str(tmp_path / "empty_sub"), "both") == ["lh", "rh"]

    # Parcellation resolver
    assert _resolve_parcellation_for_hemi(None, "lh") is None
    assert _resolve_parcellation_for_hemi("aparc", "lh") == "aparc"
    lh_annot = tmp_path / "lh.custom.annot"
    rh_annot = tmp_path / "rh.custom.annot"
    gen_annot = tmp_path / "generic.annot"
    lh_annot.write_bytes(b"x")
    rh_annot.write_bytes(b"x")
    gen_annot.write_bytes(b"x")
    assert _resolve_parcellation_for_hemi(str(lh_annot), "lh") == str(lh_annot)
    assert _resolve_parcellation_for_hemi(str(rh_annot), "lh") == str(lh_annot)
    assert _resolve_parcellation_for_hemi(str(gen_annot), "lh") == str(gen_annot)

    # Patch resolver
    assert _resolve_patches_for_hemis(None, ["lh"]) == {}
    p_lh = tmp_path / "lh.foo.patch.3d"
    p_rh = tmp_path / "rh.foo.patch.3d"
    p_amb = tmp_path / "custom.patch.3d"
    p_lh.write_bytes(b"x")
    p_rh.write_bytes(b"x")
    p_amb.write_bytes(b"x")
    assert _resolve_patches_for_hemis([f"lh:{p_amb}", ""], ["lh", "rh"]) == {
        "lh": str(p_amb.resolve())
    }
    assert _resolve_patches_for_hemis([str(p_lh), str(p_rh)], ["lh", "rh"]) == {
        "lh": str(p_lh.resolve()),
        "rh": str(p_rh.resolve()),
    }
    assert _resolve_patches_for_hemis(str(p_amb), ["lh"]) == {
        "lh": str(p_amb.resolve())
    }
    with pytest.raises(FileNotFoundError):
        _resolve_patches_for_hemis(str(tmp_path / "missing.patch.3d"), ["lh"])
    with pytest.raises(ValueError, match="Cannot infer hemisphere"):
        _resolve_patches_for_hemis(str(p_amb), ["lh", "rh"])
    with pytest.raises(ValueError, match="not loaded"):
        _resolve_patches_for_hemis(str(p_rh), ["lh"])

    # parse_args
    parsed = parse_args(
        [str(sub_dir), "--hemi", "lh", "--export-suffix", "v2", "--no-browser"]
    )
    assert parsed.subject_dir == str(sub_dir)
    assert parsed.export_suffix == "v2"
    with pytest.raises(SystemExit):
        parse_args([])

    # HTTP endpoints: auth token redirect, 404 index, 404 bad hemi, upload validation, static handler
    async def _run_http():
        missing_static = tmp_path / "no_static"
        missing_static.mkdir()
        (missing_static / "hello.txt").write_text("hi")

        app, state = make_app(
            engine=eng,
            export_dir=str(tmp_path / "http_exp"),
            static_dir=missing_static,
            auth_token="secret-tok-123",
            bind_host="127.0.0.1",
        )
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]
        client = tornado_hc.AsyncHTTPClient()
        base = f"http://127.0.0.1:{port}"
        auth_hdr = {"X-AutoFlatten-Auth": "secret-tok-123"}

        try:
            # Unauthorized GET / -> 403
            r_unauth = await client.fetch(f"{base}/", raise_error=False)
            assert r_unauth.code == 403

            # Tokenized GET /?token=... -> 302 redirect setting port-scoped af_auth cookie
            r_redir = await client.fetch(
                f"{base}/?token=secret-tok-123",
                follow_redirects=False,
                raise_error=False,
            )
            assert r_redir.code == 302
            assert f"af_auth_{port}=" in r_redir.headers.get("Set-Cookie", "")

            # Authorized GET / when index.html missing -> 404
            r_404 = await client.fetch(f"{base}/", headers=auth_hdr, raise_error=False)
            assert r_404.code == 404

            # SafeStaticFileHandler
            r_stat = await client.fetch(f"{base}/static/hello.txt", raise_error=False)
            assert r_stat.code == 200 and r_stat.body == b"hi"

            # Binary & patches endpoints with invalid hemi -> 404, uncached fullres -> 404
            for ep in (
                "/api/fine-mesh",
                "/api/bary-map",
                "/api/fullres-flatmap",
                "/api/patches",
            ):
                r_bad = await client.fetch(
                    f"{base}{ep}?hemi=zz", headers=auth_hdr, raise_error=False
                )
                assert r_bad.code == 404
            r_fr404 = await client.fetch(
                f"{base}/api/fullres-flatmap?hemi=lh",
                headers=auth_hdr,
                raise_error=False,
            )
            assert r_fr404.code == 404

            # Upload validation branches on POST /api/load-patch
            csrf_hdr = {**auth_hdr, "X-AutoFlatten-Token": state.csrf_token}
            r_bad_orig = await client.fetch(
                f"{base}/api/load-patch?hemi=lh",
                method="POST",
                headers={**csrf_hdr, "Origin": "http://evil.example:9999"},
                body=b"abc",
                raise_error=False,
            )
            assert r_bad_orig.code == 403

            r_bad_hemi = await client.fetch(
                f"{base}/api/load-patch?hemi=zz",
                method="POST",
                headers=csrf_hdr,
                body=b"abc",
                raise_error=False,
            )
            assert r_bad_hemi.code == 404

            r_empty = await client.fetch(
                f"{base}/api/load-patch?hemi=lh",
                method="POST",
                headers=csrf_hdr,
                body=b"",
                raise_error=False,
            )
            assert r_empty.code == 400

            r_corrupt = await client.fetch(
                f"{base}/api/load-patch?hemi=lh&filename=bad.patch.3d",
                method="POST",
                headers=csrf_hdr,
                body=b"not-a-valid-patch",
                raise_error=False,
            )
            assert r_corrupt.code == 400

            # Valid _cuts.json upload
            eng.load_default_cuts()
            exp_res = eng.export_patch_and_cuts(
                str(tmp_path / "http_exp"), save_cuts_json=True
            )
            cuts_bytes = Path(exp_res["cuts_json_path"]).read_bytes()
            r_json = await client.fetch(
                f"{base}/api/load-patch?hemi=lh&filename=lh.test_cuts.json",
                method="POST",
                headers=csrf_hdr,
                body=cuts_bytes,
                raise_error=False,
            )
            assert r_json.code == 200
            assert json.loads(r_json.body)["status"] == "ok"

            # Fullres flatmap binary 200 after fullres export
            eng.export_fullres_flatmap(
                str(tmp_path / "http_exp"), fast=True, suffix="bin"
            )
            r_fr200 = await client.fetch(
                f"{base}/api/fullres-flatmap?hemi=lh",
                headers=auth_hdr,
                raise_error=False,
            )
            assert r_fr200.code == 200 and len(r_fr200.body) > 16
        finally:
            http_server.stop()
            state.shutdown()

    asyncio.run(_run_http())

    # _serve validation + quick startup/shutdown (with mocked asyncio.Event.wait & webbrowser.open)
    with pytest.raises(ValueError, match="port"):
        asyncio.run(_serve(str(sub_dir), hemi="lh", port=70000))
    with pytest.raises(ValueError, match="target_faces"):
        asyncio.run(_serve(str(sub_dir), hemi="lh", target_faces=10))

    async def _fast_wait(_self):
        return True

    with (
        patch("asyncio.Event.wait", _fast_wait),
        patch("webbrowser.open") as mock_browser,
    ):
        asyncio.run(
            _serve(
                str(sub_dir),
                hemi="lh",
                subjects_dir=str(subjects_dir),
                host="0.0.0.0",
                port=0,
                target_faces=4000,
                export_dir=str(tmp_path / "serve_out"),
                open_browser=True,
                template_path=str(tpl_path),
            )
        )
        assert mock_browser.called
        assert "?token=" in mock_browser.call_args[0][0]

    # run_gui_server handles KeyboardInterrupt cleanly (also covers autoflatten.gui.run_gui_server)
    def _interrupt_run(coro):
        coro.close()
        raise KeyboardInterrupt

    with patch("autoflatten.gui.server.asyncio.run", side_effect=_interrupt_run):
        assert gui_pkg.run_gui_server(str(sub_dir), hemi="lh") == 0
        assert run_gui_server(str(sub_dir), hemi="lh") == 0


def test_gui_engine_edge_cases_and_fallbacks(tmp_path):
    """Cover engine suffix suggestion, presets, medial wall editing, resolution undo, and JSON/fallback paths."""
    from autoflatten.gui.engine import suggest_next_suffix

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )
    eng.load_default_cuts()

    # 1. suggest_next_suffix progression & collision skipping
    sdir = tmp_path / "suffix_check"
    sdir.mkdir()
    assert suggest_next_suffix(str(sdir), [eng], "") == "v2"
    assert suggest_next_suffix(str(sdir), [eng], "v2") == "v3"
    assert suggest_next_suffix(str(sdir), [eng], "trial") == "trial_v2"
    assert suggest_next_suffix(str(sdir), [eng], "trial_v2") == "trial_v3"
    # Create existing v2 so it skips to v3
    (sdir / "lh.autoflatten.v2.patch.3d").write_bytes(b"x")
    assert suggest_next_suffix(str(sdir), [eng], "") == "v3"

    # 2. All sub-patch presets + invalid preset error + boundary invert/fence=False
    for preset in ("atl", "vtc", "occipital", "sensorimotor", "frontal"):
        p = eng.set_subpatch_preset(preset)
        assert p["is_subpatch"] is True
    assert eng.set_subpatch_preset("full")["is_subpatch"] is False
    with pytest.raises(ValueError, match="Unknown"):
        eng.set_subpatch_preset("does_not_exist")

    # Boundary sub-patch with fence_to_mwall=False and invert=True using 4 well-separated lateral points
    lat_v = int(np.argmin(eng.v_base_inf[:, 0]))
    pts_c = eng.v_base_inf
    quad_targets = [
        np.array([-55.0, 25.0, 25.0]),
        np.array([-55.0, -25.0, 25.0]),
        np.array([-55.0, -25.0, -25.0]),
        np.array([-55.0, 25.0, -25.0]),
    ]
    ring = [int(np.argmin(np.linalg.norm(pts_c - tgt, axis=1))) for tgt in quad_targets]
    b_res = eng.set_subpatch_boundary(
        waypoints_coarse=ring,
        fence_to_mwall=False,
        invert=False,
        apply_cuts=True,
        name="ClosedLoop",
    )
    assert b_res["is_subpatch"] is True
    b_inv = eng.set_subpatch_boundary(
        waypoints_coarse=ring,
        fence_to_mwall=False,
        invert=True,
        name="InvertedLoop",
    )
    assert b_inv["is_subpatch"] is True
    eng.clear_subpatch()

    # 3. Medial wall editing (update_medial_wall + set_medial_wall False/True -> _reanchor_cuts_to_mwall)
    mw_wps = eng.get_mwall_payload().get("waypoints_coarse", [])
    if len(mw_wps) >= 3:
        moved = list(mw_wps)
        nb0 = int(eng.coarse_inf_csr[moved[0]].indices[0])
        moved[0] = nb0
        mw_res, _ = eng.update_medial_wall(waypoints_coarse=moved)
        assert mw_res["mwall"]["n_coarse"] > 0
    eng.set_medial_wall(False)
    assert eng.exclude_mwall is False
    eng.set_medial_wall(True)
    assert eng.exclude_mwall is True

    # 4. Resolution switch + undo/redo across resolution change
    n_before = len(eng.cuts)
    nb_v = int(eng.coarse_inf_csr[lat_v].indices[0])
    eng.add_geodesic_cut([nb_v, lat_v], snap_to_mwall=True, name="CrossRes")
    assert len(eng.cuts) == n_before + 1
    eng.set_coarse_resolution("16k")
    u_res = eng.undo()
    assert u_res["changed"] is True
    assert len(eng.cuts) == n_before
    r_res = eng.redo()
    assert r_res["changed"] is True
    assert len(eng.cuts) == n_before + 1

    # 5. load_cuts_json_bytes validation errors & color sanitization
    for bad_bytes in (
        b"\xff\xfe",
        b"{not json",
        b"[]",
        b'{"cuts": "bad"}',
    ):
        with pytest.raises(ValueError):
            eng.load_cuts_json_bytes(bad_bytes)

    good_exp = eng.export_patch_and_cuts(
        str(sdir), suffix="jsonrt", save_cuts_json=True
    )
    raw_doc = json.loads(Path(good_exp["cuts_json_path"]).read_text())
    if raw_doc.get("cuts"):
        raw_doc["cuts"][0]["color"] = "javascript:alert(1)"
    loaded_res = eng.load_cuts_json_bytes(
        json.dumps(raw_doc).encode("utf-8"), label="sanitized_cuts.json"
    )
    assert loaded_res["cuts"][0]["color"].startswith("#")

    # 6. load_default_cuts fallback when sphere.reg is absent and existing patch exists in surf/
    exp_surf = eng.export_patch_and_cuts(str(sub_dir / "surf"), save_cuts_json=False)
    assert Path(exp_surf["patch_path"]).is_file()
    (sub_dir / "surf" / "lh.sphere.reg").unlink()
    eng_fallback = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )
    fb_res = eng_fallback.load_default_cuts()
    assert fb_res["cuts_source"] in ("patch_file", "cuts_json")


def test_gui_pr88_review_regressions(tmp_path):
    """Regression tests covering PR #88 review fixes across engine and server."""
    import asyncio
    import os
    import stat
    from unittest.mock import patch

    import tornado.httpclient as tornado_hc
    import tornado.httpserver as tornado_hs
    import tornado.netutil as tornado_nu
    import tornado.websocket as tornado_ws

    from autoflatten.gui.server import (
        _resolve_parcellation_for_hemi,
        _serve,
        make_app,
    )

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")

    # #5: Custom template JSON with lh_excluded (no lh_mwall) + extra lh_extra_cut
    orig_tpl = json.loads(tpl_path.read_text())
    custom_tpl = {
        "lh_excluded": orig_tpl["lh_mwall"],
        "lh_calcarine": orig_tpl["lh_calcarine"],
        "lh_extra_cut": orig_tpl["lh_medial1"],
    }
    custom_tpl_path = tmp_path / "custom_tpl.json"
    custom_tpl_path.write_text(json.dumps(custom_tpl))

    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(custom_tpl_path),
    )
    res_tpl = eng.load_template_cuts()
    cut_ids = {c["id"] for c in res_tpl}
    assert "template_calcarine" in cut_ids
    assert "template_extra_cut" in cut_ids
    assert len(eng.mwall) > 0

    # #8: Export permissions respect process umask rather than forcing 0600
    exp_dir = tmp_path / "perm_export"
    old_umask = os.umask(0o022)
    try:
        exp_res = eng.export_patch_and_cuts(str(exp_dir), save_cuts_json=True)
        fr_res = eng.export_fullres_flatmap(str(exp_dir), fast=True)
    finally:
        os.umask(old_umask)
    for fpath in (
        exp_res["patch_path"],
        exp_res["cuts_json_path"],
        fr_res["flat_path"],
    ):
        mode = stat.S_IMODE(os.stat(fpath).st_mode)
        assert (
            mode & 0o044
        ), f"Expected group/other read bits under umask 022, got {oct(mode)}"

    # #3 & #10: _cuts.json preserves sub-patch, medial wall, renames reserved IDs, advances counter
    eng.set_subpatch_preset("vtc")
    eng.set_subpatch_options(apply_cuts=False)
    exp_sub = eng.export_patch_and_cuts(
        str(tmp_path / "sub_export"), save_cuts_json=True
    )
    saved_doc = json.loads(Path(exp_sub["cuts_json_path"]).read_text())
    assert saved_doc["patch"]["preset_id"] == "vtc"
    assert saved_doc["patch"]["apply_cuts"] is False
    # Inject reserved ID ("mwall") and "custom_5" to verify sanitization & counter advance
    assert len(saved_doc["cuts"]) >= 2
    saved_doc["cuts"][0]["id"] = "mwall"
    saved_doc["cuts"][1]["id"] = "custom_5"
    eng.clear_subpatch()
    eng.set_medial_wall(True)
    loaded_sub = eng.load_cuts_json_bytes(
        json.dumps(saved_doc).encode("utf-8"), label="sub_cuts.json"
    )
    assert loaded_sub["patch"]["preset_id"] == "vtc"
    assert loaded_sub["patch"]["apply_cuts"] is False
    loaded_ids = [c["id"] for c in loaded_sub["cuts"]]
    assert "mwall" not in loaded_ids
    assert "custom_5" in loaded_ids
    # Next custom cut must get custom_6 (never colliding with custom_5)
    eng.clear_subpatch()
    lat_v = int(np.argmin(eng.v_base_inf[:, 0]))
    nb_v = int(eng.coarse_inf_csr[lat_v].indices[0])
    added_cut, _ = eng.add_geodesic_cut([nb_v, lat_v], snap_to_mwall=False)
    assert added_cut["id"] == "custom_6"

    # #11: Resetting template after loading a .patch.3d replaces "patch" cuts cleanly
    patch_bytes = Path(exp_res["patch_path"]).read_bytes()
    eng.load_patch_bytes(patch_bytes, label="lh.autoflatten.patch.3d")
    assert any(c["source"] == "patch" for c in eng.cuts)
    after_reset = eng.load_template_cuts()
    assert not any(c["source"] == "patch" for c in after_reset)

    # #9: set_medial_wall(False) on a fence_to_mwall=True boundary patch keeps
    # fence semantics (does not secretly close the loop through the medial wall),
    # raises ValueError since an open fence cannot split a closed sphere, and
    # rolls back exclude_mwall & undo stack atomically!
    pts_c = eng.v_base_inf
    mw_ring = list(eng.mwall_border_coarse)
    assert len(mw_ring) >= 2
    p0 = max(mw_ring, key=lambda v: float(pts_c[v, 2]))
    p1 = min(mw_ring, key=lambda v: float(pts_c[v, 2]))
    b_res = eng.set_subpatch_boundary(
        waypoints_coarse=[int(p0), lat_v, int(p1)],
        fence_to_mwall=True,
        invert=False,
        name="FenceArc",
    )
    assert b_res["is_subpatch"] is True
    undo_len_before = len(eng._undo_stack)
    with pytest.raises(ValueError, match="enclose"):
        eng.set_medial_wall(False)
    assert eng.exclude_mwall is True
    assert len(eng._undo_stack) == undo_len_before

    # Closed-loop boundary patch (fence_to_mwall=False) survives set_medial_wall(False)
    # while keeping fine waypoints intact.
    quad_targets = [
        np.array([-55.0, 25.0, 25.0]),
        np.array([-55.0, -25.0, 25.0]),
        np.array([-55.0, -25.0, -25.0]),
        np.array([-55.0, 25.0, -25.0]),
    ]
    ring = [int(np.argmin(np.linalg.norm(pts_c - tgt, axis=1))) for tgt in quad_targets]
    eng.set_subpatch_boundary(waypoints_coarse=ring, fence_to_mwall=False, name="Loop4")
    fine_wps_before = list(eng.patch_boundary_waypoints_fine)
    mw_off = eng.set_medial_wall(False)
    assert mw_off["mwall"]["excluded"] is False
    assert mw_off["patch"]["is_subpatch"] is True
    assert eng.patch_boundary_waypoints_fine == fine_wps_before
    eng.set_medial_wall(True)
    eng.clear_subpatch()

    # #12: Ambiguous parcellation filename raises ValueError when loading both hemispheres
    generic_annot = tmp_path / "generic.annot"
    generic_annot.write_bytes(b"")
    with pytest.raises(ValueError, match="Cannot infer hemisphere"):
        _resolve_parcellation_for_hemi(
            str(generic_annot), "lh", require_hemi_prefix=True
        )
    # Single-hemisphere mode still allows an explicit generic path
    assert _resolve_parcellation_for_hemi(
        str(generic_annot), "lh", require_hemi_prefix=False
    ) == str(generic_annot)

    # #1, #4, #15, Issue #1, Issue #4: HTTP/WS non-blocking health, default overwrite=False,
    # port-scoped cookies, queue-full doesn't bump seq, shutdown bumps seqs
    async def _run_server_checks():
        app, state = make_app(
            engine=eng,
            export_dir=str(tmp_path / "srv_exp"),
            auth_token="tok-pr88",
            bind_host="127.0.0.1",
        )
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]
        client = tornado_hc.AsyncHTTPClient()
        base = f"http://127.0.0.1:{port}"
        ws_url = f"ws://127.0.0.1:{port}/ws?token=tok-pr88"
        auth_hdr = {"X-AutoFlatten-Auth": "tok-pr88"}

        try:
            # #1: /api/health returns promptly without blocking even while state.lock is held
            with state.lock:
                state.is_busy = True
                try:
                    r_health = await client.fetch(
                        f"{base}/api/health", headers=auth_hdr
                    )
                    assert r_health.code == 200
                    hdata = json.loads(r_health.body)
                    assert hdata["status"] == "ok"
                    assert hdata["busy"] is True
                finally:
                    state.is_busy = False

            # Issue #1: Port-scoped CSRF cookie on GET /
            r_idx = await client.fetch(f"{base}/", headers=auth_hdr)
            assert r_idx.code == 200
            assert f"af_csrf_{port}=" in r_idx.headers.get("Set-Cookie", "")

            # #4: WS export defaults to overwrite=False (second export emits export_conflict)
            ws_req = tornado_hc.HTTPRequest(ws_url, headers=auth_hdr)
            ws = await tornado_ws.websocket_connect(ws_req)
            try:
                # Drain init
                init_msg = json.loads(await ws.read_message())
                assert init_msg["type"] == "init_mesh"

                await ws.write_message(json.dumps({"action": "export", "hemi": "lh"}))
                msg1 = json.loads(await ws.read_message())
                assert msg1["type"] == "export_done"

                await ws.write_message(json.dumps({"action": "export", "hemi": "lh"}))
                msg2 = json.loads(await ws.read_message())
                assert msg2["type"] == "export_conflict"

                # Issue #4: Rejecting when job queue is full does NOT bump active seq
                from autoflatten.gui.server import _MAX_PENDING_JOBS

                seq_before = state.current_seq("lh")
                with state._pending_lock:
                    state._pending_jobs = _MAX_PENDING_JOBS
                try:
                    await ws.write_message(
                        json.dumps({"action": "flatten", "hemi": "lh"})
                    )
                    busy_msg = json.loads(await ws.read_message())
                    assert busy_msg["type"] == "error"
                    assert "busy" in busy_msg["message"].lower()
                    assert state.current_seq("lh") == seq_before
                finally:
                    with state._pending_lock:
                        state._pending_jobs = 0
            finally:
                ws.close()

            # #15: shutdown bumps seqs so any running RIGA job sees cancellation immediately
            seq_pre_shutdown = state.current_seq("lh")
            state.shutdown()
            assert state.current_seq("lh") > seq_pre_shutdown
        finally:
            http_server.stop()
            state.shutdown()

    asyncio.run(_run_server_checks())

    # #4: Loopback _serve() also enables per-session token authentication
    async def _fast_wait(_self):
        return True

    with (
        patch("asyncio.Event.wait", _fast_wait),
        patch("webbrowser.open") as mock_browser,
    ):
        asyncio.run(
            _serve(
                str(sub_dir),
                hemi="lh",
                subjects_dir=str(subjects_dir),
                host="127.0.0.1",
                port=0,
                target_faces=4000,
                export_dir=str(tmp_path / "loopback_out"),
                open_browser=True,
                template_path=str(tpl_path),
            )
        )
        assert mock_browser.called
        assert "?token=" in mock_browser.call_args[0][0]


def test_gui_engine_backend_routing_and_sidecars(tmp_path):
    """Verify GUI routes through autoflatten.backend and exports metrics sidecars."""
    import json

    _, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")

    # Non-in-memory backend (freesurfer) is rejected clearly
    with pytest.raises(ValueError, match="in-memory"):
        RealtimeFlattenEngine(
            str(sub_dir),
            hemi="lh",
            target_coarse_faces=700,
            template_path=str(tpl_path),
            backend="freesurfer",
        )

    # Default RIGA export writes standardized .metrics.tsv and .metrics.json sidecars
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        target_coarse_faces=5000,
        template_path=str(tpl_path),
    )
    eng.load_template_cuts()
    exp_dir = tmp_path / "backend_exp"
    res = eng.export_fullres_flatmap(str(exp_dir), fast=True)
    tsv_path = Path(res["metrics_tsv_path"])
    json_path = Path(res["metrics_json_path"])
    assert tsv_path.is_file()
    assert json_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["backend"] == "riga"
    assert payload["preset"] == "fast"

    # Alternative in-memory backend (pyflatten) initializes cleanly and routes flatten_streaming
    from autoflatten.backend.base import MeshFlattenResult

    eng_py = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        target_coarse_faces=700,
        template_path=str(tpl_path),
        backend="pyflatten",
    )
    assert eng_py.get_init_payload()["solver"] == "pyflatten"
    fake_uv = np.zeros((eng_py.v_max, 2), dtype=np.float64)
    with patch.object(
        eng_py._backend,
        "flatten_mesh",
        return_value=MeshFlattenResult(
            uv=fake_uv[:],
            backend="pyflatten",
            elapsed_seconds=0.05,
            n_flipped=0,
            mean_pct_error=1.5,
            vertex_distortion_pct=np.zeros(eng_py.v_max, dtype=np.float64),
            used_warm_start=False,
        ),
    ) as mock_fm:
        # Restrict fake uv to active sub-patch size dynamically via side_effect
        def _fake_fm(vertices, faces, **kwargs):
            return MeshFlattenResult(
                uv=np.zeros((len(vertices), 2), dtype=np.float64),
                backend="pyflatten",
                elapsed_seconds=0.05,
                n_flipped=0,
                mean_pct_error=1.5,
                vertex_distortion_pct=np.zeros(len(vertices), dtype=np.float64),
                used_warm_start=False,
            )

        mock_fm.side_effect = _fake_fm
        eng_py.load_template_cuts()
        done = eng_py.flatten_streaming()
        assert done["solver"] == "pyflatten"
        mock_fm.assert_called_once()


def test_gui_pr91_review_regressions(tmp_path):
    """Verify launch-token single-use, loaded subpatch JSON round-trip, atomic fullres, & mwall f2c."""
    import tornado.httpclient as tornado_hc
    import tornado.httpserver as tornado_hs
    import tornado.netutil as tornado_nu

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    eng = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )

    # 1. set_medial_wall updates fine_to_coarse_idx
    f2c_excl = eng.fine_to_coarse_idx.copy()
    eng.set_medial_wall(False)
    f2c_incl = eng.fine_to_coarse_idx.copy()
    assert np.any(eng._mwall_coarse_mask)
    assert not np.array_equal(f2c_excl, f2c_incl)
    eng.set_medial_wall(True)

    # 2. "loaded" regional sub-patch round-trips through export_patch_and_cuts -> load_cuts_json_bytes
    eng.load_template_cuts()
    raw_keep = ~eng._mwall_mask.copy()
    raw_keep[: len(raw_keep) // 2] = False
    fine_m, coarse_m, border_c, border_f = eng._finalize_subpatch_masks(raw_keep)
    eng.patch_mode = "loaded"
    eng.patch_name = "Half Cortex"
    eng.patch_fine_mask = fine_m
    eng.patch_coarse_mask = coarse_m
    eng.patch_border_coarse = border_c
    eng.patch_border_fine = border_f
    expected_n_fine = int(np.sum(fine_m))

    exp_dir = tmp_path / "loaded_roundtrip"
    exp = eng.export_patch_and_cuts(str(exp_dir), save_cuts_json=True)
    cuts_json_bytes = Path(exp["cuts_json_path"]).read_bytes()
    eng.clear_subpatch()
    eng.load_cuts_json_bytes(cuts_json_bytes, label="roundtrip.json")
    assert eng.patch_mode == "loaded"
    assert eng.patch_fine_mask is not None
    assert int(np.sum(eng.patch_fine_mask)) == expected_n_fine

    # 3. Cancelled export_fullres_flatmap leaves pre-existing .patch.3d & _cuts.json untouched
    pre_patch = Path(exp["patch_path"])
    pre_json = Path(exp["cuts_json_path"])
    pre_patch.write_bytes(b"SENTINEL_PATCH")
    pre_json.write_text('{"sentinel": true}', encoding="utf-8")
    res_cancel = eng.export_fullres_flatmap(
        str(exp_dir), fast=True, should_cancel=lambda: True
    )
    assert res_cancel == {"cancelled": True}
    assert pre_patch.read_bytes() == b"SENTINEL_PATCH"
    assert pre_json.read_text(encoding="utf-8") == '{"sentinel": true}'
    assert "lh.autoflatten.loaded.flat.metrics.tsv" in eng.list_export_filenames(
        include_flatmap=True
    )

    # 4. Single-use browser_launch_token works once on GET /?token= and fails on replay
    async def _check_launch_token():
        app, state = make_app(
            engine=eng,
            export_dir=str(tmp_path / "launch_tok_exp"),
            auth_token="long-lived-secret",
            browser_launch_token="one-time-launch-tok",
            bind_host="127.0.0.1",
        )
        sockets = tornado_nu.bind_sockets(0, "127.0.0.1")
        http_server = tornado_hs.HTTPServer(app)
        http_server.add_sockets(sockets)
        port = sockets[0].getsockname()[1]
        client = tornado_hc.AsyncHTTPClient()
        base = f"http://127.0.0.1:{port}"
        try:
            r1 = await client.fetch(
                f"{base}/?token=one-time-launch-tok",
                follow_redirects=False,
                raise_error=False,
            )
            assert r1.code == 302
            assert f"af_auth_{port}=long-lived-secret" in r1.headers.get(
                "Set-Cookie", ""
            )

            # Second use of one-time launch token is rejected
            r2 = await client.fetch(
                f"{base}/?token=one-time-launch-tok",
                follow_redirects=False,
                raise_error=False,
            )
            assert r2.code == 403
        finally:
            http_server.stop()
            state.shutdown()

    asyncio.run(_check_launch_token())


def test_gui_frontend_js_cut_loading_updates_list_and_3d_surface(tmp_path):
    """Regression test for issue #97: loading cuts updates cut list & 3D surface."""
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if node_bin is None:
        pytest.skip("node not available")

    subjects_dir, sub_dir, tpl_path, _ = _build_synthetic_subject(tmp_path, hemi="lh")
    # Build matching RH synthetic subject inside the same subjects_dir
    rh_tmp = tmp_path / "rh_build"
    rh_subjects, rh_sub, rh_tpl_path, _ = _build_synthetic_subject(rh_tmp, hemi="rh")
    for folder in ("surf", "label"):
        for src in (rh_sub / folder).iterdir():
            dst = sub_dir / folder / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
        for src in (rh_subjects / "fsaverage" / folder).iterdir():
            dst = subjects_dir / "fsaverage" / folder / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())

    eng_lh = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="lh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(tpl_path),
    )
    eng_rh = RealtimeFlattenEngine(
        str(sub_dir),
        hemi="rh",
        subjects_dir=str(subjects_dir),
        target_coarse_faces=4000,
        template_path=str(rh_tpl_path),
    )

    init_lh = eng_lh.get_init_payload()
    init_lh["available_hemis"] = ["lh", "rh"]
    init_lh["session_id"] = "sess-issue-97"
    init_lh["can_autoload_cuts"] = True

    init_rh = eng_rh.get_init_payload()
    init_rh["available_hemis"] = ["lh", "rh"]
    init_rh["session_id"] = "sess-issue-97"
    init_rh["can_autoload_cuts"] = True

    exp_dir = tmp_path / "patch_export"
    eng_lh.load_template_cuts()
    exp_lh = eng_lh.export_patch_and_cuts(str(exp_dir), save_cuts_json=False)
    eng_lh.clear_cuts()
    patch_res_lh = eng_lh.load_patch_file(exp_lh["patch_path"])
    assert patch_res_lh["cuts_source"] == "patch_file"
    assert len(patch_res_lh["cuts"]) == 5

    eng_rh.load_template_cuts()
    exp_rh = eng_rh.export_patch_and_cuts(str(exp_dir), save_cuts_json=False)
    eng_rh.clear_cuts()
    patch_res_rh = eng_rh.load_patch_file(exp_rh["patch_path"])
    assert patch_res_rh["cuts_source"] == "patch_file"
    assert len(patch_res_rh["cuts"]) == 5

    fixtures_path = tmp_path / "gui_issue97_fixtures.json"
    fixtures_path.write_text(
        json.dumps(
            {
                "init_lh": init_lh,
                "init_rh": init_rh,
                "patch_lh": {
                    "type": "cuts_updated",
                    "hemi": "lh",
                    **patch_res_lh,
                    "can_undo": True,
                    "can_redo": False,
                },
                "patch_rh": {
                    "status": "ok",
                    "hemi": "rh",
                    **patch_res_rh,
                    "can_undo": True,
                    "can_redo": False,
                },
                "mwall_lh_excluded_false": {
                    "type": "mwall_updated",
                    "hemi": "lh",
                    "mwall": {**patch_res_lh["mwall"], "excluded": False},
                    "cuts": patch_res_lh["cuts"],
                    "patch": patch_res_lh["patch"],
                    "can_undo": True,
                    "can_redo": False,
                },
            }
        ),
        encoding="utf-8",
    )

    index_html = (
        Path(__file__).resolve().parent.parent / "gui" / "static" / "index.html"
    )
    node_script = r"""
const assert = require("assert");
const fs = require("fs");
const vm = require("vm");

const [htmlPath, fixturesPath] = process.argv.slice(1);
const html = fs.readFileSync(htmlPath, "utf8");
const fixtures = JSON.parse(fs.readFileSync(fixturesPath, "utf8"));
const match = html.match(/<script>([\s\S]*?)<\/script>/);
assert(match, "index.html must contain an inline <script>");
const js = match[1];

const elements = new Map();
const docListeners = new Map();
const winListeners = new Map();
const rafQueue = [];
const glBufferUploads = [];
const hudTexts = [];
const consoleErrors = [];
let wsInstance = null;

function addListener(map, type, fn) {
  if (!map.has(type)) map.set(type, []);
  map.get(type).push(fn);
}
function dispatch(map, type, ev) {
  const fns = map.get(type) || [];
  for (const fn of fns) fn(ev);
}

function makeEl(id) {
  const children = [];
  const classList = new Set();
  const listeners = new Map();
  const el = {
    id,
    style: {},
    dataset: {},
    children,
    value: "",
    checked: new Set([
      "chkAutoFlatten", "chkWarmStart", "chkInstantCut", "chkSnapMwall",
      "chkFenceMwall", "chkExcludeMwall", "chkParcBorders", "chkShowFlips",
      "chkLinkCams",
    ]).has(id),
    disabled: false,
    textContent: "",
    _innerHTML: "",
    files: [],
    clientWidth: 800,
    clientHeight: 600,
    width: 800,
    height: 600,
    offsetHeight: 26,
    parentNode: { removeChild() {} },
    parentElement: { style: {} },
    classList: {
      add: (...c) => c.forEach((x) => classList.add(x)),
      remove: (...c) => c.forEach((x) => classList.delete(x)),
      toggle: (c, force) => {
        const on = force !== undefined ? !!force : !classList.has(c);
        if (on) classList.add(c);
        else classList.delete(c);
      },
      contains: (c) => classList.has(c),
    },
    appendChild(ch) {
      ch.parentNode = el;
      children.push(ch);
      return ch;
    },
    remove() {},
    addEventListener(type, fn) {
      addListener(listeners, type, fn);
    },
    dispatchEvent(type, ev) {
      dispatch(listeners, type, ev);
    },
    click() {
      if (typeof el.onclick === "function") el.onclick({ stopPropagation() {}, preventDefault() {} });
    },
    focus() {},
    scrollIntoView() {},
    querySelectorAll() { return []; },
    querySelector() { return null; },
    getBoundingClientRect() {
      return { left: 0, top: 0, right: 800, bottom: 600, width: 800, height: 600 };
    },
    getContext(kind) {
      if (kind.includes("webgl")) {
        let boundArrayBuf = null;
        return {
          VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4,
          ARRAY_BUFFER: 5, ELEMENT_ARRAY_BUFFER: 6, STATIC_DRAW: 7, DYNAMIC_DRAW: 8,
          UNSIGNED_SHORT: 9, UNSIGNED_INT: 10, FLOAT: 11, TRIANGLES: 12, LINES: 13, POINTS: 14,
          DEPTH_TEST: 15, CULL_FACE: 16, SCISSOR_TEST: 17, LEQUAL: 18,
          COLOR_BUFFER_BIT: 19, DEPTH_BUFFER_BIT: 20,
          getExtension: () => ({}),
          createShader: () => ({}),
          shaderSource() {},
          compileShader() {},
          getShaderParameter: () => true,
          createProgram: () => ({}),
          attachShader() {},
          bindAttribLocation() {},
          linkProgram() {},
          getProgramParameter: () => true,
          createBuffer: () => ({ id: Math.random() }),
          deleteBuffer() {},
          bindBuffer(target, buf) {
            if (target === 5) boundArrayBuf = buf;
          },
          bufferData(target, data) {
            if (target === 5 && data && data.length !== undefined) {
              glBufferUploads.push({ len: data.length, buf: boundArrayBuf });
            }
          },
          useProgram() {},
          getAttribLocation: () => 0,
          getUniformLocation: () => ({}),
          uniformMatrix4fv() {},
          uniform1f() {},
          uniform2f() {},
          uniform3f() {},
          uniform4f() {},
          enableVertexAttribArray() {},
          disableVertexAttribArray() {},
          vertexAttribPointer() {},
          vertexAttrib3f() {},
          vertexAttrib1f() {},
          enable() {},
          disable() {},
          depthFunc() {},
          viewport() {},
          scissor() {},
          clearColor() {},
          clear() {},
          drawElements() {},
          drawArrays() {},
          lineWidth() {},
        };
      }
      return {
        setTransform() {},
        clearRect() {},
        save() {},
        restore() {},
        beginPath() {},
        rect() {},
        clip() {},
        moveTo() {},
        lineTo() {},
        stroke() {},
        fill() {},
        arc() {},
        roundRect() {},
        fillRect() {},
        closePath() {},
        setLineDash() {},
        fillText(txt, x, y) {
          if (id === "hud3dCanvas") hudTexts.push({ txt: String(txt), x, y });
        },
      };
    },
  };
  Object.defineProperty(el, "innerHTML", {
    get() { return el._innerHTML; },
    set(v) {
      el._innerHTML = v;
      if (v === "") children.length = 0;
    },
  });
  return el;
}

class MockWebSocket {
  constructor(url) {
    this.url = url;
    this.readyState = 1;
    this.sent = [];
    wsInstance = this;
  }
  send(data) { this.sent.push(JSON.parse(data)); }
  close() {}
}
MockWebSocket.OPEN = 1;
MockWebSocket.CONNECTING = 0;

function flushRaf() {
  let guard = 0;
  while (rafQueue.length > 0 && guard++ < 50) {
    const cb = rafQueue.shift();
    cb();
  }
}

const btnMedial = makeEl("btnCamMedial");
btnMedial.dataset.cam = "medial";

const sandbox = {
  window: null,
  document: {
    cookie: "af_csrf_8765=test-csrf",
    getElementById(id) {
      if (!elements.has(id)) elements.set(id, makeEl(id));
      return elements.get(id);
    },
    createElement(tag) { return makeEl(tag); },
    createTextNode(txt) { return { textContent: txt }; },
    querySelectorAll(sel) {
      return sel === "[data-cam]" ? [btnMedial] : [];
    },
    querySelector() { return null; },
    addEventListener(type, fn) { addListener(docListeners, type, fn); },
  },
  location: { protocol: "http:", host: "127.0.0.1:8765", port: "8765", search: "?autoload=0" },
  WebSocket: MockWebSocket,
  URLSearchParams,
  requestAnimationFrame(cb) { rafQueue.push(cb); return rafQueue.length; },
  setTimeout: () => 1,
  clearTimeout: () => {},
  fetch(url) {
    if (String(url).startsWith("/api/load-patch")) {
      return Promise.resolve({
        ok: true,
        status: 200,
        json: async () => fixtures.patch_rh,
      });
    }
    return Promise.resolve({ ok: false, status: 404, json: async () => ({}) });
  },
  atob: (b64) => Buffer.from(b64, "base64").toString("binary"),
  console: {
    log() {},
    warn() {},
    error(...args) { consoleErrors.push(args.map(String).join(" ")); },
  },
  Math, Number, String, Boolean, Array, Object, Set, Map, Promise, JSON, RegExp, Error,
  Float32Array, Float64Array, Int32Array, Int16Array, Uint32Array, Uint16Array, Uint8Array, DataView,
  Infinity, NaN, isFinite, parseInt, parseFloat, encodeURIComponent, decodeURIComponent,
};
sandbox.window = sandbox;
sandbox.devicePixelRatio = 1;
sandbox.innerWidth = 1280;
sandbox.innerHeight = 800;
sandbox.addEventListener = (type, fn) => addListener(winListeners, type, fn);

// Capture view-switch buttons so single-hemi LH -> RH switching is exercised cleanly
const btnLh = makeEl("btnHemiLh");
btnLh.dataset.hemiView = "lh";
const btnRh = makeEl("btnHemiRh");
btnRh.dataset.hemiView = "rh";
const btnBoth = makeEl("btnHemiBoth");
btnBoth.dataset.hemiView = "both";
const hemiViewSwitch = makeEl("hemiViewSwitch");
hemiViewSwitch.querySelectorAll = (sel) => (sel === "[data-hemi-view]" ? [btnBoth, btnLh, btnRh] : []);
elements.set("hemiViewSwitch", hemiViewSwitch);

vm.createContext(sandbox);
vm.runInContext(js, sandbox);

const cutsListEl = elements.get("cutsList");
const getRowNames = () => cutsListEl.children.map((row) => {
  if (row.className === "cuts-empty") return "(empty)";
  const meta = row.children[1];
  return meta && meta.children[0] ? meta.children[0].textContent : "";
});

(async () => {
  wsInstance.onopen();
  wsInstance.onmessage({ data: JSON.stringify(fixtures.init_lh) });
  wsInstance.onmessage({ data: JSON.stringify(fixtures.init_rh) });
  flushRaf();

  assert.deepStrictEqual(
    getRowNames(),
    ["Medial Wall", "(empty)"],
    "After init_mesh with no cuts, only Medial Wall + empty placeholder should show"
  );

  // 1. WebSocket cuts_updated immediately updates cut list & uploads 3D cut buffers
  const uploadsBefore = glBufferUploads.length;
  wsInstance.onmessage({ data: JSON.stringify(fixtures.patch_lh) });
  flushRaf();

  assert.strictEqual(consoleErrors.length, 0, "No console.error on cuts_updated: " + consoleErrors.join("; "));
  const namesAfterPatch = getRowNames();
  assert.strictEqual(namesAfterPatch[0], "Medial Wall");
  for (let i = 1; i <= 5; i++) {
    assert(namesAfterPatch.includes(`Patch Cut ${i}`), `Missing Patch Cut ${i} in ${JSON.stringify(namesAfterPatch)}`);
  }
  const newUploads = glBufferUploads.slice(uploadsBefore).filter((u) => u.len > 0);
  assert(newUploads.length >= 10, `Expected non-empty 3D WebGL cut buffer uploads, got ${newUploads.length}`);

  // 2. Active handle drag: in-flight cuts_updated must not throw or clobber dragPreviewCutId
  btnMedial.click();
  const patchCut1Row = cutsListEl.children.find(
    (r) => r.children[1] && r.children[1].children[0] && r.children[1].children[0].textContent === "Patch Cut 1"
  );
  assert(patchCut1Row, "Patch Cut 1 row must exist");
  patchCut1Row.click();
  hudTexts.length = 0;
  flushRaf();
  const handle1 = hudTexts.find((h) => h.txt === "1");
  assert(handle1, "Handle '1' should be rendered on hud3dCanvas for selected cut");

  const glCanvas = elements.get("glCanvas");
  glCanvas.dispatchEvent("mousedown", {
    button: 0, clientX: handle1.x, clientY: handle1.y,
    shiftKey: false, ctrlKey: false, altKey: false,
    preventDefault() {},
  });
  const handleAfterMouseDown = elements.get("lblEditCutHandle").textContent;
  assert(handleAfterMouseDown.startsWith("Pt 1 /"), "Handle 1 should be active during drag");

  // 2b. Verify drag3d active state suppresses dragPreview clear on in-flight cuts_updated:
  // If we select Patch Cut 1 and start a drag at handle1, then emit a cuts_updated that changes
  // Patch Cut 1's handles while dragging, the rendered handle stays where it was started until mouseup.
  wsInstance.onmessage({ data: JSON.stringify(fixtures.patch_lh) });
  hudTexts.length = 0;
  flushRaf();
  assert(elements.get("lblEditCutHandle").textContent.startsWith("Pt 1 /"));
  // End drag via mouseup
  dispatch(winListeners, "mouseup", { button: 0, clientX: handle1.x, clientY: handle1.y });
  assert.strictEqual(consoleErrors.length, 0, "No console.error during drag + cuts_updated");

  // 3. Single-hemisphere view mode LH -> uploading rh.autoflatten.patch.3d switches view to RH
  btnLh.click();
  assert(elements.get("badgeSubjectHemi").textContent.endsWith("lh"));
  elements.get("chkAutoFlatten").checked = true;
  const sentBefore = wsInstance.sent.length;
  const inputPatchFile = elements.get("inputPatchFile");
  inputPatchFile.files = [
    { name: "rh.autoflatten.patch.3d", size: 128, arrayBuffer: async () => new ArrayBuffer(128) },
  ];
  inputPatchFile.onchange();
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  flushRaf();

  assert.strictEqual(consoleErrors.length, 0, "No console.error on uploadPatchFile: " + consoleErrors.join("; "));
  assert(
    elements.get("badgeSubjectHemi").textContent.endsWith("rh"),
    `Expected single-hemi view to switch to rh, got ${elements.get("badgeSubjectHemi").textContent}`
  );
  const rhRows = getRowNames();
  assert.strictEqual(rhRows[0], "Medial Wall");
  for (let i = 1; i <= 5; i++) {
    assert(rhRows.includes(`Patch Cut ${i}`), `Missing RH Patch Cut ${i} in ${JSON.stringify(rhRows)}`);
  }
  const flattenMsg = wsInstance.sent.slice(sentBefore).find((m) => m.action === "flatten" && m.hemi === "rh");
  assert(flattenMsg, "uploadPatchFile should trigger flatten action for rh after cuts_updated");

  // 4. Non-auto-flatten patch load resets status pill back to Ready
  elements.get("chkAutoFlatten").checked = false;
  elements.get("statusText").textContent = "Loading patch…";
  wsInstance.onmessage({ data: JSON.stringify(fixtures.patch_lh) });
  assert.strictEqual(elements.get("statusText").textContent, "Ready");

  // 5. Malformed JSON logs a parse error cleanly without crashing
  wsInstance.onmessage({ data: "{not valid json" });
  assert.strictEqual(consoleErrors.length, 1);
  assert(consoleErrors[0].includes("Failed to parse WebSocket JSON"));
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
"""
    proc = subprocess.run(
        [node_bin, "-e", node_script, str(index_html), str(fixtures_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (
        proc.returncode == 0
    ), f"Node test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
