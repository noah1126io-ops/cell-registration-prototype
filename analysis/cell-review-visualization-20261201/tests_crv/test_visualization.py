"""Cell Review visualisation (2026-12-01): image-first layout, review markers, progress, nucleus / whole-cell outline styles.

JS parts run in Node with a minimal fake window and a recording canvas context; the Streamlit flow runs in AppTest on real
031-6_2 (slow).  Real-browser checks are in browser/e2e_vis.py (headless Chromium on Slurm).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((HERE / "baseline_manifest.json").read_text())


# ----------------------------------------------------------------------------- unchanged code
def test_protected_files_unchanged():
    """Graph/UOT/B2, correspondence, RBF, segmentation, warp, Workflow C/D, viewer.py, cell_review.py (review logic and format)."""
    bad = [f for f, h in MANIFEST["protected"].items() if hashlib.sha256((REPO / f).read_bytes()).hexdigest() != h]
    assert not bad, bad
    for f in ("src/registration_research/cell_review.py", "src/registration_explorer/viewer.py", "src/registration_research/cell_segmentation.py",
              "src/registration_research/nuclear_contours.py"):
        assert f in MANIFEST["protected"]
    assert len(MANIFEST["protected"]) >= 60


# ----------------------------------------------------------------------------- review markers / progress (Python)
def test_markers_and_progress_follow_verdicts_only(syn_auto):
    """matched (automatic) is never a marker; released is not a completed review; re-review counts once; undo / redo / reset
    are followed; the IF partner of a confirmed match is marked."""
    from src.registration_research import cell_review as CR
    from src.registration_explorer import cell_review_viewer as crv
    from src.registration_explorer import cell_review_ui as U
    auto = syn_auto
    rv = CR.Review.start(auto)
    roi = [int(h) for h in auto.he_idx]
    xy = {h: (float(h), 0.0) for h in roi}
    iff = np.zeros((auto.meta["inputs"]["n_if"], 2))
    m0 = crv.review_marks(rv.verdicts(), xy, iff, roi)
    assert m0["he"] == [] and m0["if"] == [] and m0["counts"]["reviewed"] == 0 and m0["counts"]["total"] == len(roi)
    assert len(auto.auto_pairs()) > 0                                           # there are automatic matches, none of them marked
    pairs = list(auto.auto_pairs().items())
    (h1, f1), (h2, f2), (h3, _), (h4, _) = pairs[:4]
    rv.apply("support", h1, user="t")
    rv.apply("not_identified", h2, user="t")
    rv.apply("exclude", h3, user="t")                                            # released: no marker, not reviewed
    rv.apply("uncertain", h4, user="t")
    rv.apply("absent", h4, user="t", reason="見えない")                          # re-review of h4: counted once
    m = crv.review_marks(rv.verdicts(), xy, iff, roi)
    codes = {r[0]: r[3] for r in m["he"]}
    assert codes == {h1: "c", h2: "n", h4: "a"} and h3 not in codes
    assert [r[0] for r in m["if"]] == [f1]                                       # partner of the confirmed match
    c = m["counts"]
    assert (c["reviewed"], c["confirmed_match"], c["not_identified"], c["absent"], c["uncertain"], c["released"]) == (3, 1, 1, 1, 0, 1)
    assert c["unreviewed"] == len(roi) - 3 and abs(c["pct"] - 300.0 / len(roi)) < 1e-9
    assert U.review_progress(auto, rv) == c
    rv.undo("t")                                                                 # h4 back to uncertain
    assert {r[0]: r[3] for r in crv.review_marks(rv.verdicts(), xy, iff, roi)["he"]}[h4] == "u"
    rv.redo("t")
    rv.apply("reset", h1, user="t")                                              # back to unreviewed
    m2 = crv.review_marks(rv.verdicts(), xy, iff, roi)
    assert h1 not in {r[0] for r in m2["he"]} and m2["if"] == [] and m2["counts"]["reviewed"] == 2
    # saved review reloaded: same markers
    rv2 = CR.Review.from_json(json.loads(json.dumps(rv.to_json(), default=CR._json_default)))
    assert crv.review_marks(rv2.verdicts(), xy, iff, roi) == m2


# ----------------------------------------------------------------------------- viewer JavaScript (Node)
HARNESS = r"""
const sent = [], store = {}, lstore = {}, handlers = {};
global.window = {devicePixelRatio: __DPR__, parent: {postMessage: (m) => sent.push(m)}, addEventListener: (t, f) => { handlers[t] = f; },
                 __regx: {st: {view: {k: 1.0, ox: 0, oy: 0}, mode: 'overlay', alpha: 0.5, ptsize: 1}}};
global.sessionStorage = {getItem: (k) => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); }};
global.localStorage = {getItem: (k) => (k in lstore ? lstore[k] : null), setItem: (k, v) => { lstore[k] = String(v); }};
const bodyCls = new Set();
global.document = {getElementById: () => ({width: 1200, height: 600}), body: {classList: {toggle: (c, on) => { if (on) bodyCls.add(c); else bodyCls.delete(c); },
                   contains: (c) => bodyCls.has(c)}}};
__PRE__
__BOOT__
const ev = () => sent.filter(m => m.type === 'streamlit:setComponentValue').map(m => m.value);
const last = () => { const e = ev(); return e.length ? e[e.length - 1] : null; };
// recording canvas context: every stroke / fill with its style
function rec(){ const log = []; const c = {canvas: {width: 1200, height: 600}, _dash: [], log: log, globalAlpha: 1, lineWidth: 1, strokeStyle: '', fillStyle: '', font: '',
  setTransform(){}, beginPath(){ this._n = 0; }, moveTo(){ this._n++; }, lineTo(){}, closePath(){}, arc(){ this._n = (this._n || 0) + 1; }, save(){}, restore(){},
  setLineDash(d){ this._dash = d; }, stroke(){ log.push({op: 'stroke', w: this.lineWidth, a: this.globalAlpha, c: this.strokeStyle, dash: this._dash, n: this._n}); },
  fill(){ log.push({op: 'fill', c: this.fillStyle, a: this.globalAlpha}); }, fillRect(){ log.push({op: 'fillRect'}); }, strokeRect(){ log.push({op: 'strokeRect', c: this.strokeStyle}); },
  fillText(t){ log.push({op: 'text', t: t, c: this.fillStyle}); }}; return c; }
const out = {};
__BODY__
console.log(JSON.stringify(out));
"""


def _run_js(tmp_path, body, dpr=1.0, pre=""):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not available (compute node)")
    from src.registration_explorer import cell_review_viewer as crv
    js = HARNESS.replace("__BOOT__", crv._BOOT).replace("__BODY__", body).replace("__DPR__", str(dpr)).replace("__PRE__", pre)
    (tmp_path / "h.js").write_text(js)
    r = subprocess.run([node, str(tmp_path / "h.js")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])


def _square(cx, cy, r=3.0):
    return [cx - r, cy - r, cx + r, cy - r, cx + r, cy + r, cx - r, cy + r]


def _scene(cells=True):
    from src.registration_explorer import cell_review_viewer as crv
    he_xy = np.array([[100.0, 100.0], [140.0, 100.0], [300.0, 300.0]])
    he = crv.pick_points_layer("he", "HE", he_xy, [7, 42, 9], "he", "#f00")
    iff = crv.pick_points_layer("if", "IF", np.array([[104.0, 100.0], [100.0, 112.0], [500.0, 500.0]]), [3, 4, 99], "if", "#0f0")
    groups = [crv.contour_group("c_he_auto", "HE", {"idx": [7, 42, 9], "poly": [_square(*p) for p in he_xy]}, "#43a047", role="he"),
              crv.contour_group("c_if", "IF", {"idx": [3, 4], "poly": [_square(104, 100), _square(100, 112)]}, "#b0bec5")]
    if cells:
        groups.append(crv.contour_group("cell_IF_x", "cells", {"idx": [0], "poly": [_square(104, 100, 9)]}, "#ff6d00", kind="cell", dash=[8, 4]))
    return {"points": [he, iff], "polys": [], "images": [], "contours": groups, "view_key": "vk", "bounds": [0, 0, 600, 600],
            "cand_table": {"7": [[3, 104.0, 100.0, 1], [4, 100.0, 112.0, 2]], "42": [[4, 100.0, 112.0, 1]]},
            "partner": {"7": 4}, "he_ids": {"7": "HE-7", "42": "HE-42", "9": "HE-9"}}


MARKS = {"he": [[42, 140.0, 100.0, "c"], [9, 300.0, 300.0, "n"]], "if": [[4, 100.0, 112.0]],
         "counts": {"confirmed_match": 1, "not_identified": 1, "absent": 0, "uncertain": 0, "total": 3, "reviewed": 2, "unreviewed": 1,
                    "released": 0, "pct": 66.7}}


def _body(scene, code, marks=None):
    return (f"const S = {json.dumps(scene)}; const A = makeAPI(S, 't'); A.redraw = () => {{}}; A.setMarks({json.dumps(marks)});\n" + code)


def test_markers_drawn_from_marks_only_with_lod_and_culling(tmp_path):
    """Markers come from the review payload (a selection adds none); symbols per verdict, IF partner badge; culled off screen;
    none when zoomed out with many on screen (LOD); toggle off -> none."""
    code = """
const v = window.__regx.st.view; v.k = 5; v.ox = 600 - 5*140; v.oy = 300 - 5*100;       // around HE 42 at 5 px/µm
A.setSel({he_index: 7, he: [100, 100]});                                                  // selected but unreviewed: no marker
let c = rec(); A.overlay(c, v); out.st1 = A.markStats; out.texts1 = c.log.filter(e => e.op === 'text').map(e => e.t);
A.setMarks({he: [], if: [], counts: null}); c = rec(); A.overlay(c, v); out.st0 = A.markStats;
const many = []; for (let i = 0; i < 400; i++) many.push([1000 + i, (i % 20) * 20, Math.floor(i / 20) * 20, 'c']);
A.setMarks({he: many, if: [], counts: null}); v.k = 1; v.ox = 0; v.oy = 0; c = rec(); A.overlay(c, v); out.lod = A.markStats;
v.k = 5; c = rec(); A.overlay(c, v); out.zoomed = A.markStats;
A.setDisp('marks', false); c = rec(); A.overlay(c, v); out.off = A.markStats;
"""
    o = _run_js(tmp_path, _body(_scene(), code, MARKS))
    assert o["st1"]["he"] == 1 and o["st1"]["if"] == 1 and o["st1"]["culled"] == 1         # HE 9 at (300,300) is off screen
    assert "✓" in o["texts1"] and "?" not in o["texts1"]
    assert o["st0"]["he"] == 0 and o["st0"]["if"] == 0                                    # selection alone: nothing
    assert o["lod"]["lod"] is True and o["lod"]["he"] == 0                                # 400 on screen at 1 px/µm: suppressed
    assert o["zoomed"]["lod"] is False and 0 < o["zoomed"]["he"] < 400 and o["zoomed"]["culled"] > 0
    assert o["off"]["he"] == 0


def test_focus_modes_filter_display_not_data(tmp_path):
    """only: reviewed H&E centres leave the layers and cannot be clicked (the selected one stays); dim: drawn faint and still
    clickable; all: restored.  The scene data (L._all) is never changed."""
    code = """
const L = S.points[0]; const v = window.__regx.st.view; v.k = 25; v.ox = 0; v.oy = 0;
A.setDisp('focus', 'only'); out.only = L.idx.slice();
A.down([140.2, 100], {button: 0, clientX: 0, clientY: 0}); A.up([140.2, 100], {clientX: 0, clientY: 0}); out.click_only = ev().length;
A.setSel({he_index: 42, he: [140, 100]}); out.only_sel = L.idx.slice();
A.setSel({}); A.setDisp('focus', 'dim'); out.dim = L.idx.slice();
A.down([140.2, 100], {button: 0, clientX: 0, clientY: 0}); A.up([140.2, 100], {clientX: 0, clientY: 0}); out.click_dim = last();
A.setDisp('focus', 'all'); out.all = L.idx.slice(); out.all_n = L.xy.length;
out.stored = JSON.parse(localStorage.getItem('crv-disp-v2')).focus;
"""
    o = _run_js(tmp_path, _body(_scene(), code, MARKS))
    assert o["only"] == [7] and o["click_only"] == 0
    assert sorted(o["only_sel"]) == [7, 42]
    assert o["dim"] == [7] and o["click_dim"]["index"] == 42 and o["click_dim"]["kind"] == "nucleus"
    assert o["all"] == [7, 42, 9] and o["all_n"] == 6 and o["stored"] == "all"


def test_outline_styles_independent_dpr_and_halo(tmp_path):
    """Nucleus / cell outlines use their own width (CSS px x dpr) and opacity; halo = a dark wider stroke underneath; the
    selected outline is wider than the normal one; dashes scale with dpr."""
    code = """
const v = window.__regx.st.view; v.k = 10; v.ox = 600 - 10*104; v.oy = 300 - 10*100;
let c = rec(); A.overlay(c, v); out.def = c.log.filter(e => e.op === 'stroke');
A.setDisp('nuc_w', 3.5); A.setDisp('nuc_alpha', 0.4); A.setDisp('cell_w', 1.0); A.setDisp('cell_alpha', 0.7); A.setDisp('nuc_halo', true);
A.setSel({he_index: 7, he: [100, 100], he_poly: [97, 97, 103, 97, 103, 103, 97, 103]});
c = rec(); A.overlay(c, v); out.mod = c.log.filter(e => e.op === 'stroke');
out.saved = JSON.parse(localStorage.getItem('crv-disp-v2'));
"""
    for dpr in (1.0, 2.0):
        o = _run_js(tmp_path, _body(_scene(), code), dpr)
        nuc = [e for e in o["def"] if e["c"] in ("#43a047", "#b0bec5")]
        cell = [e for e in o["def"] if e["c"] == "#ff6d00"]
        assert nuc and all(abs(e["w"] - 2.0 * dpr) < 1e-9 and abs(e["a"] - 0.85) < 1e-9 for e in nuc), nuc
        assert cell and all(abs(e["w"] - 2.5 * dpr) < 1e-9 and abs(e["a"] - 0.90) < 1e-9 and e["dash"] == [8 * dpr, 4 * dpr] for e in cell), cell
        assert not any(e["c"] == "rgba(0,0,0,0.85)" for e in o["def"])                          # halo off by default
        nuc2 = [e for e in o["mod"] if e["c"] == "#43a047"]
        cell2 = [e for e in o["mod"] if e["c"] == "#ff6d00"]
        halo = [e for e in o["mod"] if e["c"] == "rgba(0,0,0,0.85)"]
        assert all(abs(e["w"] - 3.5 * dpr) < 1e-9 and abs(e["a"] - 0.4) < 1e-9 for e in nuc2)
        assert all(abs(e["w"] - 1.0 * dpr) < 1e-9 and abs(e["a"] - 0.7) < 1e-9 for e in cell2)
        assert len(halo) == 2 and all(abs(e["w"] - (3.5 + 2.5) * dpr) < 1e-9 for e in halo)    # HE + IF nucleus groups, not cells
        sel = [e for e in o["mod"] if e["c"] == "#ffeb3b"]
        assert sel and sel[0]["w"] > 3.5 * dpr                                                   # selected stays thicker
        assert o["saved"]["nuc_w"] == 3.5 and o["saved"]["cell_alpha"] == 0.7


def test_settings_migration_and_clamping(tmp_path):
    """Old per-session opt.alpha: carried over only when changed (0.45 = old default -> new defaults); stored values are clamped."""
    def run(pre):
        return _run_js(tmp_path, "const A = makeAPI({points: [], contours: []}, 'k'); out.d = A.disp;", pre=pre)["d"]
    d = run("")
    assert (d["nuc_alpha"], d["nuc_w"], d["cell_alpha"], d["cell_w"], d["nuc_halo"], d["cell_halo"], d["marks"]) == (0.85, 2.0, 0.9, 2.5, False, False, True)
    d = run("""sessionStorage.setItem('crv-kopt', JSON.stringify({alpha: 0.45, contours: true}));""")
    assert d["nuc_alpha"] == 0.85 and d["migrated"] == "default"
    d = run("""sessionStorage.setItem('crv-kopt', JSON.stringify({alpha: 0.7}));""")
    assert d["nuc_alpha"] == 0.7 and d["cell_alpha"] == 0.7 and d["nuc_w"] == 2.0 and d["migrated"] == "alpha"
    d = run("""localStorage.setItem('crv-disp-v2', JSON.stringify({nuc_w: 9, cell_w: 0.1, nuc_alpha: 0, cell_alpha: 'x', focus: 'bad'}));""")
    assert (d["nuc_w"], d["cell_w"], d["nuc_alpha"], d["cell_alpha"], d["focus"]) == (5.0, 0.5, 0.1, 0.9, "all")


def test_layout_memory_and_verdict_bar_actions(tmp_path):
    """The browser's remembered layout is offered to Python once (layout_synced false); a user switch emits and stores it;
    verdict-bar actions emit the same events as the keys (nothing without a selection)."""
    code = """
function boot(S, API){ API.redraw = () => {}; }
const msg = (a) => handlers.message({data: {type: 'streamlit:render', args: Object.assign({height: 600, view_key: 'vk', sel_id: 's0', marks_id: 'm0',
  selected: {}, marks: {he: [], if: [], counts: null}}, a)}});
localStorage.setItem('crv-layout', 'image');
msg({scene: JSON.parse(JSON.stringify(S)), scene_id: 'a', layout: 'side', layout_synced: false});
out.e1 = last(); out.cls1 = bodyCls.has('crv-img');
const n1 = ev().length; msg({scene: JSON.parse(JSON.stringify(S)), scene_id: 'a', layout: 'image', layout_synced: true}); out.n_after = ev().length - n1;
out.cls2 = bodyCls.has('crv-img'); out.api_layout = API.layout;
msg({scene: JSON.parse(JSON.stringify(S)), scene_id: 'a', layout: 'side', layout_synced: true}); out.mem = localStorage.getItem('crv-layout');
API.setLayout('image', true); out.e2 = last(); out.mem2 = localStorage.getItem('crv-layout');
const n2 = ev().length; API.act('confirm'); out.no_sel = ev().length - n2;
API.setSel({he_index: 7, he: [100, 100], active: 4}); API.act('not_identified'); out.e3 = last(); API.act('next'); out.e4 = last();
"""
    o = _run_js(tmp_path, f"const S = {json.dumps(_scene())};\n" + code)
    assert o["e1"]["kind"] == "layout" and o["e1"]["layout"] == "image" and o["e1"]["from"] == "browser"
    assert o["n_after"] == 0 and o["cls2"] is True and o["api_layout"] == "image"
    assert o["mem"] == "side"                                                                    # Python's choice is stored once synced
    assert o["e2"]["kind"] == "layout" and o["e2"]["layout"] == "image" and o["mem2"] == "image"
    assert o["no_sel"] == 0
    assert (o["e3"]["kind"], o["e3"]["action"], o["e3"]["he"], o["e3"]["active"]) == ("key", "not_identified", 7, 4)
    assert o["e4"]["action"] == "next"


def test_compare_viewer_payload():
    """Comparison: outline style defaults, markers on items, image layout; old call signature unchanged."""
    from src.registration_explorer import cell_compare_viewer as cmpv
    it = cmpv.item("faint", [1, 1], None, "x", mark="a")
    ip = cmpv.item("cand", [2, 2], partner=True)
    assert it["m"] == "a" and ip["p"] == 1 and "m" not in ip
    with pytest.raises(AssertionError):
        cmpv.item("cell", [0, 0], kind="cell", mark="c")
    h = cmpv.html(cmpv.pane("L", [0, 0, 1, 1], [it]), cmpv.pane("R", [0, 0, 1, 1], [ip]), layout="image")
    d = json.loads(h.split("const D = ", 1)[1].split(";\n", 1)[0])
    assert d["layout"] == "image" and d["disp_defaults"]["nuc_w"] == 2.0 and d["disp_defaults"]["cell_alpha"] == 0.9 and d["wr"] == [0.5, 5.0]
    assert "crv-cmp-disp-v2" in h and "window.devicePixelRatio" in h
    h0 = cmpv.html(cmpv.pane("L", [0, 0, 1, 1], []), cmpv.pane("R", [0, 0, 1, 1], []))
    assert '"layout": "side"' in h0


def test_interactive_sends_marks_and_layout_apart(monkeypatch):
    """marks / layout do not change the scene id (redraw in place, no reboot)."""
    from src.registration_explorer import cell_review_viewer as crv
    calls = []
    monkeypatch.setattr(crv, "_component", lambda **kw: calls.append(kw))
    sc = {"points": [], "selected": {}}
    crv.interactive(sc, 600, key="k", view_key="vk")
    crv.interactive(sc, 600, key="k", view_key="vk", marks=MARKS, layout="image", layout_synced=False)
    assert calls[0]["scene_id"] == calls[1]["scene_id"] and calls[0]["marks_id"] != calls[1]["marks_id"]
    assert calls[1]["layout"] == "image" and calls[1]["layout_synced"] is False and calls[1]["marks"] == MARKS
    with pytest.raises(AssertionError):
        crv.interactive(sc, 600, key="k", view_key="vk", layout="wide")


# ----------------------------------------------------------------------------- Streamlit flow (AppTest, real data)
def _cra():
    spec = importlib.util.spec_from_file_location("cra_tests", REPO / "analysis/cell-review-annotation-20261118/tests_cra/test_annotation.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _app(sample, root):
    import os
    os.environ["CELLREG_CELL_REVIEW_ROOT"] = root
    import streamlit as st
    from src.registration_explorer import catalog, results
    from src.registration_explorer import cell_review_ui as U
    from src.registration_explorer import cell_review_viewer as crv
    orig = getattr(crv.interactive, "_orig", crv.interactive)

    def cap(sc, *a, **k):
        st.session_state["_vis"] = {"marks": k.get("marks"), "layout": k.get("layout"), "height": a[0] if a else k.get("height"),
                                    "selected": sc.get("selected"), "synced": k.get("layout_synced")}
        return orig(sc, *a, **k)
    cap._orig = orig
    crv.interactive = cap
    S = catalog.load_manifest()[sample]
    avail = catalog.availability(S)
    recs = [r for r in results.load_records(S) if r.M is not None]
    rec = next((r for r in recs if r.method == "WF"), recs[0])
    st.session_state.setdefault("regx-crv-roisrc", "manual")
    try:
        U.render(S, avail, rec, "IF")
    finally:
        crv.interactive = orig


def _ev(at, auto, i, **kw):
    at.session_state[f"regx-crv-viewer-{auto.auto_id}"] = {"nonce": f"v{i}", **kw}
    at.run()
    assert not at.exception, at.exception


@pytest.mark.slow
def test_ui_layout_markers_progress_flow(tmp_path):
    """Layout switch (browser memory + control) keeps selection and candidate; markers / progress follow verdicts, undo,
    redo, reset; matched without review has no marker; the saved review keeps the format; the automatic estimate is untouched."""
    from streamlit.testing.v1 import AppTest
    from src.registration_research import cell_review as CR
    cra = _cra()
    at, auto, auto_dir, S = cra._start(tmp_path, "031-6_2")
    sha0 = json.loads((auto_dir / "auto_meta.json").read_text())["files_sha256"]
    # continue in an app that captures the viewer payload (same session state)
    at2 = AppTest.from_function(_app, kwargs={"sample": "031-6_2", "root": str(tmp_path)}, default_timeout=600)
    for k in at.session_state.filtered_state:
        at2.session_state[k] = at.session_state[k]
    at2.run()
    assert not at2.exception, at2.exception
    at = at2
    aid, rk = auto.auto_id, f"regx-crv-review-{auto.auto_id}"
    vis = at.session_state["_vis"]
    assert vis["layout"] == "side" and vis["synced"] is False and vis["marks"]["he"] == [] and vis["height"] == 620
    assert vis["marks"]["counts"]["total"] == len(auto.he_idx) and vis["marks"]["counts"]["reviewed"] == 0
    c = auto.candidates
    multi = [int(h) for h in c.groupby("he_index").size().loc[lambda x: x >= 2].index]
    matched = [int(h) for h, s in zip(auto.table["he_index"], auto.table["status"]) if s == "matched"]
    h1, h2 = multi[0], multi[1]
    _ev(at, auto, 1, kind="nucleus", role="he", index=h1)
    assert at.session_state["_vis"]["marks"]["he"] == []                                     # selecting adds no marker
    assert at.session_state["_vis"]["selected"]["info"]["he"]                                # labels for the verdict bar
    f2 = int(c[(c.he_index == h1) & (c["rank"] == 2)]["if_index"].iloc[0])
    _ev(at, auto, 2, kind="candidate", he=h1, index=f2)
    # the browser remembers "image": switch, selection and compared candidate kept
    _ev(at, auto, 3, kind="layout", layout="image", **{"from": "browser"})
    vis = at.session_state["_vis"]
    assert vis["layout"] == "image" and vis["synced"] is True and vis["height"] == 700
    assert at.session_state[f"regx-crv-selhe-{aid}"] == h1 and vis["selected"]["active"] == f2
    assert at.session_state["regx-crv-cmp-last"]["active"] == f2
    assert at.button(key="regx-crv-cmpok") and at.text_input(key="regx-crv-reason")           # judgement strip under the image
    # verdicts -> markers + progress
    _ev(at, auto, 4, kind="key", action="confirm", he=h1, active=f2)
    m = at.session_state["_vis"]["marks"]
    assert [r[0] for r in m["he"]] == [h1] and m["he"][0][3] == "c" and [r[0] for r in m["if"]] == [f2] and m["counts"]["reviewed"] == 1
    assert any("レビュー済み **1**" in x.value for x in at.markdown)
    _ev(at, auto, 5, kind="nucleus", role="he", index=h2)
    _ev(at, auto, 6, kind="key", action="uncertain", he=h2, active=None)
    _ev(at, auto, 7, kind="key", action="not_identified", he=h2, active=None)               # change: counted once
    m = at.session_state["_vis"]["marks"]
    assert {r[0]: r[3] for r in m["he"]} == {h1: "c", h2: "n"} and m["counts"]["reviewed"] == 2 and m["counts"]["uncertain"] == 0
    _ev(at, auto, 8, kind="key", action="undo", he=h2)
    assert {r[0]: r[3] for r in at.session_state["_vis"]["marks"]["he"]}[h2] == "u"
    _ev(at, auto, 9, kind="key", action="redo", he=h2)
    assert {r[0]: r[3] for r in at.session_state["_vis"]["marks"]["he"]}[h2] == "n"
    at.button(key="regx-crv-reset").click().run()                                            # 未レビューに戻す
    m = at.session_state["_vis"]["marks"]
    assert h2 not in {r[0] for r in m["he"]} and m["counts"]["reviewed"] == 1
    assert not set(matched) - {h1} & {r[0] for r in m["he"]}                                  # automatic matched: never marked
    # back to the side layout with the control; save keeps the format
    next(w for w in at.button_group if w.key == "regx-crv-layoutw").set_value("side").run()
    assert at.session_state["_vis"]["layout"] == "side" and at.session_state[f"regx-crv-selhe-{aid}"] == h2
    at.button(key="regx-crv-save").click().run()
    d = json.loads(Path(CR.list_reviews("031-6_2", aid, tmp_path)[-1]).read_text())
    assert d["schema"] == "cellreg-cell-review-edits/2" and set(d) == set(CR.Review.start(auto).to_json())
    assert json.loads((auto_dir / "auto_meta.json").read_text())["files_sha256"] == sha0
