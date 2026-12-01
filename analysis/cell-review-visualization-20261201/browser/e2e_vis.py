"""Real-browser checks of the Cell Review visualisation (headless Chromium via Playwright; 2026-12-01).

usage: e2e_vis.py ROOT OUT_JSON [--dpr 1|2] [--port P] [--cells] [--scenario full|noimg|shots] [--shots DIR] [--tag T] [--repo DIR]
Starts browser/review_app.py of --repo (default: this repository; a shadow copy with the old src/ gives the "before" shots)
on 127.0.0.1:P and drives it with real pointer / wheel / keyboard events.  Every check reads the state back from the page.
  full   layout switch, floating panel, panel isolation, markers, progress, undo / redo, outline styles, persistence
  noimg  the same page without images (CRV_NOIMG=both|HE|IF in the environment): selection, verdict, markers, comparison
  shots  screenshots only (works with the code before the change: click + keys + API.centreOn only)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
PY = "/mnt/mib-dbia08_1/users/noa.ganeko/miniconda3/envs/cell-rg/bin/python"
CH = Path.home() / ".cache/ms-playwright/chromium_headless_shell-1187/chrome-linux"
BROWSER_ENV = {"VK_ICD_FILENAMES": str(CH / "vk_swiftshader_icd.json"), "__EGL_VENDOR_LIBRARY_DIRS": "/nonexistent"}
BROWSER_ARGS = ["--no-sandbox", "--disable-gpu", "--use-gl=angle", "--use-angle=swiftshader"]

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("out")
ap.add_argument("--dpr", type=float, default=1.0)
ap.add_argument("--port", type=int, default=8611)
ap.add_argument("--cells", action="store_true")
ap.add_argument("--scenario", default="full")
ap.add_argument("--shots", default=None)
ap.add_argument("--tag", default="after")
ap.add_argument("--repo", default=str(HERE.parents[2]))
ap.add_argument("--sample", default="031-6_2")
args = ap.parse_args()
os.environ.update(BROWSER_ENV)
RESULTS = []
REPO = Path(os.path.abspath(args.repo))
APP = REPO / "analysis/cell-review-visualization-20261201/browser/review_app.py"


def record(name, ok, **detail):
    RESULTS.append({"check": name, "ok": bool(ok), "dpr": args.dpr, "scenario": args.scenario, "noimg": os.environ.get("CRV_NOIMG", ""),
                    "cells": args.cells, **detail})
    print(("PASS " if ok else "FAIL ") + name, json.dumps(detail, ensure_ascii=False, default=str)[:400], flush=True)


def start_server():
    env = dict(os.environ, CRO_ROOT=args.root, CRO_SAMPLE=args.sample, CRO_CELLS="1" if args.cells else "",
               CELLREG_CELL_REVIEW="1", CELLREG_RESEARCH_MODE="1", PYTHONDONTWRITEBYTECODE="1")
    log = open(Path(args.out).with_suffix(".server.log"), "w")
    p = subprocess.Popen([PY, "-m", "streamlit", "run", str(APP), "--server.port", str(args.port), "--server.address", "127.0.0.1",
                          "--server.headless", "true", "--server.fileWatcherType", "none", "--browser.gatherUsageStats", "false"],
                         cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(240):
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{args.port}/_stcore/health", timeout=2).read() == b"ok":
                return p
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("server did not start")


def settle(page, timeout=180.0, quiet=1.0):
    page.wait_for_timeout(250)
    t0, calm = time.time(), None
    while time.time() - t0 < timeout:
        if page.locator('[data-testid="stStatusWidget"]').count() > 0:
            calm = None
        elif calm is None:
            calm = time.time()
        elif time.time() - calm >= quiet:
            return
        page.wait_for_timeout(100)
    raise TimeoutError("streamlit run did not finish")


def picker(page):
    for f in page.frames:
        if "regx_cell_review_viewer" in f.url:
            try:
                if f.evaluate("() => !!(window.__regx && typeof API !== 'undefined' && API)"):
                    return f
            except Exception:
                pass
    raise LookupError("picker frame")


def compare(page):
    for f in page.frames:
        try:
            if f.evaluate("() => !!window.__cmp"):
                return f
        except Exception:
            pass
    return None


def wait_js(get, expr, arg=None, timeout=60.0):
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        try:
            last = get().evaluate(expr, arg)
            if last:
                return last
        except Exception as exc:
            last = repr(exc)
        time.sleep(0.15)
    return last


def screen_of(page, w):
    f = picker(page)
    box = f.frame_element().bounding_box()
    x, y = f.evaluate("""(w) => { const v = window.__regx.st.view, cv = document.getElementById('cv'), r = cv.getBoundingClientRect(),
        d = window.devicePixelRatio || 1; return [r.left + (w[0]*v.k + v.ox)/d, r.top + (w[1]*v.k + v.oy)/d]; }""", w)
    return box["x"] + x, box["y"] + y


def view(page):
    return picker(page).evaluate("""() => { const v = window.__regx.st.view, cv = document.getElementById('cv'), r = cv.getBoundingClientRect();
        return {k: v.k, cx: (cv.width/2 - v.ox)/v.k, cy: (cv.height/2 - v.oy)/v.k, W: cv.width, H: cv.height, dpr: window.devicePixelRatio || 1,
                cssW: r.width, cssH: r.height}; }""")


def sel(page):
    return picker(page).evaluate("() => ({he: API.selHe(), active: (API.sel || {}).active === undefined ? null : API.sel.active})")


def marks(page):
    return picker(page).evaluate("() => ({he: (API.marks.he || []).map(r => [r[0], r[3]]), if: (API.marks.if || []).map(r => r[0]), counts: API.marks.counts})")


def page_text(page):
    return page.locator("section.main, [data-testid='stMain']").first.inner_text()


def panel_text(page):
    for key in ("regx-crv-quickimg", "regx-crv-quick"):
        loc = page.locator(f"div.st-key-{key}")
        if loc.count():
            return loc.first.inner_text()
    return ""


def wait_panel(page, needle, timeout=90.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if needle in panel_text(page):
            return True
        page.wait_for_timeout(150)
    return False


def wait_mark(page, h, code, timeout=60.0):
    """True when the viewer shows marker `code` for H&E nucleus h (None: no marker)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            m = dict((a, b) for a, b in marks(page)["he"])
            if m.get(h) == code:
                return True
        except Exception:
            pass
        page.wait_for_timeout(150)
    return False


def nuclei(page):
    return picker(page).evaluate("""() => { const S = window.__regx.S, out = [];
        for (const L of S.points) if (L.pick === 'he') { const src = L._all || L; for (let i = 0; i < src.idx.length; i++) out.push([src.idx[i], src.xy[2*i], src.xy[2*i+1], L.id]); }
        return {he: out, cands: S.cand_table, ids: S.he_ids, n_images: S.images.length, image_roles: S.images.map(L => L.role)}; }""")


def isolated(he, cands, k=3, min_sep=9.0, need_cands=2, layer=None):
    out = []
    for i, x, y, lid in he:
        if layer and lid != layer:
            continue
        c = cands.get(str(i), [])
        if len(c) < need_cands:
            continue
        if any(j != i and math.hypot(x - u, y - v) < min_sep for j, u, v, _ in he):
            continue
        out.append((i, x, y))
    out.sort(key=lambda r: (r[1], r[2]))
    return out[:: max(1, len(out) // (k + 2))][:k] if len(out) > k else out


def click_at(page, xy, dx=2.0, dy=-2.0):
    x, y = screen_of(page, xy)
    page.mouse.click(x + dx, y + dy)


def centre_on(page, xy, um=None):
    picker(page).evaluate("(a) => { API.centreOn(a[0], a[1] ? API.focusK(a[1]) : undefined); API.redraw(); }", [xy, um])


def shot(page, name, full=False):
    if args.shots:
        Path(args.shots).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(Path(args.shots) / f"{name}_{args.tag}_dpr{int(args.dpr)}.jpg"), type="jpeg", quality=72, full_page=full)


def blur(page):
    page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); }")


def press_page(page, key):
    """A shortcut with the focus on the page (outside any iframe)."""
    page.evaluate("() => { if (document.activeElement) document.activeElement.blur(); const m = document.querySelector('[data-testid=\"stMain\"]'); if (m) m.focus(); }")
    page.keyboard.press(key)


def main():
    srv = start_server()
    try:
        with sync_playwright() as pw:
            b = pw.chromium.launch(args=BROWSER_ARGS)
            ctx = b.new_context(viewport={"width": 1680, "height": 1000}, device_scale_factor=args.dpr)
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{args.port}/", wait_until="domcontentloaded")
            settle(page)
            {"full": run_full, "noimg": run_noimg, "shots": run_shots}[args.scenario](page)
            if args.scenario != "shots":
                record("no JavaScript errors on the page", not errors, errors=errors[:5])
            b.close()
    finally:
        srv.terminate()
        srv.wait(20)
        Path(args.out).write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1))


def side_rect_free(page):
    return picker(page).evaluate("""() => { const c = document.getElementById('cv').getBoundingClientRect(), s = document.getElementById('side');
        const r = s.getBoundingClientRect(), vis = getComputedStyle(s).display !== 'none' && r.width > 0;
        const ov = vis ? Math.max(0, Math.min(c.right, r.right) - Math.max(c.left, r.left)) * Math.max(0, Math.min(c.bottom, r.bottom) - Math.max(c.top, r.top)) : 0;
        return {area: c.width * c.height, free: c.width * c.height - ov, open: vis, cssW: c.width, side: [r.left, r.top, r.width, r.height]}; }""")


def run_full(page):
    pf = picker(page)
    pf.frame_element().scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    v0 = view(page)
    record("canvas uses devicePixelRatio (device px = CSS px x dpr)", abs(v0["W"] - v0["cssW"] * args.dpr) <= 2 and v0["dpr"] == args.dpr, view=v0)
    lay0 = pf.evaluate("() => API.layout")
    record("default layout is the side-panel layout (従来)", lay0 == "side" and page.locator("div.st-key-regx-crv-quick").count() == 1, layout=lay0)
    N = nuclei(page)
    # an automatically matched nucleus, never reviewed: no marker
    picks = isolated(N["he"], N["cands"], k=3, layer="he_auto") or isolated(N["he"], N["cands"], k=3)
    others = [p for p in isolated(N["he"], N["cands"], k=6) if p[0] not in [q[0] for q in picks]]
    (h1, x1, y1), (h2, x2, y2) = picks[0], (others[0] if others else picks[1])
    ids = N["ids"]
    n_auto = sum(1 for r in N["he"] if r[3] == "he_auto")
    click_at(page, [x1, y1])
    wait_panel(page, f"H&E核 {ids[str(h1)]}")
    settle(page)
    centre_on(page, [x1, y1], 60)
    m = marks(page)
    st_ = pf.evaluate("() => { API.redraw(); return API.markStats; }")
    record("automatic matched nuclei (unreviewed) carry no marker; selecting adds none", n_auto > 0 and m["he"] == [] and st_["he"] == 0
           and m["counts"]["reviewed"] == 0, n_auto=n_auto, marks=m, stats=st_)
    # ---- verdicts -> markers + progress (viewer badge, toolbar text, page progress)
    press_page(page, "1")
    ok = wait_mark(page, h1, "c")
    settle(page)
    m = marks(page)
    st_ = pf.evaluate("() => { API.redraw(); return API.markStats; }")
    prog = pf.evaluate("() => (document.querySelector('#side .crv-prog') || {}).textContent || ''")
    record("key 1 -> ✓ marker on the nucleus right after the verdict (+ IF partner badge)", ok and st_["he"] >= 1 and len(m["if"]) == 1, marks=m, stats=st_)
    record("progress shown in the viewer and the page (reviewed 1)", "レビュー済み 1 /" in prog and "レビュー済み 1 /" in page_text(page).replace("**", ""),
           viewer=prog)
    press_page(page, "2")
    ok = wait_mark(page, h1, "n")
    settle(page)
    c = marks(page)["counts"]
    record("changing the verdict changes the marker; the nucleus is counted once", ok and c["reviewed"] == 1 and c["not_identified"] == 1 and c["confirmed_match"] == 0, counts=c)
    press_page(page, "Control+z")
    ok1 = wait_mark(page, h1, "c")
    settle(page)
    c1 = marks(page)["counts"]
    press_page(page, "Control+y")
    ok2 = wait_mark(page, h1, "n")
    settle(page)
    c2 = marks(page)["counts"]
    record("Ctrl+Z / Ctrl+Y: marker and progress follow", ok1 and ok2 and c1["confirmed_match"] == 1 and c2["not_identified"] == 1, undo=c1, redo=c2)
    shot(page, "05_side_markers")
    # ---- outline styles: nucleus and whole-cell independent, in CSS px x dpr; persistence
    pf = picker(page)
    pf.locator("input[data-disp='nuc_w']").fill("3.5")
    pf.locator("input[data-disp='nuc_alpha']").fill("0.6")
    ls = pf.evaluate("() => { API.redraw(); return API.lineStyle; }")
    ok = abs(ls["nuc"][0] - 3.5 * args.dpr) < 1e-6 and abs(ls["nuc"][1] - 0.6) < 1e-6 and abs(ls["cell"][0] - 2.5 * args.dpr) < 1e-6 and abs(ls["cell"][1] - 0.9) < 1e-6
    if args.cells:
        pf.locator("input[data-disp='cell_alpha']").fill("0.5")
        pf.locator("input[data-disp='cell_halo']").check()
        ls2 = pf.evaluate("() => { API.redraw(); return API.lineStyle; }")
        ok = ok and abs(ls2["cell"][1] - 0.5) < 1e-6 and ls2["cell"][2] is True and abs(ls2["nuc"][1] - 0.6) < 1e-6 and ls2["nuc"][2] is False
        drawn = pf.evaluate("() => API.drawn")
        record("whole-cell outlines drawn with their own style", drawn > 0, drawn=drawn)
    else:
        ls2 = ls
    record("nucleus / cell outline width and opacity change independently (width = CSS px x dpr)", ok, style=ls, style2=ls2)
    shot(page, "06_side_style")
    # ---- layout switch from the viewer: selection, zoom, centre, compared candidate kept; canvas wider
    vb_ = view(page)
    sb = sel(page)
    cssw0 = vb_["cssW"]
    picker(page).locator("#crv-tolayout").click()
    settle(page)
    page.wait_for_timeout(800)
    ok = wait_js(lambda: picker(page), "() => API.layout === 'image' && document.body.classList.contains('crv-img')")
    pf = picker(page)
    va = view(page)
    sa = sel(page)
    strip = page.locator("div.st-key-regx-crv-quickimg").count()
    record("switch to the image-first layout (button in the viewer)", ok is True and strip == 1 and page.locator("div.st-key-regx-crv-quick").count() == 0,
           strip=strip)
    record("image-first: the canvas is wider (full width)", va["cssW"] > cssw0 * 1.25, before_css_w=cssw0, after_css_w=va["cssW"])
    record("image-first: the canvas fills the taller viewer (700 CSS px, no empty band)", abs(va["cssH"] - 700) <= 2, css_h=va["cssH"])
    record("layout switch keeps selection, zoom, centre and compared candidate", sa == sb and abs(va["k"] - vb_["k"]) < 1e-6
           and abs(va["cx"] - vb_["cx"]) < 0.6 and abs(va["cy"] - vb_["cy"]) < 0.6, before=[sb, vb_], after=[sa, va])
    # ---- floating panel: collapse -> more unobstructed image; panel clicks / drags / wheel never reach the canvas
    f0 = side_rect_free(page)
    if not f0["open"]:
        pf.locator("#crv-paneltg").click()
        page.wait_for_timeout(200)
        f0 = side_rect_free(page)
    box = pf.frame_element().bounding_box()
    hx, hy = pf.evaluate("""() => { const r = document.getElementById('side').getBoundingClientRect(); return [r.right - 5, r.top + 5]; }""")   # panel padding
    vb2, sb2 = view(page), sel(page)
    n_ev = pf.evaluate("() => window.__nev = (window.__nev || 0)")
    page.mouse.click(box["x"] + hx, box["y"] + hy)
    page.mouse.move(box["x"] + hx, box["y"] + hy)
    page.mouse.down()
    for i in range(1, 8):
        page.mouse.move(box["x"] + hx + 8 * i, box["y"] + hy + 4 * i)
    page.mouse.up()
    page.mouse.move(box["x"] + hx, box["y"] + hy)
    page.mouse.wheel(0, -300)
    page.wait_for_timeout(500)
    settle(page)
    va2, sa2 = view(page), sel(page)
    record("click / drag / wheel on the floating panel do not select, pan or zoom", sa2 == sb2 and abs(va2["k"] - vb2["k"]) < 1e-9
           and abs(va2["cx"] - vb2["cx"]) < 1e-6 and abs(va2["cy"] - vb2["cy"]) < 1e-6, before=[sb2, vb2], after=[sa2, va2])
    shot(page, "07_image_panel_open")
    pf.locator("#crv-paneltg").click()
    page.wait_for_timeout(300)
    f1 = side_rect_free(page)
    record("closing the floating panel enlarges the unobstructed image area", f0["open"] and not f1["open"] and f1["free"] > f0["free"] * 1.05,
           open=f0, closed=f1)
    # toolbar button: zoom window, no selection
    pf.locator("#crv-tb button", has_text="30 µm").click()
    page.wait_for_timeout(300)
    v30 = view(page)
    k30 = min(v30["W"], v30["H"]) / 30.0
    record("toolbar 30 µm zooms on the selected nucleus without selecting another", sel(page) == sb2 and abs(v30["k"] / k30 - 1) < 1e-6, view=v30)
    # verdict bar over the image: info + buttons, records like the keys
    info = pf.locator("#crv-vb .crv-info").inner_text()
    record("verdict bar shows the selected H&E id, automatic state, review state and compared candidate",
           ids[str(h1)] in info and "自動" in info and "レビュー" in info and "比較中" in info, info=info)
    pf.locator("#crv-vb button[data-act='uncertain']").click()
    ok = wait_mark(page, h1, "u")
    settle(page)
    vq = view(page)
    record("verdict bar button records (4 判断不能) and the marker follows", ok and "記録しました" in panel_text(page), panel=panel_text(page)[:200])
    record("view kept after a verdict in the image-first layout", abs(vq["k"] - v30["k"]) < 1e-6 and abs(vq["cx"] - v30["cx"]) < 0.05, before=v30, after=vq)
    shot(page, "08_image_closed")
    # focus mode: only unreviewed -> reviewed centres leave the layers (display only)
    pf = picker(page)
    pf.locator("#crv-paneltg").click()
    pf.locator("#crv-focus").select_option("only")
    lay = pf.evaluate("() => { const L = window.__regx.S.points.filter(L => L.pick === 'he'); return {shown: L.reduce((a, L) => a + L.idx.length, 0), all: L.reduce((a, L) => a + L._all.idx.length, 0)}; }")
    # select another nucleus so that h1 (reviewed) is no longer kept as the selected one
    centre_on(page, [x2, y2])
    click_at(page, [x2, y2])
    wait_panel(page, f"H&E核 {ids[str(h2)]}")
    settle(page)
    lay2 = picker(page).evaluate("() => { const L = window.__regx.S.points.filter(L => L.pick === 'he'); return {shown: L.reduce((a, L) => a + L.idx.length, 0), all: L.reduce((a, L) => a + L._all.idx.length, 0), has1: L.some(L => L.idx.includes(%d))}; }" % h1)
    record("「未レビュー核のみ表示」 hides reviewed nuclei (display only, data kept)", lay2["shown"] == lay2["all"] - 1 and not lay2["has1"], before=lay, after=lay2)
    picker(page).locator("#crv-focus").select_option("dim")
    # ---- comparison in the image-first layout: taller panes, floating collapsible toolbar, own outline style (persisted)
    cf = compare(page)
    cf.frame_element().scroll_into_view_if_needed()
    page.wait_for_timeout(300)
    cst = cf.evaluate("""() => ({layout: __cmp.D.layout, h: __cmp.P[0].cv.getBoundingClientRect().height, bar: getComputedStyle(document.getElementById('bar')).display,
                                 marks: __cmp.P.map(p => p.marks)})""")
    record("comparison: image-first panes are taller, toolbar collapsed over the panes", cst["layout"] == "image" and cst["h"] >= 500 and cst["bar"] == "none", state=cst)
    cf.locator("#tg").click()
    cf.locator("#style summary").click()
    cf.locator("input[data-disp='nuc_w']").fill("4")
    d1 = cf.evaluate("() => __cmp.disp")
    shot(page, "09_compare_image")
    page.locator("div.st-key-regx-crv-quickimg label:has-text('次の未レビュー核へ進む')").click()    # a rerun rebuilds the comparison
    settle(page)
    d2 = wait_js(lambda: compare(page) or page.main_frame, "() => window.__cmp ? __cmp.disp : null")
    record("comparison outline style set independently and kept across a rerun", d1["nuc_w"] == 4 and isinstance(d2, dict) and d2["nuc_w"] == 4
           and abs(d2["cell_w"] - 2.5) < 1e-9, before=d1, after=d2)
    page.locator("div.st-key-regx-crv-quickimg label:has-text('次の未レビュー核へ進む')").click()
    settle(page)
    # ---- reload: layout (browser memory), outline style, zoom are restored
    vr0 = view(page)
    page.reload(wait_until="domcontentloaded")
    settle(page)
    page.wait_for_timeout(500)
    settle(page)
    lay_r = wait_js(lambda: picker(page), "() => API.layout === 'image' ? 'image' : null", timeout=90)
    st_r = picker(page).evaluate("() => ({nuc_w: API.disp.nuc_w, nuc_alpha: API.disp.nuc_alpha, focus: API.disp.focus})")
    vr1 = view(page)
    record("after a reload: layout (browser memory), outline style and focus mode restored", lay_r == "image" and page.locator("div.st-key-regx-crv-quickimg").count() == 1
           and st_r["nuc_w"] == 3.5 and abs(st_r["nuc_alpha"] - 0.6) < 1e-9 and st_r["focus"] == "dim", style=st_r)
    record("after a reload: zoom and centre restored", abs(vr1["k"] - vr0["k"]) < 1e-6 and abs(vr1["cx"] - vr0["cx"]) < 0.6, before=vr0, after=vr1)
    # back to the side layout (toolbar button); the 11-25 panel returns
    picker(page).locator("#crv-toside").click()
    settle(page)
    ok = wait_js(lambda: picker(page), "() => API.layout === 'side'")
    record("switch back to the side layout from the toolbar", ok is True and page.locator("div.st-key-regx-crv-quick").count() == 1)


def run_noimg(page):
    pf = picker(page)
    pf.frame_element().scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    N = nuclei(page)
    want = {"both": 0, "HE": None, "IF": None}[os.environ.get("CRV_NOIMG", "both")]
    roles = N["image_roles"]
    record("viewer starts without the hidden image(s)", (N["n_images"] == 0) if want == 0 else (len(roles) <= 1), roles=roles)
    (h1, x1, y1) = isolated(N["he"], N["cands"], k=2)[0]
    click_at(page, [x1, y1])
    ok = wait_panel(page, f"H&E核 {N['ids'][str(h1)]}")
    settle(page)
    record("click selects without images", ok and sel(page)["he"] == h1)
    press_page(page, "2")
    ok = wait_mark(page, h1, "n")
    settle(page)
    record("verdict key and marker work without images", ok)
    cf = compare(page)
    imgs = cf.evaluate("() => __cmp.D.panes.map(p => !!p.image)") if cf else None
    noimg = os.environ.get("CRV_NOIMG", "both")
    exp = {"both": [False, False], "HE": [False, True], "IF": [True, False]}[noimg]
    record("comparison shows the available side(s) only", imgs == exp, images=imgs, expected=exp)
    picker(page).locator("#crv-tolayout").click()
    settle(page)
    ok = wait_js(lambda: picker(page), "() => API.layout === 'image'")
    record("image-first layout works without images", ok is True and page.locator("div.st-key-regx-crv-quickimg").count() == 1)
    shot(page, f"10_noimg_{noimg}")


def run_shots(page):
    """Same view before / after the change: one nucleus selected, 3 verdicts on neighbours, 30 µm and 60 µm views."""
    pf = picker(page)
    pf.frame_element().scroll_into_view_if_needed()
    page.wait_for_timeout(500)
    N = nuclei(page)
    picks = isolated(N["he"], N["cands"], k=4, min_sep=6.0)
    for (h, x, y), key in zip(picks[1:4], ("1", "2", "4")):
        centre_on(page, [x, y], 120)
        click_at(page, [x, y])
        wait_panel(page, f"H&E核 {N['ids'][str(h)]}")
        settle(page)
        press_page(page, key)
        wait_panel(page, "記録しました")
        settle(page)
    h, x, y = picks[0]
    centre_on(page, [x, y], 120)
    click_at(page, [x, y])
    wait_panel(page, f"H&E核 {N['ids'][str(h)]}")
    settle(page)
    blur(page)
    picker(page).frame_element().scroll_into_view_if_needed()
    centre_on(page, [x, y], 120)
    page.wait_for_timeout(400)
    shot(page, "01_viewer_120um")
    centre_on(page, [x, y], 30)
    page.wait_for_timeout(400)
    shot(page, "02_viewer_30um")
    cf = compare(page)
    if cf:
        cf.frame_element().scroll_into_view_if_needed()
        page.wait_for_timeout(400)
        shot(page, "03_compare")
    record("shots taken", True, picks=picks[:4])


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        RESULTS.append({"check": "script finished", "ok": False, "error": traceback.format_exc()[-1500:]})
        Path(args.out).write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1))
        sys.exit(1)
