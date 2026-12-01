"""Two-way viewer for the cell-correspondence review tab (research mode).

Reuses the canvas renderer of ``viewer.py`` (its HTML template and layer helpers, unchanged) with its own pointer API.
The template sends every pointer event to the API whenever ``API.mode != 'view'``; this API runs in mode ``review``
(2026-11-25) and does click / drag / focus itself, so no mode switch is needed:

  left click            nearest H&E nucleus (or a candidate ring of the selected one) -> select + focus (centre, zoom to
                        ~60 µm the first time; the user's zoom is kept afterwards)
  shift + left click    nearest IF nucleus of any kind (a partner outside the candidates)
  left drag             pan (a move of more than DRAG_CSS_PX CSS pixels; the release never selects)
  wheel                 zoom about the cursor (template)
  keys                  1-4 verdicts, Enter next unreviewed, Ctrl+Z / Ctrl+Y undo / redo, Esc deselect (ignored while typing)

Events sent to Python (``{nonce, kind, ...}``):
  {kind: "nucleus", role: "he", index}        H&E nucleus selected (global HE index)
  {kind: "nucleus", role: "if", index}        any IF nucleus picked with shift (global IF index)
  {kind: "candidate", he, index}              candidate ring of the selected H&E nucleus clicked
  {kind: "deselect"}
  {kind: "key", action, he, active}           action in confirm | not_identified | absent | uncertain | next | undo | redo
Screen coordinates: event clientX/Y are CSS px; the canvas and ``st.view`` (k, ox, oy) are device px
(CSS px x devicePixelRatio); positions are world µm (IF frame).  Tolerances are given in CSS px and converted.

The selection (``selected``) is sent separately from the scene: changing it redraws in place (no reboot, no image reload).
The legacy modes ``pick_he`` / ``pick_if`` / ``view`` remain available through ``A.mode`` (tests of 2026-11-17).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import viewer

CLICK_CSS_PX = 12        # pick tolerance (CSS px)
DRAG_CSS_PX = 5          # pointer travel above which a press is a drag (CSS px)
FOCUS_UM = 60.0          # first focus: about this many µm across the shorter canvas side
KEY_ACTIONS = {"1": "confirm", "2": "not_identified", "3": "absent", "4": "uncertain"}
# 2026-12-01: contour style (CSS px, x devicePixelRatio when drawn) and review-marker display, kept in the browser (localStorage)
DISPLAY_DEFAULTS = {"nuc_alpha": 0.85, "nuc_w": 2.0, "nuc_halo": False, "cell_alpha": 0.90, "cell_w": 2.5, "cell_halo": False,
                    "marks": True, "focus": "all"}
WIDTH_RANGE = (0.5, 5.0)
ALPHA_RANGE = (0.1, 1.0)
FOCUS_MODES = {"all": "すべて同じに表示", "dim": "レビュー済み核を薄く", "emph": "未レビュー核を強調", "only": "未レビュー核のみ表示"}
# human review status -> marker code (the 4 completed verdicts only; 'released' and unreviewed nuclei get no marker)
MARK_CODES = {"confirmed_match": "c", "not_identified": "n", "absent": "a", "uncertain": "u"}
MARK_SYMBOLS = {"c": "✓", "n": "?", "a": "−", "u": "!"}
MARK_COLORS = {"c": "#69f0ae", "n": "#80d8ff", "a": "#ea80fc", "u": "#ffee58", "p": "#69f0ae"}
MARK_MIN_CSS_K = 1.5      # badges drawn at >= this many CSS px per µm, or when few are on screen
MARK_SPARSE_N = 150
MARK_MAX_N = 2500
LAYOUTS = ("side", "image")

_BOOT = r"""
function send(type, data){ window.parent.postMessage(Object.assign({isStreamlitMessage: true, type: type}, data || {}), '*'); }
function emit(data){ send('streamlit:setComponentValue', {value: Object.assign({nonce: Date.now() + '-' + Math.random().toString(16).slice(2)}, data), dataType: 'json'}); }
const CRV = {CLICK: __CLICK__, DRAG: __DRAG__, FOCUS_UM: __FOCUS__, KEYS: __KEYS__, DISP: __DISP__, WR: __WR__, AR: __AR__, FOCUS: __FMODES__,
  SYM: __SYM__, MCOL: __MCOL__, MARK_K: __MARKK__, MARK_SPARSE: __MSPARSE__, MARK_MAX: __MMAX__};
const LS = {get: (k) => { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch (e) { return null; } },
            set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }};
const clamp = (x, a, b, d) => (typeof x === 'number' && isFinite(x)) ? Math.min(b, Math.max(a, x)) : d;
// contour style + marker display (one setting per browser, localStorage 'crv-disp-v2').  Migration: the old per-session
// 'opt.alpha' (one opacity for all outlines, default 0.45) is carried over to both outline kinds only when the user had changed it.
function loadDisp(key){
  let d = LS.get('crv-disp-v2');
  if (!d || typeof d !== 'object') { d = {};
    let old = null; try { old = JSON.parse(sessionStorage.getItem('crv-' + key + 'opt') || 'null'); } catch (e) {}
    if (old && typeof old.alpha === 'number' && Math.abs(old.alpha - 0.45) > 1e-6) { d.nuc_alpha = old.alpha; d.cell_alpha = old.alpha; d.migrated = 'alpha'; }
    else d.migrated = old ? 'default' : 'new';
    LS.set('crv-disp-v2', d); }
  const o = Object.assign({}, CRV.DISP, d);
  o.nuc_w = clamp(o.nuc_w, CRV.WR[0], CRV.WR[1], CRV.DISP.nuc_w); o.cell_w = clamp(o.cell_w, CRV.WR[0], CRV.WR[1], CRV.DISP.cell_w);
  o.nuc_alpha = clamp(o.nuc_alpha, CRV.AR[0], CRV.AR[1], CRV.DISP.nuc_alpha); o.cell_alpha = clamp(o.cell_alpha, CRV.AR[0], CRV.AR[1], CRV.DISP.cell_alpha);
  if (!(o.focus in CRV.FOCUS)) o.focus = 'all';
  return o;
}
const CRV_CSS = `
#side details>summary{cursor:pointer;color:var(--acc);margin:6px 0 2px;font-weight:600}
.crv-sl span{display:block;color:var(--mut);margin-top:3px}
#crv-tb,#crv-vb{display:none}
body.crv-img #wrap{position:relative}
body.crv-img #side{position:absolute;left:8px;top:42px;max-height:calc(100% - 118px);width:262px;z-index:4;background:rgba(18,21,27,.86);
  backdrop-filter:blur(3px);box-shadow:0 2px 12px rgba(0,0,0,.55);overscroll-behavior:contain;color:#f1f3f4;border:1px solid rgba(255,255,255,.12)}
body.crv-img.crv-closed #side{display:none}
body.crv-img #side,#crv-tb,#crv-vb{user-select:none}
body.crv-img #crv-tb{display:flex;position:absolute;top:6px;left:8px;right:8px;gap:6px;align-items:center;flex-wrap:wrap;z-index:5;pointer-events:none}
body.crv-img #crv-tb>*{pointer-events:auto}
#crv-tb button,#crv-vb button{background:rgba(33,41,48,.9);color:#f1f3f4;border:1px solid rgba(255,255,255,.22);border-radius:5px;padding:3px 9px;font-size:12px}
#crv-tb button:hover,#crv-vb button:hover{border-color:#4fc3f7}
#crv-tb .crv-prog{background:rgba(0,0,0,.66);color:#e8eaed;padding:3px 8px;border-radius:5px;white-space:nowrap}
#crv-tb .crv-prog:empty{display:none}
#crv-toside{margin-left:auto}
body.crv-img #crv-vb{display:flex;position:absolute;left:50%;transform:translateX(-50%);bottom:10px;z-index:5;background:rgba(18,21,27,.88);
  border:1px solid rgba(255,255,255,.14);border-radius:8px;padding:6px 10px;gap:6px 12px;align-items:center;flex-wrap:wrap;justify-content:center;
  max-width:calc(100% - 24px);box-shadow:0 2px 12px rgba(0,0,0,.55);color:#f1f3f4}
#crv-vb .crv-info .k{color:#b0bec5;margin:0 3px 0 10px}#crv-vb .crv-info .k:first-child{margin-left:0}
#crv-vb .crv-info b.act{color:#ff80ff}#crv-vb .crv-info .mut{color:#cfd8dc}
#crv-vb .crv-btns{display:flex;gap:4px;flex-wrap:wrap}
#crv-vb button.crv-a-confirm{background:#1b5e20}
#crv-vb button:disabled{opacity:.45}
body.crv-img #hud{left:auto;right:14px;top:auto;bottom:74px}
`;
function installUI(){ try { if (document.getElementById('crv-css')) return; const st = document.createElement('style'); st.id = 'crv-css'; st.textContent = CRV_CSS;
  document.head.appendChild(st); } catch (e) {} }
function typingTarget(t){ if (!t) return false; if (t.isContentEditable || /^(TEXTAREA|SELECT)$/.test(t.tagName || '')) return true;
  if (t.tagName !== 'INPUT') return false;                             // text-like inputs only (checkboxes / radios keep the shortcuts)
  return !/^(checkbox|radio|button|submit|reset|range|color|file|image)$/i.test(t.type || 'text'); }
function makeAPI(S, key){
  const store = (k, v) => { try { if (v === undefined) return JSON.parse(sessionStorage.getItem('crv-' + key + k) || 'null'); sessionStorage.setItem('crv-' + key + k, JSON.stringify(v)); } catch (e) { return null; } };
  const A = {mode: 'review', sel: S.selected || {}, drag: null, focusHe: store('focus_he'), redraw: () => {}};
  const opt = Object.assign({contours: true, ids: false, centres: true, alpha: 0.45, cells: true, cell_ids: false}, store('opt') || {});
  A.opt = opt;
  const disp = A.disp = loadDisp(key);
  A.setDisp = (k, v) => { disp[k] = v; const keep = Object.assign({}, disp); LS.set('crv-disp-v2', keep); if (k === 'focus') A.applyFilter(); };
  A.marks = {he: [], if: [], counts: null}; A.reviewed = new Map(); A.layout = 'side';
  const groups = S.contours || [];
  const hasCells = groups.some(G => G.kind === 'cell');
  for (const G of groups) G.bb = G.poly.map(P => { let a = 1e30, b = 1e30, c = -1e30, d = -1e30;
    for (let i = 0; i < P.length; i += 2) { a = Math.min(a, P[i]); c = Math.max(c, P[i]); b = Math.min(b, P[i+1]); d = Math.max(d, P[i+1]); } return [a, b, c, d]; });
  // layer visibility chosen in the side panel survives re-renders (scene changes after a verdict)
  const vis = store('vis') || {};
  for (const L of [].concat(S.images || [], S.points || [], S.polys || [])) if (L.id && vis[L.id] !== undefined) L.visible = vis[L.id];
  const applyCentres = () => { for (const L of (S.points || [])) { if (L._userVis === undefined) L._userVis = L.visible; L.visible = opt.centres ? L._userVis : false; } };
  const R = () => window.__regx || {st: {}};
  const dpr = () => window.devicePixelRatio || 1;
  const canvasWH = () => { const c = typeof document !== 'undefined' && document.getElementById ? document.getElementById('cv') : null;
    return c ? [c.width, c.height] : [800, 600]; };
  // same storage as the template's saveView(), so a re-render restores this view
  A.saveView = () => { const st = R().st, v = st.view; if (!S.view_key || !v) return; const [W, H] = canvasWH();
    try { sessionStorage.setItem('regx-view-' + S.view_key, JSON.stringify({k: v.k, cx: (W/2 - v.ox)/v.k, cy: (H/2 - v.oy)/v.k, mode: st.mode, alpha: st.alpha})); } catch (e) {} };
  A.centreOn = (q, k) => { const st = R().st; if (!st.view || !q) return; const [W, H] = canvasWH(); k = k || st.view.k;
    st.view = {k: k, ox: W/2 - k*q[0], oy: H/2 - k*q[1]}; st.touched = true; A.saveView(); };
  A.focusK = (um) => { const [W, H] = canvasWH(); return Math.min(W, H) / (um || CRV.FOCUS_UM); };
  A.focus = (q) => { const st = R().st; if (!st.view || !q) return; const kf = A.focusK();
    A.centreOn(q, st.view.k < 0.5 * kf ? kf : st.view.k); };           // zoomed out (overview) -> ~60 µm; otherwise keep the user's zoom
  A.selHe = () => (A.sel && A.sel.he_index !== undefined && A.sel.he_index !== null) ? A.sel.he_index : null;
  // 'dim' / 'only': reviewed H&E centres leave the template's point layers (dim: drawn faint by the overlay); the selected one stays
  A.applyFilter = () => { const f = disp.focus, hs = A.selHe();
    for (const L of (S.points || [])) { if (L.pick !== 'he') continue;
      if (!L._all) L._all = {xy: L.xy, idx: L.idx};
      if (f !== 'dim' && f !== 'only') { L.xy = L._all.xy; L.idx = L._all.idx; continue; }
      const xy = [], idx = [];
      for (let i = 0; i < L._all.idx.length; i++) { const h = L._all.idx[i]; if (A.reviewed.has(h) && h !== hs) continue; xy.push(L._all.xy[2*i], L._all.xy[2*i+1]); idx.push(h); }
      L.xy = xy; L.idx = idx; } };
  // review markers from Python ({he: [[index, x, y, code]], if: [[index, x, y]], counts}); never derived from a selection
  A.setMarks = (m) => { A.marks = m && typeof m === 'object' ? m : {he: [], if: [], counts: null}; A.reviewed = new Map();
    for (const r of (A.marks.he || [])) A.reviewed.set(r[0], r[3]); A.applyFilter(); A.updateBars(); };
  A.updateBars = () => {};
  // new selection from Python (typed ID, Enter, auto-advance, undo): focus when the nucleus changed
  A.setSel = (sel) => { A.sel = sel || {}; const h = A.selHe();
    if (h !== null && h !== A.focusHe) { A.focus(A.sel.he); }
    A.focusHe = h; store('focus_he', h); A.applyFilter(); A.updateBars(); };
  const cands = (h) => (S.cand_table && S.cand_table[String(h)]) || [];
  const defaultActive = (h) => { const c = cands(h), p = S.partner ? S.partner[String(h)] : undefined;
    if (p !== undefined && c.some(r => r[0] === p)) return p; return c.length ? c[0][0] : (p === undefined ? null : p); };
  const status = (txt) => { if (A.msg) A.msg.textContent = txt; };
  A.panel = (side, el, redraw) => {
    A.redraw = redraw;
    installUI();
    const help = el('details', {className: 'crv-help'}); help.appendChild(el('summary', {}, 'マウス・キー操作'));
    help.appendChild(el('div', {style: 'color:var(--mut)'}, '左クリック: H&E核を選択して拡大<br>候補の白い輪をクリック: 比較する候補を変更<br>'
      + 'Shift+クリック: 任意のIF核を対応先の候補に<br>ドラッグ: 移動 / ホイール: ズーム<br>キー: 1 対応確認 / 2 未特定 / 3 非観測 / 4 判断不能<br>'
      + 'Enter 次の未レビュー核 / Ctrl+Z 取り消し / Ctrl+Y やり直し / Esc 選択解除'));
    help.open = A.layout !== 'image';                                 // image-first: short floating panel
    A.msg = el('div', {style: 'margin-top:4px;color:#ffeb3b;min-height:1.4em'});
    const row = el('div', {style: 'margin-top:4px;display:flex;gap:4px;flex-wrap:wrap'});
    for (const um of (S.focus_windows || [30, 60, 120])) { const b = el('button', {}, um + ' µm'); b.onclick = () => A.zoomWin(um); row.appendChild(b); }
    // template controls (display mode, opacity, layers, ...) are moved under 「詳細設定」 below the review controls
    const tmpl = Array.from(side.childNodes);
    const keepTop = [];                                                 // banners + frame note + display mode + moving opacity stay on top
    let nh4 = 0; for (const n of tmpl) { if (n.tagName === 'H4') nh4++; if (nh4 > 2) break; keepTop.push(n); }
    const adv = el('details', {className: 'crv-adv'}); adv.appendChild(el('summary', {}, '詳細設定（画像・レイヤー・チェッカー・リセット）'));
    for (const n of tmpl) if (!keepTop.includes(n)) adv.appendChild(n);
    adv.open = A.layout !== 'image'; A.adv = adv; A.help = help;
    side.appendChild(help); side.appendChild(A.msg);
    side.appendChild(el('div', {style: 'color:var(--mut);margin-top:6px'}, '選択核の周辺を表示')); side.appendChild(row);
    const lb = el('button', {style: 'margin-top:6px', id: 'crv-tolayout'}, '画像優先レイアウトへ'); lb.onclick = () => A.setLayout(A.layout === 'image' ? 'side' : 'image', true);
    side.appendChild(lb); A.layoutBtn = lb;
    // ---- review markers
    side.appendChild(el('h4', {}, 'レビュー状態'));
    const chkD = (parent, k, label) => { const l = el('label'); const c = el('input', {type: 'checkbox', checked: !!disp[k]}); c.dataset.disp = k;
      c.onchange = () => { A.setDisp(k, c.checked); redraw(); }; l.appendChild(c); l.appendChild(document.createTextNode(label)); parent.appendChild(l); return c; };
    chkD(side, 'marks', 'マーカー（✓ 対応確認 ? 未特定 − 非観測 ! 判断不能）');
    const fs = el('select', {id: 'crv-focus'}); for (const [k, v] of Object.entries(CRV.FOCUS)) fs.appendChild(el('option', {value: k}, v));
    fs.value = disp.focus; fs.onchange = () => { A.setDisp('focus', fs.value); redraw(); }; side.appendChild(fs);
    A.prog = el('div', {className: 'crv-prog', style: 'color:var(--mut);margin-top:4px'}); side.appendChild(A.prog);
    // ---- segmentation outlines: nucleus and whole-cell, independent style
    side.appendChild(el('h4', {}, 'セグメンテーション表示'));
    const chk = (k, label) => { const l = el('label'); const c = el('input', {type: 'checkbox', checked: !!opt[k]});
      c.onchange = () => { opt[k] = c.checked; store('opt', opt); if (k === 'centres') applyCentres(); redraw(); };
      l.appendChild(c); l.appendChild(document.createTextNode(label)); side.appendChild(l); };
    const slider = (k, label, lo, hi, step, unit) => { const w = el('div', {className: 'crv-sl'}); const t = el('span'); const r = el('input', {type: 'range', min: lo, max: hi, step: step, value: disp[k]});
      r.dataset.disp = k; const show = () => { t.textContent = label + ' ' + (+disp[k]).toFixed(step < 0.1 ? 2 : 1) + (unit || ''); };
      r.oninput = () => { A.setDisp(k, +r.value); show(); redraw(); }; show(); w.appendChild(t); w.appendChild(r); side.appendChild(w); };
    chk('contours', '核輪郭（実線・拡大時に表示）'); chk('ids', '核ID（さらに拡大時）'); chk('centres', '核中心点');
    slider('nuc_alpha', '核輪郭の不透明度', CRV.AR[0], CRV.AR[1], 0.05); slider('nuc_w', '核輪郭の線幅', CRV.WR[0], CRV.WR[1], 0.1, ' px');
    chkD(side, 'nuc_halo', '核輪郭に暗い縁取り');
    if (hasCells) { chk('cells', '細胞全体の輪郭（破線）'); chk('cell_ids', '細胞ID（さらに拡大時）');
      slider('cell_alpha', '細胞輪郭の不透明度', CRV.AR[0], CRV.AR[1], 0.05); slider('cell_w', '細胞輪郭の線幅', CRV.WR[0], CRV.WR[1], 0.1, ' px');
      chkD(side, 'cell_halo', '細胞輪郭に暗い縁取り'); }
    const rs = el('button', {style: 'margin-top:4px'}, '輪郭の設定を初期値に');
    rs.onclick = () => { for (const k of ['nuc_alpha', 'nuc_w', 'nuc_halo', 'cell_alpha', 'cell_w', 'cell_halo']) disp[k] = CRV.DISP[k]; A.setDisp('nuc_w', disp.nuc_w);
      for (const c of side.querySelectorAll('input[data-disp]')) { if (c.type === 'checkbox') c.checked = !!disp[c.dataset.disp]; else { c.value = disp[c.dataset.disp]; c.oninput(); } } redraw(); };
    side.appendChild(rs);
    side.appendChild(el('div', {style: 'color:var(--mut)'}, groups.length ? '線幅は画面上の CSS px（高解像度の画面でも同じ太さ）。選択中の核（黄）・比較中の候補（マゼンタ）・候補（白破線）・現在の対応先（緑）は常に通常の輪郭より太く表示します。細胞輪郭にはレビューのマーカーを付けません（核と1対1ではないため）。' : '輪郭データなし（中心点でレビュー）'));
    for (const n of keepTop) side.insertBefore(n, help);
    side.appendChild(adv);
    applyCentres(); A.applyFilter(); buildBars(side, el); keepCentreOnResize();
  };
  A.zoomWin = (um) => { const q = A.sel.he; if (q) { A.centreOn(q, A.focusK(um)); A.redraw(); } else status('核を選択すると、その周辺を拡大します'); };
  A.resetView = () => { const st = R().st, b = S.bounds, [W, H] = canvasWH(); if (!b || W < 2) return; const k = Math.min(W / (b[2]-b[0]), H / (b[3]-b[1])) * 0.95;
    st.view = {k: k, ox: W/2 - k*(b[0]+b[2])/2, oy: H/2 - k*(b[1]+b[3])/2}; st.touched = true; A.saveView(); A.redraw(); };
  const panelOpen = () => { const v = LS.get('crv-panel-open'); return v === null ? true : !!v; };
  // ---- image-first layout: toolbar (top) + verdict bar (bottom) over the canvas, side panel floating (collapsible)
  function buildBars(side, el){
    const wrap = document.getElementById('wrap'); if (!wrap) return;
    for (const id of ['crv-tb', 'crv-vb']) { const o = document.getElementById(id); if (o) o.remove(); }
    const tb = el('div', {id: 'crv-tb'});
    const tg = el('button', {id: 'crv-paneltg', title: '表示設定のパネルを開く／閉じる'});
    const setOpen = (o) => { LS.set('crv-panel-open', !!o); document.body.classList.toggle('crv-closed', !o); tg.textContent = o ? '⚙ 表示設定 ▴' : '⚙ 表示設定 ▾'; };
    tg.onclick = () => setOpen(document.body.classList.contains('crv-closed')); tb.appendChild(tg); setOpen(panelOpen());
    for (const um of (S.focus_windows || [30, 60, 120])) { const b = el('button', {}, um + ' µm'); b.onclick = () => A.zoomWin(um); tb.appendChild(b); }
    const rb = el('button', {title: 'ROI全体を表示'}, '全体'); rb.onclick = () => A.resetView(); tb.appendChild(rb);
    const prog = el('span', {className: 'crv-prog'}); tb.appendChild(prog);
    const back = el('button', {id: 'crv-toside', title: '判定パネルを画像の右に置く従来のレイアウト'}, '従来レイアウト'); back.onclick = () => A.setLayout('side', true); tb.appendChild(back);
    const vb = el('div', {id: 'crv-vb'});
    const info = el('div', {className: 'crv-info'}); vb.appendChild(info);
    const btns = el('div', {className: 'crv-btns'});
    for (const [act, lab] of [['confirm', '1 対応確認'], ['not_identified', '2 未特定'], ['absent', '3 非観測'], ['uncertain', '4 判断不能'],
                              ['next', '⏎ 次へ'], ['undo', '↶'], ['redo', '↷'], ['deselect', 'Esc']]) {
      const b = el('button', {className: 'crv-a-' + act, title: {undo: '取り消す (Ctrl+Z)', redo: 'やり直す (Ctrl+Y)', deselect: '選択解除 (Esc)', next: '次の未レビュー核 (Enter)'}[act] || lab});
      b.textContent = lab; b.dataset.act = act; b.onclick = () => { A.act(act); A.redraw(); }; btns.appendChild(b); }
    vb.appendChild(btns);
    wrap.appendChild(tb); wrap.appendChild(vb);
    for (const E of [side, tb, vb]) for (const t of ['pointerdown', 'pointerup', 'pointermove', 'click', 'dblclick', 'wheel', 'contextmenu'])
      E.addEventListener(t, (e) => { e.stopPropagation(); }, {passive: true});      // panel operations never reach the canvas
    A.tb = tb; A.vb = vb;
    A.updateBars = () => {
      const c = (A.marks || {}).counts, txt = c ? ('レビュー済み ' + c.reviewed + ' / ' + c.total + '（' + c.pct.toFixed(1) + '%）  ✓' + c.confirmed_match
        + ' ?' + c.not_identified + ' −' + c.absent + ' !' + c.uncertain + (c.released ? '  解除のみ ' + c.released : '')) : '';
      prog.textContent = txt; if (A.prog) A.prog.textContent = txt;
      if (A.layoutBtn) A.layoutBtn.textContent = A.layout === 'image' ? '従来レイアウトへ' : '画像優先レイアウトへ';
      const sp = A.sel || {}, h = A.selHe(), I = sp.info || {};
      if (h === null) { info.innerHTML = '<span class="mut">H&amp;E核を左クリックすると、ここで判定できます（ドラッグ: 移動 / ホイール: ズーム）</span>'; }
      else { const he = I.he || (S.he_ids ? S.he_ids[String(h)] : h);
        const act = sp.active === undefined || sp.active === null ? 'なし' : (I.active_index === sp.active && I.active ? I.active : ('IF index ' + sp.active));
        info.innerHTML = ''; const add = (k, v, cls) => { const s1 = el('span', {className: 'k'}); s1.textContent = k; const s2 = el('b', {className: cls || ''}); s2.textContent = v; info.appendChild(s1); info.appendChild(s2); };
        add('H&E核', he); add('自動', I.auto || '…'); add('レビュー', I.review || '…', 'rv'); add('比較中', act, 'act'); }
      for (const b of btns.children) b.disabled = (h === null && b.dataset.act !== 'next' && b.dataset.act !== 'undo' && b.dataset.act !== 'redo'); };
    A.updateBars();
  }
  function keepCentreOnResize(){                                        // a wider / narrower canvas keeps the view centre (layout switch)
    if (typeof ResizeObserver === 'undefined') return; if (window.__crvRo) window.__crvRo.disconnect();
    const cv = document.getElementById('cv'); let last = null;
    window.__crvRo = new ResizeObserver(() => { const st = R().st, W = cv.width, H = cv.height;
      if (last && last[0] > 2 && W > 2 && st.view && st.touched && (W !== last[0] || H !== last[1])) { st.view.ox += (W - last[0]) / 2; st.view.oy += (H - last[1]) / 2; A.saveView(); A.redraw(); }
      last = [W, H]; });
    window.__crvRo.observe(cv);
  }
  // ---- hit testing (world µm; tolerance CLICK CSS px -> device px -> µm)
  const nearest = (role, w, tol2) => { let best = -1, bd = tol2, xy = null;
    for (const L0 of (S.points || [])) { if (L0.pick !== role || !(L0.visible || (!opt.centres && L0._userVis))) continue;
      const L = (L0._all && disp.focus !== 'only') ? L0._all : L0;
      for (let i = 0, n = L.xy.length / 2; i < n; i++) { const dx = L.xy[2*i] - w[0], dy = L.xy[2*i+1] - w[1], d = dx*dx + dy*dy;
        if (d < bd) { bd = d; best = L.idx[i]; xy = [L.xy[2*i], L.xy[2*i+1]]; } } }
    return best >= 0 ? {index: best, d2: bd, xy: xy} : null; };
  A.pickAt = (w, e) => {
    const v = R().st.view; const tol = CRV.CLICK * dpr() / v.k, tol2 = tol * tol;
    if (A.mode === 'view') return null;
    if (A.mode === 'pick_he' || A.mode === 'pick_if') { const r = nearest(A.mode === 'pick_he' ? 'he' : 'if', w, tol2);
      return r ? {kind: 'nucleus', role: A.mode === 'pick_he' ? 'he' : 'if', index: r.index, xy: r.xy} : null; }
    if (e && e.shiftKey) { const r = nearest('if', w, tol2); return r ? {kind: 'nucleus', role: 'if', index: r.index, xy: r.xy} : null; }
    const h = nearest('he', w, tol2); let c = null; const hs = A.selHe();
    if (hs !== null) for (const r of cands(hs)) { const dx = r[1] - w[0], dy = r[2] - w[1], d = dx*dx + dy*dy; if (d < (c ? c.d2 : tol2)) c = {index: r[0], d2: d, xy: [r[1], r[2]]}; }
    if (c && (!h || c.d2 <= h.d2)) return {kind: 'candidate', he: hs, index: c.index, xy: c.xy};
    return h ? {kind: 'nucleus', role: 'he', index: h.index, xy: h.xy} : null; };
  A.click = (w, e) => {
    const p = A.pickAt(w, e); if (!p) { if (A.mode === 'review') status(''); return; }
    if (A.mode !== 'review') { emit({kind: p.kind, role: p.role, index: p.index}); return; }
    if (p.kind === 'nucleus' && p.role === 'he') {                    // optimistic: highlight + focus now, Python fills in the rest
      if (p.index !== A.selHe()) A.sel = {he_index: p.index, he: p.xy, candidates: cands(p.index).map(r => [r[1], r[2]]),
        cand_index: cands(p.index).map(r => r[0]), cand_rank: cands(p.index).map(r => r[3]), active: defaultActive(p.index)};
      A.focus(p.xy); A.focusHe = p.index; store('focus_he', p.index); status('H&E核 ' + (S.he_ids ? S.he_ids[String(p.index)] : p.index) + ' を選択');
      A.applyFilter(); A.updateBars();
      emit({kind: 'nucleus', role: 'he', index: p.index}); return; }
    if (p.kind === 'candidate') { A.sel = Object.assign({}, A.sel, {active: p.index}); status('比較する候補を変更'); A.updateBars();
      emit({kind: 'candidate', he: p.he, index: p.index}); return; }
    A.sel = Object.assign({}, A.sel, {if: p.xy, if_index: p.index, active: p.index}); status('IF核を対応先の候補に追加');
    emit({kind: 'nucleus', role: 'if', index: p.index}); };
  // ---- pointer: press / move / release (template routes them here because mode != 'view')
  A.down = (w, e) => { if (e && e.button !== undefined && e.button !== 0) return; const v = R().st.view; if (!v) return;
    A.drag = {x: e ? e.clientX : 0, y: e ? e.clientY : 0, ox: v.ox, oy: v.oy, moved: false}; };
  A.move = (w, e) => { const d = A.drag; if (!d || !e) return false; const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) <= CRV.DRAG) return false;
    d.moved = true; const st = R().st; st.touched = true; st.view.ox = d.ox + dx * dpr(); st.view.oy = d.oy + dy * dpr();
    if (e.target && e.target.style) e.target.style.cursor = 'grabbing'; return true; };
  A.up = (w, e) => { const d = A.drag; A.drag = null; if (e && e.target && e.target.style) e.target.style.cursor = 'grab';
    if (d && d.moved) { A.saveView(); return; }                       // end of a drag: never a selection
    if (!d && e) return;                                               // release without our press (other button)
    A.click(w, e); };
  // ---- keyboard (in the viewer and in the page around it); typing in inputs is never a shortcut
  A.key = (e) => {
    if (typingTarget(e.target) || e.altKey || e.metaKey) return false;
    const k = (e.key || '').toLowerCase(); let act = null;
    if (e.ctrlKey) { if (k === 'z' && !e.shiftKey) act = 'undo'; else if (k === 'y' || (k === 'z' && e.shiftKey)) act = 'redo'; }
    else if (!e.shiftKey && CRV.KEYS[e.key]) act = CRV.KEYS[e.key];
    else if (e.key === 'Enter' && !e.shiftKey) act = 'next';
    else if (e.key === 'Escape') act = 'deselect';
    if (!act) return false;
    if (e.preventDefault) e.preventDefault(); if (e.stopPropagation) e.stopPropagation();
    A.act(act); return true; };
  A.act = (act) => {
    if (act === 'deselect') { A.sel = {}; A.focusHe = null; store('focus_he', null); status('選択を解除'); A.applyFilter(); A.updateBars(); A.redraw(); emit({kind: 'deselect'}); return; }
    const h = A.selHe();
    if (Object.values(CRV.KEYS).includes(act) && h === null) { status('先にH&E核を選択してください'); return; }
    emit({kind: 'key', action: act, he: h, active: (A.sel && A.sel.active !== undefined) ? A.sel.active : null}); };
  A.setLayout = (lay, user) => { A.layout = lay === 'image' ? 'image' : 'side';
    try { document.body.classList.toggle('crv-img', A.layout === 'image'); } catch (e) {}
    if (user) { try { localStorage.setItem('crv-layout', A.layout); } catch (e) {} emit({kind: 'layout', layout: A.layout}); }
    if (A.help) A.help.open = A.layout !== 'image'; if (A.adv) A.adv.open = A.layout !== 'image';
    A.updateBars(); };
  // review markers: a symbol in a dark badge with a light rim (readable on H&E and IF), up-right of the centre so that the
  // centre and the outline stay visible; IF nuclei that are the partner of a confirmed match get a square badge (not an IF review)
  const drawMarks = (ctx, v, W, H) => {
    const d = dpr(), M = A.marks || {}, st = A.markStats = {he: 0, if: 0, culled: 0, lod: false};
    if (!disp.marks) return;
    const hs = A.selHe(), kc = v.k / d, vis = [];
    for (const m of (M.he || [])) { const x = m[1]*v.k + v.ox, y = m[2]*v.k + v.oy; if (x < -20 || y < -20 || x > W + 20 || y > H + 20) { st.culled++; continue; }
      if (disp.focus === 'only' && m[0] !== hs) { st.culled++; continue; } vis.push([x, y, m[3]]); }
    const pv = []; for (const m of (M.if || [])) { const x = m[1]*v.k + v.ox, y = m[2]*v.k + v.oy; if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue; pv.push([x, y]); }
    if ((kc < CRV.MARK_K && vis.length + pv.length > CRV.MARK_SPARSE) || vis.length + pv.length > CRV.MARK_MAX) { st.lod = true; return; }   // too dense: none
    const off = Math.max(7 * d, Math.min(15 * d, 4.5 * v.k)), r = 6.5 * d;
    ctx.save(); ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = 'bold ' + Math.round(11 * d) + 'px sans-serif';
    for (const [x0, y0] of pv) { const x = x0 + off * 0.75, y = y0 + off * 0.75; ctx.fillStyle = 'rgba(0,0,0,0.72)'; ctx.fillRect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
      ctx.lineWidth = 1.3 * d; ctx.strokeStyle = CRV.MCOL.p; ctx.strokeRect(x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
      if (ctx.fillText) { ctx.fillStyle = CRV.MCOL.p; ctx.fillText(CRV.SYM.c, x, y + 0.5 * d); } st.if++; }
    for (const [x0, y0, c] of vis) { const x = x0 + off * 0.75, y = y0 - off * 0.75; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832);
      ctx.fillStyle = 'rgba(0,0,0,0.72)'; ctx.fill(); ctx.lineWidth = 1.3 * d; ctx.strokeStyle = 'rgba(255,255,255,0.92)'; ctx.stroke();
      if (ctx.fillText) { ctx.fillStyle = CRV.MCOL[c] || '#fff'; ctx.fillText(CRV.SYM[c] || '', x, y + 0.5 * d); } st.he++; }
    ctx.restore(); };
  A.overlay = (ctx, v) => {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    const ring = (q, c, r, w) => { if (!q) return; ctx.beginPath(); ctx.arc(q[0]*v.k + v.ox, q[1]*v.k + v.oy, r, 0, 6.2832); ctx.lineWidth = w || 2.5; ctx.strokeStyle = c; ctx.stroke(); };
    const sp = A.sel || {};
    const W = ctx.canvas.width, H = ctx.canvas.height;
    const vx0 = -v.ox / v.k, vy0 = -v.oy / v.k, vx1 = (W - v.ox) / v.k, vy1 = (H - v.oy) / v.k;
    const path = (P) => { ctx.beginPath(); for (let i = 0; i < P.length; i += 2) { const x = P[i]*v.k + v.ox, y = P[i+1]*v.k + v.oy; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); } ctx.closePath(); };
    A.drawn = 0;
    const d = dpr(), f = disp.focus, hs = A.selHe(), rvw = A.reviewed;
    // one path per bucket, optional dark halo underneath; widths / dashes in CSS px x dpr
    const strokeAll = (P, color, alpha, lw, dash, halo) => { if (!P.length || alpha <= 0) return; ctx.save(); ctx.lineJoin = 'round';
      ctx.beginPath(); for (const Q of P) for (let i = 0; i < Q.length; i += 2) { const x = Q[i]*v.k + v.ox, y = Q[i+1]*v.k + v.oy; if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); if (i + 2 >= Q.length) ctx.closePath(); }
      if (halo) { ctx.globalAlpha = Math.min(1, alpha + 0.1); ctx.setLineDash([]); ctx.strokeStyle = 'rgba(0,0,0,0.85)'; ctx.lineWidth = lw + 2.5 * d; ctx.stroke(); }
      ctx.globalAlpha = alpha; ctx.setLineDash((dash || []).map(x => x * d)); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke(); ctx.restore(); A.drawn += P.length; };
    A.lineStyle = {nuc: [disp.nuc_w * d, disp.nuc_alpha, !!disp.nuc_halo], cell: [disp.cell_w * d, disp.cell_alpha, !!disp.cell_halo]};
    {                                                                 // level of detail: outlines only when zoomed in; viewport culling
      for (const G of groups) { if (G.visible === false) continue; const cell = G.kind === 'cell';
        if (cell ? (!opt.cells || v.k < (S.cell_min_k || 0.6)) : (!opt.contours || v.k < (S.contour_min_k || 1.2))) continue;
        const [lw0, al, halo] = cell ? A.lineStyle.cell : A.lineStyle.nuc, lw = lw0 * (G.wmul || 1);
        const isHe = !cell && G.role === 'he' && G.idx, norm = [], faint = [], strong = [];
        for (let j = 0; j < G.poly.length; j++) { const b = G.bb[j]; if (b[2] < vx0 || b[0] > vx1 || b[3] < vy0 || b[1] > vy1) continue;
          if (isHe && f !== 'all') { const h = G.idx[j], r = rvw.has(h) && h !== hs;
            if (r && f === 'only') continue; if (r) { faint.push(G.poly[j]); continue; } if (f === 'emph') { strong.push(G.poly[j]); continue; } }
          norm.push(G.poly[j]); }
        strokeAll(norm, G.color, al, lw, G.dash, halo);
        strokeAll(faint, G.color, al * (f === 'dim' ? 0.3 : 0.55), lw, G.dash, false);
        strokeAll(strong, G.color, Math.min(1, al + 0.15), lw + 1.2 * d, G.dash, true); }
    }
    // reviewed centres removed from the point layers in 'dim' mode: drawn faint here
    if (f === 'dim' && opt.centres) { ctx.save(); ctx.globalAlpha = 0.25; const st = R().st;
      for (const L of (S.points || [])) { if (L.pick !== 'he' || !L._all || !L.visible) continue; ctx.fillStyle = L.color;
        const r = Math.max(0.6, (L.r || 2.5) * (st.ptsize || 1) * Math.min(1.5, Math.max(0.5, Math.sqrt(v.k))));
        for (let i = 0; i < L._all.idx.length; i++) { const h = L._all.idx[i]; if (!rvw.has(h) || h === hs) continue; const x = L._all.xy[2*i]*v.k + v.ox, y = L._all.xy[2*i+1]*v.k + v.oy;
          if (x < -5 || y < -5 || x > W + 5 || y > H + 5) continue; ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill(); } }
      ctx.restore(); }
    // 'emph': a light ring around every unreviewed centre on screen (LOD: only while they are not too dense)
    if (f === 'emph') { const pts = []; for (const L of (S.points || [])) { if (L.pick !== 'he' || !L.visible) continue; const src = L._all || L;
        for (let i = 0; i < src.idx.length; i++) { const h = src.idx[i]; if (rvw.has(h)) continue; const x = src.xy[2*i]*v.k + v.ox, y = src.xy[2*i+1]*v.k + v.oy;
          if (x < -8 || y < -8 || x > W + 8 || y > H + 8) continue; pts.push([x, y]); } }
      if (v.k / d >= 0.5 || pts.length <= 400) { ctx.save(); ctx.lineWidth = 1.6 * d; const rr = Math.max(5 * d, Math.min(14 * d, 3.5 * v.k));
        for (const [x, y] of pts) { ctx.beginPath(); ctx.arc(x, y, rr, 0, 6.2832); ctx.strokeStyle = 'rgba(0,0,0,0.7)'; ctx.lineWidth = 3.2 * d; ctx.stroke();
          ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.6 * d; ctx.stroke(); } ctx.restore(); }
      A.emphDrawn = pts.length; }
    if ((opt.ids || opt.cell_ids) && v.k >= (S.label_min_k || 4)) {
      ctx.save(); const fs = Math.max(9, Math.min(14, v.k * 1.1)); ctx.font = fs + 'px sans-serif'; ctx.textBaseline = 'bottom'; let nl = 0;
      for (const G of groups) { if (!G.ids || G.visible === false || !(G.kind === 'cell' ? (opt.cell_ids && opt.cells) : opt.ids)) continue; ctx.fillStyle = G.label_color || G.color;
        for (let j = 0; j < G.ids.length && nl < 800; j++) { const q = G.at[j]; if (q[0] < vx0 || q[0] > vx1 || q[1] < vy0 || q[1] > vy1) continue;
          ctx.fillText(String(G.ids[j]), q[0]*v.k + v.ox + 3, q[1]*v.k + v.oy - 3); nl++; } }
      ctx.restore();
    }
    // highlighted outlines: always thicker than the normal ones (and with a dark edge), so that normal / selected / compared /
    // candidate / partner stay distinguishable at any style setting
    const nw = A.lineStyle.nuc[0], cw = A.lineStyle.cell[0];
    const hl = (P, c, w, dash, base) => { if (!P || !P.length) return; const lw = Math.max(w * d, base + w * 0.5 * d); ctx.save(); ctx.lineJoin = 'round';
      ctx.setLineDash([]); ctx.lineWidth = lw + 2 * d; ctx.strokeStyle = 'rgba(0,0,0,0.6)'; path(P); ctx.stroke();
      ctx.setLineDash((dash || []).map(x => x * d)); ctx.lineWidth = lw; ctx.strokeStyle = c; path(P); ctx.stroke(); ctx.restore(); };
    if (opt.cells) { for (const P of (sp.cand_cell_polys || [])) hl(P, '#ffcc80', 1.4, [7, 4], cw);
      for (const P of (sp.he_cell_polys || [])) hl(P, '#ff9800', 2.4, [8, 4], cw); for (const P of (sp.if_cell_polys || [])) hl(P, '#ff6d00', 2.4, [8, 4], cw); }
    for (const P of (sp.cand_polys || [])) hl(P, '#ffffff', 1.6, [4, 3], nw);
    hl(sp.active_poly, '#ff40ff', 2.6, null, nw);
    hl(sp.he_poly, '#ffeb3b', 2.6, null, nw); hl(sp.if_poly, '#00e5ff', 2.6, null, nw);
    const ci = sp.cand_index || [], cr = sp.cand_rank || [];
    (sp.candidates || []).forEach((q, i) => { const isAct = ci[i] !== undefined && ci[i] === sp.active, isCur = ci[i] !== undefined && ci[i] === sp.partner;
      ring(q, isAct ? '#ff40ff' : (isCur ? '#00e676' : '#ffffff'), isAct ? 8 : 6, isAct ? 3 : 2);
      if (cr[i] !== undefined && v.k >= 1.5 && ctx.fillText) { ctx.save(); ctx.font = '12px sans-serif'; ctx.fillStyle = isAct ? '#ff40ff' : '#ffffff';
        ctx.fillText('#' + cr[i], q[0]*v.k + v.ox + 8, q[1]*v.k + v.oy - 6); ctx.restore(); } });
    if (sp.active_xy && !(sp.cand_index || []).includes(sp.active)) ring(sp.active_xy, '#ff40ff', 8, 3);
    ring(sp.he, '#ffeb3b', 10, 3); ring(sp.if, '#00e5ff', 9);
    drawMarks(ctx, v, W, H);
    // remember the side-panel layer toggles (checked state lives on the layer objects)
    const now = {}; for (const L of [].concat(S.images || [], S.points || [], S.polys || [])) if (L.id) now[L.id] = (L._userVis !== undefined ? L._userVis : L.visible);
    const js = JSON.stringify(now); if (js !== A._vis) { A._vis = js; store('vis', now); }
  };
  return A;
}
let lastScene = null, lastSel = null, lastMarks = null, API = null;
function onKey(e){ if (!API || API.mode !== 'review') return;
  try { const fe = window.frameElement; if (fe && !fe.getClientRects().length) return; } catch (err) {}   // tab not shown
  if (API.key(e)) { try { API.redraw(); } catch (err) {} } }
window.addEventListener('keydown', onKey);
try { const pd = window.parent && window.parent.document;            // shortcuts also work with the focus on the page around the viewer
  if (pd && pd.addEventListener) { if (window.parent.__crvKey) pd.removeEventListener('keydown', window.parent.__crvKey, true);
    window.parent.__crvKey = onKey; pd.addEventListener('keydown', onKey, true); } } catch (err) {}
window.addEventListener('message', ev => { const d = ev.data; if (!d || d.type !== 'streamlit:render') return; const a = d.args;
  // layout: Python's choice, unless the browser remembers another one that Python has not heard of yet (first render of a session)
  const lay = a.layout === 'image' ? 'image' : 'side'; let mem = null; try { mem = localStorage.getItem('crv-layout'); } catch (err) {}
  if (!a.layout_synced && (mem === 'side' || mem === 'image') && mem !== lay) emit({kind: 'layout', layout: mem, from: 'browser'});
  else { try { localStorage.setItem('crv-layout', lay); } catch (err) {} }
  try { document.body.classList.toggle('crv-img', lay === 'image'); } catch (err) {}
  try { const w = document.getElementById('wrap'); if (w && a.height) w.style.height = a.height + 'px'; } catch (err) {}   // index.html bakes the first height in
  if (a.scene_id !== lastScene) { lastScene = a.scene_id; lastSel = a.sel_id; lastMarks = a.marks_id; a.scene.selected = a.selected || {}; API = makeAPI(a.scene, a.view_key || 'default');
    API.layout = lay; API.setMarks(a.marks); boot(a.scene, API); API.setSel(a.selected); API.setLayout(lay); API.redraw(); }
  else { let ch = false;
    if (a.marks_id !== lastMarks) { lastMarks = a.marks_id; API.setMarks(a.marks); ch = true; }
    if (a.sel_id !== lastSel) { lastSel = a.sel_id; API.setSel(a.selected); ch = true; }
    if (lay !== API.layout) { API.setLayout(lay); ch = true; }
    if (ch) API.redraw(); }
  send('streamlit:setFrameHeight', {height: a.height + 24}); });
send('streamlit:componentReady', {apiVersion: 1});
""".replace("__CLICK__", str(CLICK_CSS_PX)).replace("__DRAG__", str(DRAG_CSS_PX)).replace("__FOCUS__", str(FOCUS_UM)) \
   .replace("__KEYS__", json.dumps(KEY_ACTIONS)) \
   .replace("__DISP__", json.dumps(DISPLAY_DEFAULTS)).replace("__WR__", json.dumps(WIDTH_RANGE)).replace("__AR__", json.dumps(ALPHA_RANGE)) \
   .replace("__FMODES__", json.dumps(FOCUS_MODES, ensure_ascii=False)).replace("__SYM__", json.dumps(MARK_SYMBOLS, ensure_ascii=False)) \
   .replace("__MCOL__", json.dumps(MARK_COLORS)).replace("__MARKK__", str(MARK_MIN_CSS_K)).replace("__MSPARSE__", str(MARK_SPARSE_N)) \
   .replace("__MMAX__", str(MARK_MAX_N))
_DIR = Path(__file__).resolve().parent / "interactive_cell_review"
_component = None


def pick_points_layer(layer_id, label, xy, idx, role, color, visible=True, radius=2.5):
    lay = viewer.points_layer(layer_id, label, xy, color, visible=visible, radius=radius)
    lay.update({"pick": role, "idx": [int(i) for i in np.asarray(idx).ravel()]})
    return lay


def contour_group(group_id, label, packed: dict, color, ids=None, at=None, visible=True, label_color=None, kind="nucleus", dash=None,
                  wmul=1.0, role=None):
    """Outlines drawn by the overlay (level of detail + viewport culling in the browser).  packed = Contours.pack(...).

    kind "nucleus" (solid, toggle 核輪郭 / 核ID) or "cell" (whole-cell outlines: dashed, toggle 細胞全体の輪郭 / 細胞ID)."""
    assert kind in ("nucleus", "cell"), kind
    g = {"id": group_id, "label": label, "color": color, "poly": packed["poly"], "idx": packed["idx"], "visible": visible, "kind": kind}
    if dash:
        g["dash"] = list(dash)
    if wmul != 1.0:
        g["wmul"] = float(wmul)
    if role:
        g["role"] = role                          # "he": H&E nucleus outlines (idx = HE index) follow the review-marker display
    if ids is not None:
        g["ids"] = [str(v) for v in ids]
        g["at"] = np.round(np.asarray(at, float).reshape(-1, 2), 2).tolist()
        if label_color:
            g["label_color"] = label_color
    return g


def segments_layer(layer_id, label, a, b, color, width=1.2, visible=True):
    """Many line segments drawn as one toggle (poly layer with `multi`)."""
    a, b = np.asarray(a, float).reshape(-1, 2), np.asarray(b, float).reshape(-1, 2)
    multi = [np.round([a[i, 0], a[i, 1], b[i, 0], b[i, 1]], 2).tolist() for i in range(len(a))]
    lay = viewer.poly_layer(layer_id, label, np.zeros((0, 2)), color, visible=visible, width=width, closed=False)
    lay["multi"] = multi
    return lay


def html(height: int = 720) -> str:
    return viewer._TEMPLATE.replace("__BOOT__", _BOOT).replace("__H__", str(int(height)))


def review_marks(verdicts: dict, he_xy: dict, if_xy, in_roi) -> dict:
    """Marker payload from ``Review.verdicts()`` (the human review only; the algorithm's matched state is never a marker).

    he: [[he_index, x, y, code]] for the 4 completed verdicts (code in MARK_SYMBOLS), placed at the mapped H&E centre;
    if: [[if_index, x, y]] for the IF partner of each confirmed match (a pointer to the partner, not a review of the IF side);
    counts: per status over the nuclei in the ROI; 'reviewed' = nuclei with one of the 4 verdicts in effect (one per nucleus,
    so re-reviewing never counts twice); 'released' (partner removed without a verdict) is counted apart and as unreviewed."""
    roi = [int(h) for h in in_roi]
    he, iff = [], []
    counts = {k: 0 for k in MARK_CODES}
    released = 0
    for h in roi:
        v = verdicts.get(h)
        if not v:
            continue
        stt = v["review_status"]
        if stt in MARK_CODES:
            counts[stt] += 1
            x, y = he_xy[h]
            he.append([h, round(float(x), 2), round(float(y), 2), MARK_CODES[stt]])
            if stt == "confirmed_match" and v.get("if_index") is not None and if_xy is not None:
                f = int(v["if_index"])
                iff.append([f, round(float(if_xy[f][0]), 2), round(float(if_xy[f][1]), 2)])
        elif stt == "released":
            released += 1
    n = len(roi)
    rev = sum(counts.values())
    return {"he": he, "if": iff, "counts": {**counts, "total": n, "reviewed": rev, "unreviewed": n - rev, "released": released,
                                             "pct": (100.0 * rev / n) if n else 0.0}}


def interactive(scene: dict, height: int = 720, key: str | None = None, view_key: str = "default", marks: dict | None = None,
                layout: str = "side", layout_synced: bool = True):
    """Returns the last event (see the module docstring) or None.  ``scene["selected"]`` is sent apart from the scene so that
    a new selection redraws in place; any other change re-renders the scene with the view (zoom / pan) and toggles kept.
    ``marks`` (review_marks) and ``layout`` ("side" | "image") are sent apart too (redraw in place).  ``layout_synced`` False:
    the browser may answer with its remembered layout ({kind: "layout", layout})."""
    global _component
    import streamlit.components.v1 as components
    if _component is None:
        _DIR.mkdir(exist_ok=True)
        f = _DIR / "index.html"
        h = html(height)
        if not f.is_file() or f.read_text() != h:
            f.write_text(h)
        _component = components.declare_component("regx_cell_review_viewer", path=str(_DIR))
    sc = {k: v for k, v in scene.items() if k != "selected"}
    sc["view_key"] = view_key                     # the template keeps zoom / pan per view_key across re-renders
    payload = json.dumps(sc, allow_nan=False)
    sel = json.dumps(scene.get("selected") or {}, allow_nan=False)
    sid = hashlib.sha1((payload + view_key).encode()).hexdigest()
    mk = json.dumps(marks or {"he": [], "if": [], "counts": None}, allow_nan=False)
    assert layout in LAYOUTS, layout
    return _component(scene=json.loads(payload), scene_id=sid, selected=json.loads(sel), sel_id=hashlib.sha1(sel.encode()).hexdigest(),
                      marks=json.loads(mk), marks_id=hashlib.sha1(mk.encode()).hexdigest(), layout=layout, layout_synced=bool(layout_synced),
                      height=height, view_key=view_key, key=key, default=None)
