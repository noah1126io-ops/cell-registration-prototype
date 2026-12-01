"""A4: how far down in scale do H&E and IF agree?  031-6_2 (nuclei 77% within 3 µm: near-identical sections, control) vs 031-8_6.

For each sample: H&E optical density and IF stain occupancy on a 1 µm grid; H&E pulled into the IF frame by the global transform.
Windows 160 µm; per-window best translation (±24 µm, 1 µm steps, at sigma 4 µm) so a small local error does not hide agreement.
Then NCC after that shift at sigma 1..32 µm, and nuclei: fraction of H&E nuclei with an IF nucleus within 3 / 5 µm (after the
window shift) vs the same with the window shift replaced by a random 30-60 µm offset (chance level for that density).
Read-only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates, shift as ndshift
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
import a1_review_vs_structure as A1                                   # noqa: E402
from src.registration_explorer import catalog                         # noqa: E402

R = 1.0
SAMPLES = {"031-6_2": "runs/cell_review/031-6_2/auto/auto-2a63830bb26f", "031-8_6": "runs/cell_review/031-8_6/auto/auto-a388a4f3df42"}
SIGMAS = (1, 2, 4, 8, 16, 32)
WIN, MAXS = 160, 24


def raw(kind, m):
    img, um = A1.load_level(m, R * 0.8)
    s = -np.log((img + 1.0) / 256.0).sum(-1) if kind == "HE" else np.maximum(img[..., 0], img[..., 1]) + img[..., 2]
    s = A1.regrid(s.astype(np.float32), um)
    lo, hi = np.percentile(s, [2, 98])
    return np.clip((s - lo) / (hi - lo), 0, 1)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def run(sid, auto):
    REPO = HERE.parents[1]
    S = catalog.load_manifest()[sid]
    meta = json.loads((REPO / auto / "auto_meta.json").read_text())
    M, t = np.array(meta["global"]["M"]), np.array(meta["global"]["t"])
    roi = meta["roi_if_frame"]
    he, iff = raw("HE", S.modality("HE")), raw("IF", S.modality("IF"))
    he_pts, _ = catalog.load_nuclei(S.modality("HE")); if_pts, _ = catalog.load_nuclei(S.modality("IF"))
    x0, y0, x1, y1 = [int(v / R) for v in roi]
    x1 = min(x1, iff.shape[1]); y1 = min(y1, iff.shape[0])
    pad = MAXS + 2
    yy, xx = np.mgrid[y0 - pad:y1 + pad, x0 - pad:x1 + pad] * R
    Mi = np.linalg.inv(M)
    hx = Mi[0, 0] * (xx - t[0]) + Mi[0, 1] * (yy - t[1]); hy = Mi[1, 0] * (xx - t[0]) + Mi[1, 1] * (yy - t[1])
    hp = map_coordinates(he, [hy / R, hx / R], order=1, cval=np.nan)
    ip = np.full_like(hp, np.nan); ip[pad:pad + (y1 - y0), pad:pad + (x1 - x0)] = iff[y0:y1, x0:x1]
    mapped = he_pts @ M.T + t
    tree = cKDTree(if_pts)
    rng = np.random.default_rng(0)
    rows = []
    sm = {s: (gaussian_filter(np.nan_to_num(hp), s), gaussian_filter(np.nan_to_num(ip), s)) for s in SIGMAS}
    H, W = hp.shape
    for wy in range(pad, H - pad - WIN + 1, WIN):
        for wx in range(pad, W - pad - WIN + 1, WIN):
            if not (np.isfinite(hp[wy - MAXS:wy + WIN + MAXS, wx - MAXS:wx + WIN + MAXS]).all() and np.isfinite(ip[wy:wy + WIN, wx:wx + WIN]).all()):
                continue
            a4, b4 = sm[4][1][wy:wy + WIN, wx:wx + WIN], sm[4][0]
            best = max(((ncc(a4, b4[wy - dy:wy - dy + WIN, wx - dx:wx - dx + WIN]), dx, dy)
                        for dy in range(-MAXS, MAXS + 1, 2) for dx in range(-MAXS, MAXS + 1, 2)))
            _, dx, dy = best
            row = {"sample": sid, "wx": wx, "wy": wy, "dx": dx * R, "dy": dy * R}
            for s in SIGMAS:
                a, b = sm[s][1][wy:wy + WIN, wx:wx + WIN], sm[s][0][wy - dy:wy - dy + WIN, wx - dx:wx - dx + WIN]
                row[f"ncc_s{s}"] = ncc(a, b)
                row[f"ncc0_s{s}"] = ncc(a, sm[s][0][wy:wy + WIN, wx:wx + WIN])
            # nuclei in this window (IF frame µm)
            X0, Y0 = (x0 - pad + wx) * R, (y0 - pad + wy) * R
            sel = (mapped[:, 0] >= X0) & (mapped[:, 0] < X0 + WIN * R) & (mapped[:, 1] >= Y0) & (mapped[:, 1] < Y0 + WIN * R)
            p = mapped[sel] + np.array([dx, dy]) * R
            if len(p) >= 5:
                d = tree.query(p)[0]
                ang = rng.uniform(0, 2 * np.pi); rr = rng.uniform(30, 60)
                dc = tree.query(p + rr * np.array([np.cos(ang), np.sin(ang)]))[0]
                row.update(n_he=int(len(p)), le3=float((d <= 3).mean()), le5=float((d <= 5).mean()),
                           le3_chance=float((dc <= 3).mean()), le5_chance=float((dc <= 5).mean()), nn_med=float(np.median(d)))
            rows.append(row)
    return pd.DataFrame(rows), {"n_he_roi": int(((mapped[:, 0] >= roi[0]) & (mapped[:, 0] <= roi[2]) & (mapped[:, 1] >= roi[1]) & (mapped[:, 1] <= roi[3])).sum())}


def main():
    REPO = HERE.parents[1]
    allr, out = [], {}
    for sid, auto in SAMPLES.items():
        d, info = run(sid, auto); allr.append(d)
        out[sid] = {"windows": int(len(d)), **info,
                    "ncc_after_window_shift_median": {s: float(d[f"ncc_s{s}"].median()) for s in SIGMAS},
                    "ncc_global_only_median": {s: float(d[f"ncc0_s{s}"].median()) for s in SIGMAS},
                    "window_shift_median_um": float(np.median(np.hypot(d.dx, d.dy))),
                    "nuclei_le3": float(d.le3.median()), "nuclei_le3_chance": float(d.le3_chance.median()),
                    "nuclei_le5": float(d.le5.median()), "nuclei_le5_chance": float(d.le5_chance.median())}
    pd.concat(allr).to_csv(HERE / "out/a4_windows.csv", index=False)
    (HERE / "out/a4_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for sid, c in (("031-6_2", "tab:blue"), ("031-8_6", "tab:red")):
        ax.plot(SIGMAS, [out[sid]["ncc_after_window_shift_median"][s] for s in SIGMAS], "o-", c=c, label=f"{sid} (window shift)")
        ax.plot(SIGMAS, [out[sid]["ncc_global_only_median"][s] for s in SIGMAS], "o--", c=c, alpha=0.5, label=f"{sid} (global only)")
    ax.set_xscale("log", base=2); ax.set_xlabel("smoothing sigma (µm)"); ax.set_ylabel("H&E vs IF NCC (median of 160 µm windows)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(HERE / "figures/a4_scale_profile.png", dpi=110)


if __name__ == "__main__":
    main()
