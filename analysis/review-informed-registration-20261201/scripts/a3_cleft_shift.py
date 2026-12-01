"""A3: bundle-scale (perimysium cleft / vessel lumen) local shifts between H&E (pulled by the global transform) and IF.

Cleft map = large void (>= 300 µm²) of each section, smoothed at 6 µm.  Windows 300 µm, stride 100 µm, search ±80 µm (step 4 µm).
Then: coherence of the shift field; and whether the field moves the reviewed confirmed pairs closer (weak check, see REPORT).
Read-only.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates, zoom

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
import a1_review_vs_structure as A1                                   # noqa: E402
from src.registration_explorer import catalog                         # noqa: E402

R = 2.0                                  # µm per pixel for this analysis
WIN, STRIDE, MAXS, STEP = 300.0, 100.0, 80.0, 4.0


def cleft(kind, m):
    img, um = A1.load_level(m, A1.RES * 0.8)
    v, _ = A1.void_map(kind, img, um, A1.LARGE_VOID_UM2)            # 1 µm grid
    v = zoom(v.astype(np.float32), A1.RES / R, order=1)
    return gaussian_filter(v, 6.0 / R)


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def field_at(xy, cxy, v, sig=120.0):
    w = np.exp(-((xy[:, None] - cxy[None]) ** 2).sum(-1) / (2 * sig ** 2))
    return (w @ v) / np.maximum(w.sum(1, keepdims=True), 1e-12)


def main():
    S = catalog.load_manifest()[A1.SID]
    meta = json.loads((A1.AUTO / "auto_meta.json").read_text())
    M, t = np.array(meta["global"]["M"]), np.array(meta["global"]["t"])
    he, iff = cleft("HE", S.modality("HE")), cleft("IF", S.modality("IF"))
    H, W = iff.shape
    pad = int(MAXS / R) + 2
    yy, xx = (np.mgrid[-pad:H + pad, -pad:W + pad]) * R
    Mi = np.linalg.inv(M)
    hx = Mi[0, 0] * (xx - t[0]) + Mi[0, 1] * (yy - t[1]); hy = Mi[1, 0] * (xx - t[0]) + Mi[1, 1] * (yy - t[1])
    hp = map_coordinates(he, [hy / R, hx / R], order=1, cval=np.nan)       # HE in IF frame, padded by `pad`
    w, s, ms, st = int(WIN / R), int(STRIDE / R), int(MAXS / R), int(STEP / R)
    rows = []
    for y0 in range(0, H - w + 1, s):
        for x0 in range(0, W - w + 1, s):
            a = iff[y0:y0 + w, x0:x0 + w]
            if a.std() < 0.03:
                continue
            sc = {}
            for dy in range(-ms, ms + 1, st):
                for dx in range(-ms, ms + 1, st):
                    b = hp[pad + y0 - dy:pad + y0 - dy + w, pad + x0 - dx:pad + x0 - dx + w]
                    if not np.isfinite(b).all():
                        continue
                    sc[(dx, dy)] = ncc(a, b)
            if not sc:
                continue
            (bx, by), bv = max(sc.items(), key=lambda kv: kv[1])
            vals = np.array(list(sc.values()))
            # second peak at least 20 µm away (ambiguity)
            far = [v for (dx, dy), v in sc.items() if np.hypot(dx - bx, dy - by) * R >= 20]
            rows.append({"cx": (x0 + w / 2) * R, "cy": (y0 + w / 2) * R, "ncc0": sc.get((0, 0), np.nan), "ncc_best": bv,
                         "dx": bx * R, "dy": by * R, "second": max(far) if far else np.nan,
                         "edge": bool(max(abs(bx), abs(by)) >= ms - st + 1), "void_frac": float((a > 0.5).mean())})
    sh = pd.DataFrame(rows)
    sh["distinct"] = sh.ncc_best - sh.second
    sh.to_csv(HERE / "out/a3_cleft_shifts.csv", index=False)
    good = sh[(~sh.edge) & (sh.ncc_best >= 0.4) & (sh.distinct >= 0.05)]
    cxy, v = good[["cx", "cy"]].to_numpy(), good[["dx", "dy"]].to_numpy()
    loo = []
    for i in range(len(good)):
        m_ = np.arange(len(good)) != i
        loo.append(field_at(cxy[i:i + 1], cxy[m_], v[m_], 150.0)[0])
    loo = np.array(loo)
    out = {"windows": int(len(sh)), "good": int(len(good)), "ncc0_median_all": float(sh.ncc0.median()),
           "ncc_best_median_all": float(sh.ncc_best.median()),
           "good_ncc0_median": float(good.ncc0.median()), "good_ncc_best_median": float(good.ncc_best.median()),
           "good_shift_median_um": float(np.median(np.hypot(*v.T))), "good_shift_max_um": float(np.hypot(*v.T).max()),
           "good_mean_shift_um": v.mean(0).tolist(),
           "good_loo_err_median_um": float(np.median(np.hypot(*(v - loo).T))),
           "good_mean_only_err_median_um": float(np.median(np.hypot(*(v - v.mean(0)).T)))}
    # reviewed pairs under the cleft field (HE point moved by the field at its mapped location)
    df = pd.read_csv(HERE / "out/a1_nuclei.csv")
    c = df[df.verdict == "confirmed_match"]
    mxy = c[["mapped_x", "mapped_y"]].to_numpy(); rv = c[["res_dx", "res_dy"]].to_numpy()
    f = field_at(mxy, cxy, v, 150.0) if len(good) else np.zeros_like(rv)
    out["confirmed_residual_median_um"] = {"global": float(np.median(np.hypot(*rv.T))),
                                           "global+cleft_field": float(np.median(np.hypot(*(rv - f).T))),
                                           "global+mean_cleft_shift": float(np.median(np.hypot(*(rv - v.mean(0)).T)))}
    # chance level for nuclei after the field: nearest IF nucleus to the moved point
    if_pts, _ = catalog.load_nuclei(S.modality("IF"))
    from scipy.spatial import cKDTree
    allm = df[["mapped_x", "mapped_y"]].to_numpy()
    fa = field_at(allm, cxy, v, 150.0)
    out["all_roi_nn_to_if_median_um"] = {"global": float(np.median(cKDTree(if_pts).query(allm)[0])),
                                         "global+cleft_field": float(np.median(cKDTree(if_pts).query(allm + fa)[0]))}
    (HERE / "out/a3_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(15, 7.5))
    ext = (0, W * R, H * R, 0)
    hp0 = hp[pad:pad + H, pad:pad + W]
    ax[0].imshow(np.dstack([iff, np.nan_to_num(hp0), np.zeros_like(iff)]).clip(0, 1), extent=ext)
    ax[0].set_title("clefts/lumen: R=IF, G=H&E after the global transform (yellow = agree)")
    # H&E clefts pulled by global + cleft field
    gy, gx = np.mgrid[0:H, 0:W] * R
    fg = field_at(np.c_[gx.ravel(), gy.ravel()][::1], cxy, v, 150.0).reshape(H, W, 2) if len(good) else np.zeros((H, W, 2))
    src_x, src_y = gx - fg[..., 0], gy - fg[..., 1]
    hx2 = Mi[0, 0] * (src_x - t[0]) + Mi[0, 1] * (src_y - t[1]); hy2 = Mi[1, 0] * (src_x - t[0]) + Mi[1, 1] * (src_y - t[1])
    hp1 = map_coordinates(he, [hy2 / R, hx2 / R], order=1, cval=0)
    ax[1].imshow(np.dstack([iff, hp1, np.zeros_like(iff)]).clip(0, 1), extent=ext)
    ax[1].quiver(good.cx, good.cy, good.dx, good.dy, angles="xy", scale_units="xy", scale=0.5, color="cyan", width=0.004)
    bad = sh[~sh.index.isin(good.index)]
    ax[1].scatter(bad.cx, bad.cy, marker="x", c="w", s=20)
    ax[1].set_title("after global + cleft-guided smooth field (cyan x2; x = window rejected)")
    fig.tight_layout(); fig.savefig(HERE / "figures/a3_cleft_shift.jpg", dpi=95)
    out["ncc_whole_after"] = {"global": ncc(iff, np.nan_to_num(hp0)), "global+field": ncc(iff, hp1)}
    (HERE / "out/a3_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(out["ncc_whole_after"])


if __name__ == "__main__":
    main()
