"""A2: is there a coherent local deformation signal in tissue structure (voids / lumen / clefts) that nuclei do not show?

1) All ROI nuclei: does the automatic correspondence quality depend on the distance to a large void?
2) Local shifts: HE structure map (pulled into the IF frame by the global transform) vs IF structure map, NCC in windows.
   Coherence of the shift field (LOO prediction from neighbours) and its agreement with the reviewed nuclear residuals.
Read-only.  Output: out/a2_*.csv / json, figures/a2_*.png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts")); sys.path.insert(0, str(HERE.parents[1]))
import a1_review_vs_structure as A1                                   # noqa: E402
from src.registration_explorer import catalog                         # noqa: E402

RES = A1.RES
WIN, STRIDE, MAXS = 160.0, 80.0, 24.0       # µm


def structure(kind, m):
    img, um = A1.load_level(m, RES * 0.8)
    if kind == "HE":
        s = -np.log((img + 1.0) / 256.0).sum(-1)
    else:
        s = np.maximum(img[..., 0], img[..., 1]) + img[..., 2]
    s = gaussian_filter(A1.regrid(s, um), 2.0 / RES)
    lo, hi = np.percentile(s, [2, 98])
    return np.clip((s - lo) / (hi - lo), 0, 1)          # stain occupancy (1 - void), cell scale


def ncc(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def main():
    S = catalog.load_manifest()[A1.SID]
    meta = json.loads((A1.AUTO / "auto_meta.json").read_text())
    M, t = np.array(meta["global"]["M"]), np.array(meta["global"]["t"])
    df = pd.read_csv(HERE / "out/a1_nuclei.csv")
    out = {}
    # 1) automatic quality vs distance to large void (all ROI nuclei; no human labels)
    out["auto_quality_vs_large_void"] = {}
    for k in ("top1_distance_um", "top1_graph_support", "b2_match_prob", "if_nn_at_mapped_um"):
        r, p = spearmanr(df["he_lvoid_dist_um"], df[k]); out["auto_quality_vs_large_void"][k] = {"spearman": float(r), "p": float(p)}
    near = df.he_lvoid_dist_um < 20; far = df.he_lvoid_dist_um > 60
    out["near_vs_far"] = {"n_near(<20um)": int(near.sum()), "n_far(>60um)": int(far.sum()),
                          **{f"{k}_near/far": [float(df.loc[near, k].median()), float(df.loc[far, k].median())]
                             for k in ("top1_distance_um", "top1_graph_support", "b2_match_prob")}}
    # 2) structure maps; HE pulled into the IF frame:  x_if = M x_he + t  ->  x_he = M^-1 (x_if - t)
    he = structure("HE", S.modality("HE")); iff = structure("IF", S.modality("IF"))
    H, W = iff.shape
    yy, xx = np.mgrid[0:H, 0:W] * RES
    Mi = np.linalg.inv(M)
    hx = Mi[0, 0] * (xx - t[0]) + Mi[0, 1] * (yy - t[1]); hy = Mi[1, 0] * (xx - t[0]) + Mi[1, 1] * (yy - t[1])
    he_in_if = map_coordinates(he, [hy / RES, hx / RES], order=1, cval=np.nan)
    valid = np.isfinite(he_in_if)
    he_in_if = np.where(valid, he_in_if, 0)
    np.save(HERE / "out/_he_in_if.npy", he_in_if.astype(np.float16)) if False else None
    out["global_ncc_whole_roi"] = ncc(he_in_if[valid], iff[valid])
    w, s, ms = int(WIN / RES), int(STRIDE / RES), int(MAXS / RES)
    rows = []
    for y0 in range(ms, H - w - ms, s):
        for x0 in range(ms, W - w - ms, s):
            if valid[y0 - ms:y0 + w + ms, x0 - ms:x0 + w + ms].mean() < 0.99:
                continue
            a = iff[y0:y0 + w, x0:x0 + w]
            if a.std() < 0.08:
                continue
            best, scores = (-2, 0, 0), np.full((2 * ms // 2 + 1, 2 * ms // 2 + 1), np.nan)
            for iy, dy in enumerate(range(-ms, ms + 1, 2)):
                for ix, dx in enumerate(range(-ms, ms + 1, 2)):
                    b = he_in_if[y0 - dy:y0 - dy + w, x0 - dx:x0 - dx + w]     # HE content that moves by (+dx,+dy)
                    v = ncc(a, b); scores[iy, ix] = v
                    if v > best[0]:
                        best = (v, dx, dy)
            z = scores[ms // 2, ms // 2]
            srt = np.sort(scores.ravel())[::-1]
            rows.append({"cx": (x0 + w / 2) * RES, "cy": (y0 + w / 2) * RES, "ncc0": z, "ncc_best": best[0],
                         "dx": best[1] * RES, "dy": best[2] * RES, "edge": bool(max(abs(best[1]), abs(best[2])) >= ms - 1),
                         "peak_margin": float(best[0] - np.median(srt))})
    sh = pd.DataFrame(rows); sh.to_csv(HERE / "out/a2_structure_shifts.csv", index=False)
    good = sh[(~sh.edge) & (sh.ncc_best > 0.3)]
    xy, v = good[["cx", "cy"]].to_numpy(), good[["dx", "dy"]].to_numpy()
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1); wgt = np.exp(-d2 / (2 * 120.0 ** 2)); np.fill_diagonal(wgt, 0)
    pred = (wgt @ v) / np.maximum(wgt.sum(1, keepdims=True), 1e-12)
    out["structure_shift"] = {"n_windows": int(len(sh)), "n_good": int(len(good)), "ncc0_median": float(sh.ncc0.median()),
                              "ncc_best_median": float(sh.ncc_best.median()), "shift_median_um": float(np.median(np.hypot(*v.T))),
                              "mean_shift_um": v.mean(0).tolist(), "loo_err_median_um": float(np.median(np.hypot(*(v - pred).T))),
                              "mean_only_err_median_um": float(np.median(np.hypot(*(v - v.mean(0)).T))), "edge_hits": int(sh.edge.sum())}
    # 3) interpolate the structure shift field at confirmed nuclei; compare with their nuclear residuals
    c = df[df.verdict == "confirmed_match"]
    cxy = c[["mapped_x", "mapped_y"]].to_numpy()
    wc = np.exp(-((cxy[:, None] - xy[None]) ** 2).sum(-1) / (2 * 80.0 ** 2))
    fld = (wc @ v) / np.maximum(wc.sum(1, keepdims=True), 1e-12)
    rv = c[["res_dx", "res_dy"]].to_numpy()
    out["confirmed_vs_structure_field"] = {"residual_median_um": float(np.median(np.hypot(*rv.T))),
                                           "residual_after_structure_field_median_um": float(np.median(np.hypot(*(rv - fld).T))),
                                           "residual_after_mean_shift_median_um": float(np.median(np.hypot(*(rv - rv.mean(0)).T)))}
    (HERE / "out/a2_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(20, 7))
    ext = (0, W * RES, H * RES, 0)
    ax[0].imshow(iff, cmap="magma", extent=ext); ax[0].set_title("IF stain occupancy (IF frame)")
    ax[1].imshow(he_in_if, cmap="magma", extent=ext); ax[1].set_title("H&E occupancy pulled by the global transform")
    rgb = np.dstack([iff, he_in_if, np.zeros_like(iff)]); ax[2].imshow(rgb, extent=ext)
    ax[2].quiver(good.cx, good.cy, good.dx, good.dy, angles="xy", scale_units="xy", scale=0.15, color="cyan", width=0.003)
    ax[2].quiver(c.mapped_x, c.mapped_y, c.res_dx, c.res_dy, angles="xy", scale_units="xy", scale=0.15, color="w", width=0.002)
    ax[2].set_title("R=IF, G=H&E;  cyan: structure shift x6.7,  white: confirmed nuclear residual x6.7")
    for a in ax: a.set_xlim(0, W * RES); a.set_ylim(H * RES, 0)
    fig.tight_layout(); fig.savefig(HERE / "figures/a2_structure_shift.jpg", dpi=100)


if __name__ == "__main__":
    main()
