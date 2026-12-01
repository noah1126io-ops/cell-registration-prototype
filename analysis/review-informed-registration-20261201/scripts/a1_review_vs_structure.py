"""A1: relate the 2026-12-01 human review (031-8_6) to local tissue structure and to the global-transform residuals.

Read-only: review / auto results / images are only read.  Output: out/a1_nuclei.csv, out/a1_summary.json, figures/a1_*.png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, distance_transform_edt, label, binary_opening
from scipy.spatial import cKDTree
from skimage.filters import threshold_otsu

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
from src.registration_explorer import catalog, imaging          # noqa: E402

SID = "031-8_6"
REV = REPO / "runs/cell_review/031-8_6/reviews/rev-e872d8a1a5/v0001.json"
AUTO = REPO / "runs/cell_review/031-8_6/auto/auto-a388a4f3df42"
RES = 1.0          # µm per analysis pixel
MIN_VOID_UM2 = 40.0
LARGE_VOID_UM2 = 300.0     # vessel lumen / large interstitial space (excludes myocyte clefts)


def load_level(mod, target_um):
    info = imaging.pyramid_info(mod.image_path)
    lv = imaging.pick_level(info, mod.pixel_um, target_um)
    h, w = info.level_shapes[lv][:2]
    img = imaging.read_region(mod.image_path, lv, 0, 0, w, h).astype(np.float32)
    return img, mod.pixel_um * info.downsamples[lv]


def regrid(a, src_um):
    from scipy.ndimage import zoom
    return zoom(a, src_um / RES, order=1, prefilter=False)


def void_map(kind, img, src_um, min_um2=MIN_VOID_UM2):
    """True where there is no tissue stain at cell scale (lumen, cleft, background)."""
    if kind == "HE":
        s = -np.log((img + 1.0) / 256.0).sum(-1)                     # optical density
    else:
        s = np.maximum(img[..., 0], img[..., 1]) + img[..., 2]       # any stain (membrane/cytoplasm + Hoechst)
    s = gaussian_filter(regrid(s, src_um), 2.0 / RES)
    thr = threshold_otsu(s[::2, ::2])
    v = binary_opening(s < 0.5 * thr, iterations=1)
    lab, n = label(v)
    area = np.bincount(lab.ravel()) * RES * RES
    keep = area >= min_um2; keep[0] = False
    return keep[lab], thr


def sample(a, xy):
    ij = np.clip(np.rint(np.asarray(xy) / RES).astype(int), 0, [a.shape[1] - 1, a.shape[0] - 1])
    return a[ij[:, 1], ij[:, 0]]


def main():
    S = catalog.load_manifest()[SID]
    he_m, if_m = S.modality("HE"), S.modality("IF")
    he_pts, _ = catalog.load_nuclei(he_m); if_pts, _ = catalog.load_nuclei(if_m)
    meta = json.loads((AUTO / "auto_meta.json").read_text())
    M, t = np.array(meta["global"]["M"]), np.array(meta["global"]["t"])
    tab = pd.read_csv(AUTO / "auto_correspondence.csv")
    cand = pd.read_csv(AUTO / "auto_candidates.csv")
    rev = json.loads(REV.read_text())

    maps = {}
    for k, m in (("HE", he_m), ("IF", if_m)):
        img, um = load_level(m, RES * 0.8)
        v, thr = void_map(k, img, um)
        vl, _ = void_map(k, img, um, LARGE_VOID_UM2)
        maps[k] = {"void": v, "dist": distance_transform_edt(~v) * RES, "large": vl, "ldist": distance_transform_edt(~vl) * RES}

    df = tab[["he_index", "he_x", "he_y", "mapped_x", "mapped_y", "status", "b2_match_prob", "top1_if_index", "top1_distance_um",
              "top1_graph_support", "n_he_within_30um", "n_if_within_30um"]].copy()
    hexy = df[["he_x", "he_y"]].to_numpy(); mxy = df[["mapped_x", "mapped_y"]].to_numpy()
    df["he_void_dist_um"] = sample(maps["HE"]["dist"], hexy)
    df["if_void_dist_at_mapped_um"] = sample(maps["IF"]["dist"], mxy)
    df["he_lvoid_dist_um"] = sample(maps["HE"]["ldist"], hexy)
    df["if_lvoid_dist_at_mapped_um"] = sample(maps["IF"]["ldist"], mxy)
    r = 30.0
    kern = lambda v: gaussian_filter(v.astype(np.float32), r / 2 / RES)
    df["he_void_frac30"] = sample(kern(maps["HE"]["void"]), hexy)
    df["if_void_frac30_at_mapped"] = sample(kern(maps["IF"]["void"]), mxy)
    df["he_nn_um"] = cKDTree(he_pts).query(hexy, k=2)[0][:, 1]
    df["if_nn_at_mapped_um"] = cKDTree(if_pts).query(mxy, k=1)[0]

    ver = {int(h): v for h, v in rev["verdicts"].items()}
    df["verdict"] = df["he_index"].map(lambda h: ver[h]["review_status"] if h in ver else "unreviewed")
    df["partner_if"] = df["he_index"].map(lambda h: ver[h]["if_index"] if h in ver else None)
    df["seq"] = df["he_index"].map(lambda h: ver[h]["seq"] if h in ver else None)
    res = []
    for _, row in df.iterrows():
        p = row["partner_if"]
        if row["verdict"] == "confirmed_match" and p is not None and not pd.isna(p):
            d = if_pts[int(p)] - np.array([row["mapped_x"], row["mapped_y"]])
            c = cand[(cand.he_index == row.he_index) & (cand.if_index == int(p))]
            res.append((d[0], d[1], float(np.hypot(*d)), int(c["rank"].iloc[0]) if len(c) else -1,
                        float(c["mass_share"].iloc[0]) if len(c) else np.nan, float(c["graph_support"].iloc[0]) if len(c) else np.nan))
        else:
            res.append((np.nan,) * 3 + (np.nan,) * 3)
    df[["res_dx", "res_dy", "res_um", "partner_rank", "partner_mass", "partner_graph"]] = res
    df["auto_pair"] = df["he_index"].astype(str).isin(rev["auto_pairs"].keys())
    df.to_csv(HERE / "out/a1_nuclei.csv", index=False)

    # residual coherence among confirmed pairs: predict each residual from the others (Gaussian-weighted, LOO)
    c = df[df.verdict == "confirmed_match"]
    xy = c[["mapped_x", "mapped_y"]].to_numpy(); rv = c[["res_dx", "res_dy"]].to_numpy()
    coh = {}
    for sig in (50, 100, 200, 400):
        w = np.exp(-((xy[:, None] - xy[None]) ** 2).sum(-1) / (2 * sig ** 2)); np.fill_diagonal(w, 0)
        pred = (w @ rv) / np.maximum(w.sum(1, keepdims=True), 1e-12)
        coh[sig] = {"loo_err_median_um": float(np.median(np.hypot(*(rv - pred).T))),
                    "mean_only_err_median_um": float(np.median(np.hypot(*(rv - rv.mean(0)).T)))}
    reviewed = df[df.verdict != "unreviewed"]
    groups = {}
    for g, sub in [("confirmed", df[df.verdict == "confirmed_match"]), ("uncertain", df[df.verdict == "uncertain"]),
                   ("absent", df[df.verdict == "absent"]), ("unreviewed_all", df[df.verdict == "unreviewed"])]:
        groups[g] = {"n": int(len(sub)), **{f"{k}_median": float(sub[k].median()) for k in
                     ("he_void_dist_um", "if_void_dist_at_mapped_um", "he_lvoid_dist_um", "if_lvoid_dist_at_mapped_um", "if_nn_at_mapped_um", "res_um", "he_void_frac30", "if_void_frac30_at_mapped", "he_nn_um", "b2_match_prob", "top1_graph_support")}}
    summ = {"review": {"n_verdicts": len(ver), "counts": pd.Series([v["review_status"] for v in ver.values()]).value_counts().to_dict(),
                       "auto_pairs_reviewed": int(df.loc[df.auto_pair, "verdict"].ne("unreviewed").sum()), "auto_pairs": len(rev["auto_pairs"])},
            "roi": {"n_he": int(len(df)), "n_if_in_roi": int(((if_pts[:, 0] >= meta["roi_if_frame"][0]) & (if_pts[:, 0] <= meta["roi_if_frame"][2]) &
                                                               (if_pts[:, 1] >= meta["roi_if_frame"][1]) & (if_pts[:, 1] <= meta["roi_if_frame"][3])).sum())},
            "groups": groups,
            "confirmed_residual": {"median_um": float(c.res_um.median()), "p90_um": float(c.res_um.quantile(0.9)),
                                   "mean_vector_um": rv.mean(0).tolist(), "partner_rank_counts": c.partner_rank.value_counts().to_dict(),
                                   "coherence_loo": coh},
            "void_fraction_roi": {k: float(maps[k]["void"].mean()) for k in maps},
            "large_void_fraction_roi": {k: float(maps[k]["large"].mean()) for k in maps}}
    # chance baseline: residual vs distance to the nearest IF nucleus (what picking the nearest would give)
    summ["confirmed_residual"]["if_nn_at_mapped_median_um"] = float(c.if_nn_at_mapped_um.median())
    summ["confirmed_residual"]["partner_is_nearest"] = int((np.abs(c.res_um - c.if_nn_at_mapped_um) < 0.5).sum())
    from scipy.stats import mannwhitneyu
    a_, b_ = df[df.verdict == "confirmed_match"], df[df.verdict.isin(["uncertain", "absent"])]
    summ["tests_confirmed_vs_uncertain_absent"] = {k: float(mannwhitneyu(a_[k], b_[k]).pvalue) for k in
        ("he_lvoid_dist_um", "if_lvoid_dist_at_mapped_um", "he_void_dist_um", "he_nn_um", "top1_graph_support", "b2_match_prob")}
    # reviewed vs unreviewed (where did the reviewer look?)
    summ["tests_reviewed_vs_unreviewed"] = {k: float(mannwhitneyu(reviewed[k], df[df.verdict == "unreviewed"][k]).pvalue) for k in
        ("he_lvoid_dist_um", "if_lvoid_dist_at_mapped_um")}
    (HERE / "out/a1_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=float))
    print(json.dumps(summ, indent=1, ensure_ascii=False, default=float))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(14, 7))
    ax[0].imshow(maps["IF"]["void"].astype(float) + maps["IF"]["large"], cmap="Greys", extent=(0, maps["IF"]["void"].shape[1] * RES, maps["IF"]["void"].shape[0] * RES, 0), alpha=0.5)
    col = {"confirmed_match": "tab:green", "uncertain": "tab:orange", "absent": "tab:red", "not_identified": "tab:purple"}
    for v, sub in reviewed.groupby("verdict"):
        ax[0].scatter(sub.mapped_x, sub.mapped_y, s=18, c=col.get(v, "k"), label=f"{v} ({len(sub)})")
    ax[0].quiver(c.mapped_x, c.mapped_y, c.res_dx, c.res_dy, angles="xy", scale_units="xy", scale=0.2, color="tab:green", width=0.003)
    a = df[df.auto_pair]; ax[0].scatter(a.mapped_x, a.mapped_y, s=60, facecolors="none", edgecolors="b", label="auto matched")
    ax[0].set_title("IF frame: void (grey), reviewed nuclei, confirmed residual x5"); ax[0].legend(fontsize=8)
    ax[0].set_xlim(meta["roi_if_frame"][0], meta["roi_if_frame"][2]); ax[0].set_ylim(meta["roi_if_frame"][3], meta["roi_if_frame"][1])
    for v, sub in reviewed.groupby("verdict"):
        ax[1].scatter(sub.he_lvoid_dist_um, sub.if_lvoid_dist_at_mapped_um, c=col.get(v, "k"), label=v, s=25)
    u = df[df.verdict == "unreviewed"]; ax[1].scatter(u.he_lvoid_dist_um, u.if_lvoid_dist_at_mapped_um, c="lightgrey", s=4, label="unreviewed", zorder=0)
    ax[1].set_xlabel("H&E: distance to large void >=300 µm² (µm)"); ax[1].set_ylabel("IF at mapped point: distance to large void (µm)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(HERE / "figures/a1_review_structure.jpg", dpi=110)


if __name__ == "__main__":
    main()
