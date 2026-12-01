"""A4b: null for A4 - same search, but the global transform translated by a wrong offset (decoy), and coherence of window shifts."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import a4_scale_profile as A4

REPO = HERE.parents[1]
out = {}
for sid, auto in A4.SAMPLES.items():
    p = REPO / auto / "auto_meta.json"
    meta = json.loads(p.read_text())
    res = []
    for k, off in enumerate([(250, 0), (0, 250), (-250, 0), (0, -250)]):
        class _P:                                             # read-only: patch the transform in memory only
            pass
        orig = json.loads(p.read_text())
        A4_json_loads = json.loads
        def fake_loads(s, _o=off, _orig=orig):
            d = A4_json_loads(s)
            if isinstance(d, dict) and d.get("auto_id") == _orig["auto_id"]:
                d = dict(d); d["global"] = {"M": d["global"]["M"], "t": [d["global"]["t"][0] + _o[0], d["global"]["t"][1] + _o[1]]}
            return d
        A4.json.loads = fake_loads
        try:
            d, _ = A4.run(sid, auto)
        finally:
            A4.json.loads = A4_json_loads
        d["decoy"] = k; res.append(d)
    d = pd.concat(res)
    out[sid] = {"decoy_windows": int(len(d)), "decoy_ncc_after_shift_median": {s: float(d[f"ncc_s{s}"].median()) for s in A4.SIGMAS},
                "decoy_nuclei_le3": float(d.le3.median()), "decoy_nuclei_le5": float(d.le5.median())}
# coherence of real window shifts (neighbours 160 µm apart)
w = pd.read_csv(HERE / "out/a4_windows.csv")
for sid, g in w.groupby("sample"):
    xy, v = g[["wx", "wy"]].to_numpy(float), g[["dx", "dy"]].to_numpy(float)
    d2 = ((xy[:, None] - xy[None]) ** 2).sum(-1); nb = (d2 > 0) & (d2 <= (A4.WIN * 1.5) ** 2)
    diff = [np.hypot(*(v[i] - v[j])) for i in range(len(v)) for j in np.flatnonzero(nb[i]) if j > i]
    rnd = [np.hypot(*(v[i] - v[j])) for i in range(len(v)) for j in range(i + 1, len(v))]
    out[sid]["shift_diff_neighbours_median_um"] = float(np.median(diff)); out[sid]["shift_diff_all_pairs_median_um"] = float(np.median(rnd))
(HERE / "out/a4b_null.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
