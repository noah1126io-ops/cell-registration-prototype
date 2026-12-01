"""Minimal Streamlit page with only the Cell Review tab (real-browser checks of 2026-12-01; extends the 11-25 page).

env: CRO_ROOT (review root with a precomputed auto result), CRO_SAMPLE (default 031-6_2), CRO_CELLS=1 (IF whole-cell outlines),
CRV_NOIMG = "both" | "HE" | "IF" (pretend that image is unavailable: availability only, nothing on disk is touched).
The repository is the directory three levels up from this file *as given* (not resolved), so a shadow copy with another
src/ (the code before the change) can run the same page.
"""
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../.."))
sys.path.insert(0, REPO)
os.environ["CELLREG_CELL_REVIEW_ROOT"] = os.environ["CRO_ROOT"]
import streamlit as st  # noqa: E402

st.set_page_config(page_title="cell review e2e", layout="wide")
from src.registration_explorer import catalog, results  # noqa: E402
from src.registration_explorer import cell_review_ui as U  # noqa: E402

sample = os.environ.get("CRO_SAMPLE", "031-6_2")
S = catalog.load_manifest()[sample]
avail = catalog.availability(S)
noimg = os.environ.get("CRV_NOIMG", "")
for k in (("HE", "IF") if noimg == "both" else ((noimg,) if noimg in ("HE", "IF") else ())):
    avail[k] = dict(avail[k], image=False, image_reason="e2e: image hidden")
recs = [r for r in results.load_records(S) if r.M is not None]
rec = next((r for r in recs if r.method == "WF"), recs[0])
if os.environ.get("CRO_CELLS") == "1":
    st.session_state.setdefault("regx-crv-cellm-IF", "S1_cpsam_if_mem_full")
U.render(S, avail, rec, "IF")
