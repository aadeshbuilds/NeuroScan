"""Public NeuroScan results explorer. Uses only tracked reports and figures."""
from pathlib import Path
import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parents[1]
repo = "https://github.com/aadeshbuilds/NeuroScan"
st.set_page_config(page_title="NeuroScan · Segmentation study", layout="wide")
st.caption("AADESH KADAM   /   COMPUTER VISION                                     ")
st.title("NeuroScan")
st.subheader("3D brain tumour segmentation")
st.write("Explore how a 3D U-Net segmented gliomas from four MRI sequences in the BraTS 2023 dataset.")
st.caption("Research only · Recorded predictions and results · No clinical use or scan uploads")
regions = {"dice_WT": "Whole tumour", "dice_TC": "Tumour core", "dice_ET": "Enhancing tumour"}
data = pd.read_csv(root / "reports/test_per_case.csv")
if data.duplicated(["seed", "case_id"]).any() or data.groupby("case_id").seed.nunique().ne(3).any() or data.case_id.nunique()!=170:
    st.error("Test results are incomplete. See the experiment logs on GitHub.")
    st.stop()
scores = data[list(regions)].rename(columns=regions)
overview, results, analysis = st.tabs(["Segmentation", "Test results", "Model analysis"])
with overview:
    view = st.radio("View", ["MRI and masks", "3D reconstruction"], horizontal=True)
    st.image(str(root / "docs/images" / ("demo.png" if view=="MRI and masks" else "view3d.png")),width="stretch")
    st.caption("BraTS 2023 · Synapse syn51156910 · CC BY-NC 4.0 · Model overlays by Aadesh Kadam")
with results:
    run = st.selectbox("Training seed", ["All three seeds", "42", "43", "44"])
    table = scores.groupby(data.case_id).mean() if run=="All three seeds" else scores[data.seed==int(run)]
    st.write("170 held-out patients from the same BraTS collection as the training set. No external validation.")
    for col,(name,val) in zip(st.columns(4),[("Mean Dice", table.mean().mean()),*table.mean().items()]):
        col.metric(name, f"{val:.3f}")
    region=st.radio("Compare patients by region",list(regions.values()),horizontal=True)
    st.bar_chart(pd.cut(table[region],bins=[i/10 for i in range(11)],include_lowest=True,labels=[f"{i/10:.1f}–{(i+1)/10:.1f}" for i in range(10)]).value_counts(sort=False).rename("Patients"),x_label="Dice score",y_label="Patients")
    st.caption("Dice measures overlap. A perfect match scores 1. Both masks empty also scores 1. The combined view averages each patient across seeds before grouping.")
with analysis:
    st.subheader("Which MRI sequences matter most?")
    st.image(str(root / "docs/images/modality_reliance.png"))
    st.write("The validation experiment removes one MRI sequence at a time. A larger drop in Dice indicates stronger reliance on that sequence in this experiment.")
    st.caption("Training set · 120 patients     /     Validation set · 30 patients")
st.divider()
st.markdown(f"[Source and local inference guide]({repo})   ·   [Data citations]({repo}/blob/main/docs/data_citations.md)   ·   [Licence](https://creativecommons.org/licenses/by-nc/4.0/)")
