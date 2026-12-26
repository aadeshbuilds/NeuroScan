from pathlib import Path
import hashlib
import itertools
import tempfile
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from matplotlib.colors import ListedColormap

from src.evaluation.metrics import case_metrics
from src.inference.upload import prepare
from src.models.unet3d import UNet3D
from src.training.trainer import get_device

P, STRIDE = 96, 48
MODALITIES = ["t1n", "t1c", "t2w", "t2f (FLAIR)"]
COLORS = ListedColormap(["red", "lime", "yellow"])   # labels 1, 2, 3

@st.cache_resource
def load_model():
    device = get_device()
    model = UNet3D(base=16, depth=4, norm="instance", dropout=0.2).to(device)
    model.load_state_dict(torch.load(ROOT / "experiments/dropout_seed42/best.pt",
                                     map_location=device, weights_only=True))
    return model.eval(), device                      # eval: dropout off

def starts(n):
    s = list(range(0, n - P + 1, STRIDE))
    return s if s[-1] == n - P else s + [n - P]

@st.cache_data(max_entries=3, show_spinner="Segmenting...")
def predict(case_id, _image=None):
    """Returns pred (D, H, W) labels and entropy (D, H, W), from one pass."""
    model, device = load_model()
    image = _image if _image is not None else np.load(ROOT / f"data/processed/{case_id}_image.npy")
    shape = image.shape[1:]
    pads = [(max(P - n, 0) // 2, max(P - n, 0) - max(P - n, 0) // 2) for n in shape]
    x = np.pad(image, [(0, 0)] + pads).astype(np.float32)
    total = np.zeros_like(x)
    count = np.zeros(x.shape[1:], dtype=np.float32)
    with torch.inference_mode():
        for z, y, w in itertools.product(*(starts(n) for n in x.shape[1:])):
            sl = (slice(z, z + P), slice(y, y + P), slice(w, w + P))
            patch = torch.from_numpy(x[(slice(None),) + sl].copy())[None].to(device)
            total[(slice(None),) + sl] += model(patch).softmax(1)[0].cpu().numpy()
            count[sl] += 1
    prob = (total / count)[(slice(None),) + tuple(slice(a, a + n) for (a, _), n in zip(pads, shape))]
    entropy = -(prob * np.log(prob + 1e-8)).sum(0)
    return prob.argmax(0).astype(np.uint8), entropy

st.set_page_config(page_title="NeuroScan", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, h1, h2, p, label {font-family:'IBM Plex Sans',sans-serif !important}
.block-container {padding-top:2rem; max-width:1400px}
.bar {display:flex; flex-wrap:wrap; border-block:1px solid #2A3441; margin:.5rem 0 1rem}
.cell {flex:1; min-width:120px; padding:.8rem 1rem; border-left:1px solid #2A3441}
.cell:first-child {border-left:0}
.cell span {display:block; color:#8B98A8; font-size:.85rem}
.cell b {font-size:1.9rem; font-weight:600; font-variant-numeric:tabular-nums}
.key {display:inline-block; width:.7rem; height:.7rem; margin:0 .4rem 0 1.2rem}
</style>""", unsafe_allow_html=True)

st.markdown("## NeuroScan")
st.caption("3D U-Net glioma segmentation. Research demo for study, not a medical device.")

idx = pd.read_csv(ROOT / "data/processed/index.csv", dtype=str)
with st.sidebar:
    mode = st.radio("Source", ["Validation patient", "Upload scans"])
    files = []
    if mode == "Validation patient":
        case_id = st.selectbox("Patient", idx.loc[idx["split"] == "val", "case_id"])
    else:
        files = [st.file_uploader(f"{name} (.nii or .nii.gz)", type=["nii", "gz"]) for name in MODALITIES]
    channel = st.radio("Scan", range(4), index=3, format_func=MODALITIES.__getitem__)
    opacity = st.slider("Overlay opacity", 0.0, 1.0, 0.45)
    show_truth = mode == "Validation patient" and st.toggle("Compare with ground truth", value=True)

if mode == "Validation patient":
    image = np.load(ROOT / f"data/processed/{case_id}_image.npy")
    seg = np.load(ROOT / f"data/processed/{case_id}_seg.npy")
    pred, entropy = predict(case_id)
else:
    if not all(files):
        st.info("Add all four scans of one patient in the sidebar. They need to be aligned, "
                "skull-stripped and 1 mm, like BraTS data.")
        st.stop()
    data = [f.getvalue() for f in files]
    case_id = "upload-" + hashlib.sha1(b"".join(data)).hexdigest()[:12]
    try:
        with tempfile.TemporaryDirectory() as tmp:            # deleted right after loading
            paths = []
            for n, blob in enumerate(data):
                suffix = ".nii.gz" if blob[:2] == bytes([31, 139]) else ".nii"
                paths.append(Path(tmp) / f"{n}{suffix}")
                paths[-1].write_bytes(blob)
            image, warnings = prepare(paths)
    except Exception as error:
        st.error(f"Could not read these scans: {error}")
        st.stop()
    for w in warnings:
        st.warning(w)
    seg = None
    pred, entropy = predict(case_id, image)
brain = (image != 0).any(0)                                   # (D, H, W)

unc = float(entropy[pred > 0].mean()) if (pred > 0).any() else float("nan")
ref = pd.read_csv(ROOT / "reports/single_pass_val.csv")["uncertainty"]
stats = []
if show_truth:
    m = case_metrics(pred, seg)
    for key, name in (("WT", "Whole tumour"), ("TC", "Tumour core"), ("ET", "Enhancing")):
        stats.append((f"{name} Dice", f"{m['dice_' + key]:.3f}"))
stats.append((f"Uncertainty, above {(ref < unc).mean():.0%} of cases", f"{unc:.3f}"))
st.markdown('<div class="bar">' + "".join(f'<div class="cell"><span>{a}</span><b>{b}</b></div>'
            for a, b in stats) + "</div>", unsafe_allow_html=True)

area = (pred > 0).sum(axis=(1, 2))
k = st.slider("Axial slice", 0, len(area) - 1, int(area.argmax()), key=f"slice_{case_id}")

rows, cs = np.where(brain.any(0))                             # one crop for every slice
crop = (slice(rows.min(), rows.max() + 1), slice(cs.min(), cs.max() + 1))
mask = brain[k][crop]
scan = image[channel, k][crop]
lo, hi = np.percentile(image[channel][brain], (1, 99))
gray = np.clip((scan - lo) / (hi - lo + 1e-8), 0, 1) * mask   # black outside the brain
base = np.repeat(gray[..., None], 3, axis=2)
palette = np.array([[0, 0, 0], [229, 83, 61], [79, 180, 119], [242, 193, 78]]) / 255

def overlay(labels):
    lab = labels[k][crop]
    a = opacity * (lab > 0)[..., None]
    return base * (1 - a) + palette[lab] * a

heat = plt.get_cmap("magma")(entropy[k][crop] / np.log(4))[..., :3]
a = 0.85 * ((entropy[k][crop] > 0.1) & mask)[..., None]

panels = [(MODALITIES[channel], base), ("Prediction", overlay(pred))]
if show_truth:
    panels.append(("Ground truth", overlay(seg)))
panels.append(("Uncertainty", base * 0.35 * (1 - a) + heat * a))
for col, (title, img) in zip(st.columns(len(panels), gap="small"), panels):
    col.markdown(f"**{title}**")
    col.image(np.repeat(np.repeat(img, 3, 0), 3, 1), width="stretch", clamp=True)

st.markdown('<span class="key" style="background:#E5533D"></span>Necrotic core'
            '<span class="key" style="background:#4FB477"></span>Edema'
            '<span class="key" style="background:#F2C14E"></span>Enhancing tumour',
            unsafe_allow_html=True)

fig, ax = plt.subplots(figsize=(14, 1.6), facecolor="#0F141A")
ax.set_facecolor("#0F141A")
ax.fill_between(range(len(area)), area, color="#4DA3FF", alpha=0.35, label="predicted tumour")
if show_truth:
    ax.plot((pred != seg).sum(axis=(1, 2)), color="#E5533D", label="wrong voxels")
ax.axvline(k, color="#E6EDF3", lw=1)
ax.set_xlim(0, len(area) - 1)
ax.set_ylim(bottom=0)
ax.set_yticks([])
ax.tick_params(colors="#8B98A8")
ax.spines[:].set_visible(False)
ax.legend(frameon=False, labelcolor="#E6EDF3", loc="upper right")
st.markdown("**Across slices**")
st.pyplot(fig)
plt.close(fig)
st.caption("Uncertainty helps find errors but can miss confident ones.")

# ---- 3D view ----
import plotly.graph_objects as go
from skimage.measure import marching_cubes

def surface(mask, color, opacity, name, step=2):
    """mask (D, H, W) bool -> triangle mesh, or None if there is nothing to draw."""
    if not mask.any():
        return None
    try:                                              # padding closes surfaces at the edges
        verts, faces, _, _ = marching_cubes(np.pad(mask, 1).astype(np.float32), 0.5, step_size=step)
    except (ValueError, RuntimeError):
        return None
    z, y, x = verts.T
    i, j, k_ = faces.T
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k_, color=color, opacity=opacity,
                     name=name, showlegend=True, hoverinfo="name")

st.markdown("**3D view**")
source = st.radio("Show", ["Prediction", "Ground truth"], horizontal=True) if show_truth else "Prediction"
labels = pred if source == "Prediction" else seg
meshes = [surface(brain, "#8B98A8", 0.08, "Brain", step=3),
          surface(labels == 2, "#4FB477", 0.25, "Edema"),
          surface(labels == 3, "#F2C14E", 0.6, "Enhancing tumour"),
          surface(labels == 1, "#E5533D", 1.0, "Necrotic core")]
fig3d = go.Figure([m for m in meshes if m is not None])
hidden = dict(visible=False)
fig3d.update_layout(height=650, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#0F141A",
                    font_color="#E6EDF3",
                    scene=dict(xaxis=hidden, yaxis=hidden, zaxis=hidden,
                               aspectmode="data", bgcolor="#0F141A"))
st.plotly_chart(fig3d)
