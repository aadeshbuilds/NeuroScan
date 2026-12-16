from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import hashlib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from src.models.unet2d import UNet2D
from src.training.trainer import get_device
from src.evaluation.evaluate import evaluate_split, summarize, predict_volume

RUN = ROOT / "experiments" / "smoke_2d"
PROC = ROOT / "data" / "processed"
splits = pd.read_csv(ROOT / "data" / "splits" / "splits_seed42.csv", dtype=str)
dev = pd.read_csv(ROOT / "data" / "splits" / "dev_subset.csv", dtype=str)
idx = pd.read_csv(PROC / "index.csv", dtype=str)

# ---- 1. patient overlap ----
P = {s: set(splits.loc[splits["split"] == s, "patient_id"]) for s in ("train", "val", "test")}
print("1) patients shared between splits (split file): train&val", len(P["train"] & P["val"]),
      "| train&test", len(P["train"] & P["test"]), "| val&test", len(P["val"] & P["test"]))
m = idx.merge(dev[["case_id", "patient_id", "split"]], on="case_id", suffixes=("_index", "_dev"))
print("   processed index: cases", len(idx), "| matched to dev subset", len(m),
      "| split label disagreements", int((m["split_index"] != m["split_dev"]).sum()),
      "| test cases present", int((idx["split"] == "test").sum()))
tr_p = set(m.loc[m["split_index"] == "train", "patient_id"])
va_p = set(m.loc[m["split_index"] == "val", "patient_id"])
print("   patients in both train and val of the processed index:", len(tr_p & va_p))

# ---- 2. duplicate images ----
def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()

hashes = {}
for cid in idx["case_id"]:
    hashes.setdefault(file_md5(PROC / f"{cid}_image.npy"), []).append(cid)
dups = [v for v in hashes.values() if len(v) > 1]
print(f"2) duplicate image groups among {len(idx)} cached cases: {len(dups)}")

# ---- 3. all validation patients with the smoke checkpoint ----
device = get_device()
model = UNet2D(base=16, depth=4).to(device)
model.load_state_dict(torch.load(RUN / "best.pt", map_location=device))
df = evaluate_split(model, PROC, PROC / "index.csv", "val", device)
df["WT_cm3"] = [round(float((np.load(PROC / f"{c}_seg.npy") > 0).sum()) / 1000.0, 1) for c in df["case_id"]]
print("\n3) smoke_2d best.pt on ALL validation patients:")
print(summarize(df).round(3).to_string(index=False))
cols = ["case_id", "WT_cm3", "dice_WT", "dice_TC", "dice_ET", "gt_empty_ET"]
print(df.sort_values("dice_WT")[cols].round(3).to_string(index=False))
tr_stats = pd.read_csv(ROOT / "reports" / "label_stats_dev_train.csv")
print(f"\nWT volume cm3: val median {df['WT_cm3'].median():.1f} (range {df['WT_cm3'].min()}-{df['WT_cm3'].max()})"
      f" | train median {tr_stats['WT_cm3'].median():.1f}")
if np.std(df["WT_cm3"]) > 0:
    print("correlation of WT Dice with WT volume:", round(float(np.corrcoef(df["WT_cm3"], df["dice_WT"])[0, 1]), 3))

# ---- 4. picture: the median patient by WT Dice ----
row = df.sort_values("dice_WT").iloc[len(df) // 2]
cid = row["case_id"]
image = np.load(PROC / f"{cid}_image.npy", mmap_mode="r")
seg = np.load(PROC / f"{cid}_seg.npy")
pred = predict_volume(model, image, device)
per_slice = (seg > 0).sum(axis=(1, 2))
nz = np.flatnonzero(per_slice > 0)
picks = [("largest tumour slice", int(per_slice.argmax())),
         ("smallest tumour slice", int(nz[per_slice[nz].argmin()]))]
empty = np.flatnonzero(per_slice == 0)
if len(empty):
    picks.append(("tumour-free slice", int(empty[len(empty) // 2])))

cmap = ListedColormap(["tab:blue", "tab:green", "tab:red"])
def show(ax, img, lab, title):
    pos = img[img > 0]
    lo, hi = np.percentile(pos, [1, 99]) if pos.size else (0.0, 1.0)
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    if lab is not None:
        ax.imshow(np.ma.masked_where(lab == 0, lab), cmap=cmap, vmin=0.5, vmax=3.5,
                  alpha=0.5, interpolation="nearest")
    ax.set_title(title, fontsize=8)
    ax.axis("off")

fig, axes = plt.subplots(len(picks), 3, figsize=(10, 3.4 * len(picks)))
axes = np.atleast_2d(axes)
for r, (name, k) in enumerate(picks):
    t1c = np.array(image[1, k])
    show(axes[r, 0], t1c, None, f"{name} (slice {k}): T1ce")
    show(axes[r, 1], t1c, seg[k], f"truth: {int((seg[k] > 0).sum())} tumour px")
    show(axes[r, 2], t1c, pred[k], f"prediction: {int((pred[k] > 0).sum())} tumour px")
fig.suptitle(f"{cid} | median WT Dice patient: WT {row['dice_WT']:.3f} TC {row['dice_TC']:.3f} "
             f"ET {row['dice_ET']:.3f}", fontsize=9)
out = ROOT / "reports" / "figures" / "smoke_val_example.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("\nsaved:", out.relative_to(ROOT), "| patient:", cid)
