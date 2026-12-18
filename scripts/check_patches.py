from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from torch.utils.data import DataLoader
from src.data.patches import PatchDataset

PROC = ROOT / "data" / "processed"
CSV = PROC / "index.csv"

print("class shares and cost, 120 patches per setting (train split, patch 96):")
for fg in (0.0, 0.5, 1.0):
    ds = PatchDataset(PROC, CSV, "train", patch=96, fg_prob=fg, seed=0)
    counts, with_tumour = np.zeros(4), 0
    t0 = time.time()
    for i in range(len(ds)):
        lab = ds[i]["seg"].numpy()
        counts += np.bincount(lab.ravel(), minlength=4)
        with_tumour += int((lab > 0).any())
    ms = 1000 * (time.time() - t0) / len(ds)
    sh = counts / counts.sum()
    print(f"  fg_prob {fg:.1f}: patches with tumour {with_tumour / len(ds):.2f} | voxel share "
          f"bg {sh[0]:.4f} l1 {sh[1]:.4f} l2 {sh[2]:.4f} l3 {sh[3]:.4f} | {ms:.0f} ms per patch")

ds = PatchDataset(PROC, CSV, "train", patch=96, fg_prob=0.5, seed=0)
b = next(iter(DataLoader(ds, batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(0))))
print("\nbatch:", tuple(b["image"].shape), b["image"].dtype, "|", tuple(b["seg"].shape), b["seg"].dtype,
      "| start:", b["start"].tolist(), "| cases:", b["case_id"])

s = PatchDataset(PROC, CSV, "train", patch=96, fg_prob=1.0, seed=3)[0]
img, lab = s["image"][1].numpy(), s["seg"].numpy()                    # T1ce channel
c = np.round(np.argwhere(lab > 0).mean(axis=0)).astype(int)           # tumour centroid inside the patch
cmap = ListedColormap(["tab:blue", "tab:green", "tab:red"])
views = [("axial", img[c[0]], lab[c[0]]), ("coronal", img[:, c[1], :], lab[:, c[1], :]),
         ("sagittal", img[:, :, c[2]], lab[:, :, c[2]])]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
for ax, (name, im, lb) in zip(axes, views):
    pos = im[im != 0]
    lo, hi = np.percentile(pos, [1, 99]) if pos.size else (0.0, 1.0)
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
    ax.imshow(np.ma.masked_where(lb == 0, lb), cmap=cmap, vmin=0.5, vmax=3.5, alpha=0.5, interpolation="nearest")
    ax.set_title(name); ax.axis("off")
fig.suptitle(f"{s['case_id']} | patch start {s['start'].tolist()} | T1ce + labels", fontsize=9)
out = ROOT / "reports" / "figures" / "patch_check.png"
fig.savefig(out, dpi=110, bbox_inches="tight")
print("saved:", out.relative_to(ROOT))
