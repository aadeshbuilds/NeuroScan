from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from src.evaluation.metrics import case_metrics
from src.evaluation.sliding import sliding_window_predict
from src.models.unet3d import UNet3D
from src.training.trainer import get_device

# case -> region we want to inspect
CASES = {"00493": "WT", "01511": "ET", "01494": "ET", "01490": "TC"}
REGIONS = {"WT": (1, 2, 3), "TC": (1, 3), "ET": (3,)}
COLORS = ListedColormap(["red", "lime", "yellow"])   # labels 1, 2, 3

device = get_device()
model = UNet3D(base=16, depth=4, norm="instance").to(device)
state = torch.load(ROOT / "experiments/baseline_3d_unet/best.pt",
                   map_location=device, weights_only=True)
model.load_state_dict(state)
model.eval()

fig, axes = plt.subplots(len(CASES), 6, figsize=(18, 3.2 * len(CASES)))
for row, (num, focus) in zip(axes, CASES.items()):
    cid = f"BraTS-GLI-{num}-000"
    image = np.load(ROOT / f"data/processed/{cid}_image.npy", mmap_mode="r")  # (4, D, H, W)
    seg = np.load(ROOT / f"data/processed/{cid}_seg.npy")                     # (D, H, W)
    with torch.no_grad():
        pred = sliding_window_predict(model, image, device)                   # (D, H, W)

    m = case_metrics(pred, seg)
    print(f"\n{cid}  " + "  ".join(f"{r} dice {m['dice_' + r]:.3f}" for r in REGIONS))
    for r, labels in REGIONS.items():
        t, p = np.isin(seg, labels), np.isin(pred, labels)
        print(f"  {r}: truth {t.sum():>7}  pred {p.sum():>7}  "
              f"missed {(t & ~p).sum():>7}  extra {(p & ~t).sum():>7}")

    # slice where truth and prediction disagree most for the focus region
    wrong = np.isin(seg, REGIONS[focus]) ^ np.isin(pred, REGIONS[focus])
    k = int(wrong.sum(axis=(1, 2)).argmax())

    for c in range(4):
        row[c].imshow(image[c, k], cmap="gray")
        row[c].set_title(f"{num} slice {k} ch{c}")
    for ax, labels, title in ((row[4], seg, "truth"), (row[5], pred, "prediction")):
        ax.imshow(image[3, k], cmap="gray")
        ax.imshow(np.ma.masked_equal(labels[k], 0), cmap=COLORS, vmin=1, vmax=3,
                  alpha=0.5, interpolation="nearest")
        ax.set_title(f"{title} (focus {focus})")
    for ax in row:
        ax.axis("off")

out = ROOT / "reports/figures/errors_3d.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(f"\nsaved {out}")
