from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import torch
from torch.utils.data import DataLoader
from src.data.dataset import SliceDataset

PROC = ROOT / "data" / "processed"
CSV = PROC / "index.csv"

train_all = SliceDataset(PROC, CSV, "train", "all")
train_tum = SliceDataset(PROC, CSV, "train", "tumour")
val_all = SliceDataset(PROC, CSV, "val", "all")
print(f"train: {len(train_all.cases)} cases, {len(train_all)} slices, "
      f"{len(train_tum)} with tumour ({100 * len(train_tum) / len(train_all):.0f}%)")
print(f"val:   {len(val_all.cases)} cases, {len(val_all)} slices")

s = train_tum[len(train_tum) // 2]
print("one item:", tuple(s["image"].shape), s["image"].dtype, tuple(s["seg"].shape), s["seg"].dtype,
      "| labels:", torch.unique(s["seg"]).tolist(), "| orig slice:", s["h"], "x", s["w"])

loader = DataLoader(train_tum, batch_size=16, shuffle=True, num_workers=0)
counts = torch.zeros(4)
t0 = time.time()
n = 0
for i, b in enumerate(loader):
    if i == 0:
        print("batch image:", tuple(b["image"].shape), b["image"].dtype,
              "| batch seg:", tuple(b["seg"].shape), b["seg"].dtype)
    counts += torch.bincount(b["seg"].flatten(), minlength=4).float()
    n += 1
    if n == 20:
        break
print(f"{(time.time() - t0) / n:.3f} s per batch of 16 (20 batches, num_workers=0)")
frac = counts / counts.sum()
print("voxel share in tumour-only batches: bg %.4f  l1 %.4f  l2 %.4f  l3 %.4f" % tuple(frac.tolist()))
