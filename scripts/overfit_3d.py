from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data.patches import PatchDataset
from src.models.unet3d import UNet3D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed, get_device, train_step, pooled_dice

STEPS, LR, SEED, PATCH, BATCH = 200, 1e-3, 0, 64, 2
PROC = ROOT / "data" / "processed"

set_seed(SEED)
device = get_device()
print("device:", device)

ds = PatchDataset(PROC, PROC / "index.csv", "train", patch=PATCH, fg_prob=1.0, seed=SEED)
gen = torch.Generator().manual_seed(SEED)
batch = None
for b in DataLoader(ds, batch_size=BATCH, shuffle=True, generator=gen):
    if all(int((b["seg"] == k).sum()) >= 500 for k in (1, 2, 3)):
        batch = b
        break
assert batch is not None, "no batch with at least 500 voxels of every tumour label"
x, y = batch["image"].to(device), batch["seg"].to(device)
counts = torch.bincount(y.flatten(), minlength=4).tolist()
print("batch:", tuple(x.shape), tuple(y.shape), "| cases:", batch["case_id"], "| label voxel counts:", counts)

model = UNet3D(base=16, depth=4, norm="instance").to(device)
criterion = DiceCELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

t0 = time.time()
losses = []
for step in range(1, STEPS + 1):
    losses.append(train_step(model, x, y, criterion, opt))
    if step == 1 or step % 20 == 0:
        print(f"step {step:4d} | loss {losses[-1]:.4f} | {time.time() - t0:6.1f}s")
assert np.all(np.isfinite(losses)), "loss became NaN/inf"
print(f"average {(time.time() - t0) / STEPS:.2f} s per step (batch {BATCH}, patch {PATCH}^3)")

m = pooled_dice(model, x, y)
print("\nDice on the training batch (eval mode, both patches pooled):")
for r in ("WT", "TC", "ET"):
    print(f"  {r}: {m[f'dice_{r}']:.3f}  (region empty in this batch: {m[f'gt_empty_{r}']})")
