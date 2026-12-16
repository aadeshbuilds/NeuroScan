from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data.dataset import SliceDataset
from src.models.unet2d import UNet2D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed, get_device, train_step, pooled_dice

STEPS, LR, SEED = 200, 1e-3, 0
PROC = ROOT / "data" / "processed"

set_seed(SEED)
device = get_device()
print("device:", device)

ds = SliceDataset(PROC, PROC / "index.csv", "train", "tumour")
gen = torch.Generator().manual_seed(SEED)
batch = next(iter(DataLoader(ds, batch_size=16, shuffle=True, generator=gen)))
x, y = batch["image"].to(device), batch["seg"].to(device)
print("batch:", tuple(x.shape), tuple(y.shape), "| cases:", len(set(batch["case_id"])))

model = UNet2D(base=16).to(device)
criterion = DiceCELoss()
opt = torch.optim.Adam(model.parameters(), lr=LR)

t0 = time.time()
losses = []
for step in range(1, STEPS + 1):
    losses.append(train_step(model, x, y, criterion, opt))
    if step == 1 or step % 20 == 0:
        print(f"step {step:4d} | loss {losses[-1]:.4f} | {time.time() - t0:5.1f}s")
assert np.all(np.isfinite(losses)), "loss became NaN/inf"

m = pooled_dice(model, x, y)
print("\npooled Dice on the training batch (eval mode):")
for r in ("WT", "TC", "ET"):
    print(f"  {r}: {m[f'dice_{r}']:.3f}  (region empty in this batch: {m[f'gt_empty_{r}']})")
