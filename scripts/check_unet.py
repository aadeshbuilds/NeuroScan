from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import torch
from torch import nn
from torch.utils.data import DataLoader
from src.data.dataset import SliceDataset
from src.models.unet2d import UNet2D

PROC = ROOT / "data" / "processed"
ds = SliceDataset(PROC, PROC / "index.csv", "train", "tumour")
batch = next(iter(DataLoader(ds, batch_size=16, shuffle=True)))
x, y = batch["image"], batch["seg"]
print("input:", tuple(x.shape), x.dtype, "| target:", tuple(y.shape), y.dtype)

torch.manual_seed(0)
model = UNet2D(base=16).eval()
print("parameters:", sum(p.numel() for p in model.parameters()))

shapes = []
def hook(name):
    def f(module, inputs, output):
        shapes.append((name, tuple(output.shape)))
    return f
for i, e in enumerate(model.encoders):
    e.register_forward_hook(hook(f"enc{i + 1}"))
model.bottleneck.register_forward_hook(hook("bottleneck"))
for i, d in enumerate(model.decoders):
    d.register_forward_hook(hook(f"dec{i + 1}"))
model.head.register_forward_hook(hook("head (logits)"))

with torch.no_grad():
    logits = model(x)
for name, s in shapes:
    print(f"  {name:14s} {s}")

loss = nn.CrossEntropyLoss()(logits, y)               # logits (N,4,H,W) vs labels (N,H,W)
print(f"untrained cross-entropy: {loss.item():.3f}  (ln 4 = 1.386 for a random 4-class guess)")

if torch.backends.mps.is_available():
    dev = torch.device("mps")
    m = model.to(dev)
    with torch.no_grad():
        diff = (m(x.to(dev)).cpu() - logits).abs().max().item()
    print(f"max |cpu - mps| logits difference: {diff:.2e}")

    m.train()
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    xs, ys = x.to(dev), y.to(dev)
    times = []
    for i in range(4):
        t0 = time.time()
        opt.zero_grad()
        nn.CrossEntropyLoss()(m(xs), ys).backward()
        opt.step()
        torch.mps.synchronize()
        times.append(time.time() - t0)
    print("train step times (s), first is warm-up:", [round(t, 3) for t in times])
    print(f"MPS memory allocated: {torch.mps.current_allocated_memory() / 1e9:.2f} GB")
else:
    print("MPS not available, skipped device checks")
