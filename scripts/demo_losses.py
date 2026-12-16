from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.data.dataset import SliceDataset
from src.models.unet2d import UNet2D
from src.training.losses import soft_dice_loss, DiceCELoss

PROC = ROOT / "data" / "processed"
torch.manual_seed(0)
ds = SliceDataset(PROC, PROC / "index.csv", "train", "tumour")
batch = next(iter(DataLoader(ds, batch_size=16, shuffle=True)))
x, y = batch["image"], batch["seg"]
N, H, W = y.shape

freq = torch.bincount(y.flatten(), minlength=4).float()
freq = freq / freq.sum()
print("class shares in this batch: bg %.4f  l1 %.4f  l2 %.4f  l3 %.4f" % tuple(freq.tolist()))


def report(name, logits):
    ce = F.cross_entropy(logits, y).item()
    dl = soft_dice_loss(logits, y).item()
    print(f"{name:36s} CE {ce:7.4f} | soft-Dice loss {dl:.4f}")


oracle = F.one_hot(y, 4).movedim(-1, 1).float() * 40.0
prior = torch.log(freq.clamp(min=1e-8)).view(1, 4, 1, 1).expand(N, 4, H, W).contiguous()
untrained = UNet2D(base=16).eval()(x).detach()

report("oracle (perfect, confident)", oracle)
report("prior only (class shares everywhere)", prior)
report("untrained U-Net", untrained)
report("all-equal logits (uniform guess)", torch.zeros(N, 4, H, W))

if torch.backends.mps.is_available():
    dev = torch.device("mps")
    logits = torch.randn(N, 4, H, W)
    crit = DiceCELoss()
    cpu_val = crit(logits, y).item()
    lg = logits.to(dev).requires_grad_(True)
    val = crit(lg, y.to(dev))
    val.backward()
    print(f"DiceCE on random logits: CPU {cpu_val:.6f} | MPS {val.item():.6f} | "
          f"MPS gradient finite: {bool(torch.isfinite(lg.grad).all())}")
