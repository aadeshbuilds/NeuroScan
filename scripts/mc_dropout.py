from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import itertools
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.evaluation.metrics import case_metrics
from src.models.unet3d import UNet3D
from src.training.trainer import get_device

T, P, STRIDE, DROP = 10, 96, 48, 0.2
SINGLE = "--single" in sys.argv                 # one normal pass, dropout off
if SINGLE:
    T = 1
OUT = "reports/single_pass_val.csv" if SINGLE else "reports/mc_dropout_val.csv"

class AlwaysDropout(nn.Module):
    """Channel dropout that stays on in eval mode. x: (N, C, D, H, W)."""
    def forward(self, x):
        keep = (torch.rand(x.shape[0], x.shape[1], 1, 1, 1, device=x.device) >= DROP).float()
        return x * keep / (1 - DROP)

def starts(n):
    s = list(range(0, n - P + 1, STRIDE))
    return s if s[-1] == n - P else s + [n - P]

@torch.inference_mode()
def mc_predict(model, image, device):
    """image (4, D, H, W) -> mean class probabilities (4, D, H, W) over T dropout passes."""
    shape = image.shape[1:]
    pads = [(max(P - n, 0) // 2, max(P - n, 0) - max(P - n, 0) // 2) for n in shape]
    x = np.pad(np.asarray(image), [(0, 0)] + pads)
    total = np.zeros((4,) + x.shape[1:], dtype=np.float32)
    count = np.zeros(x.shape[1:], dtype=np.float32)
    for z, y, w in itertools.product(*(starts(n) for n in x.shape[1:])):
        sl = (slice(z, z + P), slice(y, y + P), slice(w, w + P))
        patch = torch.from_numpy(np.array(x[(slice(None),) + sl], dtype=np.float32))[None].to(device)
        probs = sum(model(patch).softmax(1) for _ in range(T)) / T      # (1, 4, P, P, P)
        total[(slice(None),) + sl] += probs[0].cpu().numpy()
        count[sl] += 1
    total /= count
    crop = tuple(slice(a, a + n) for (a, _), n in zip(pads, shape))
    return total[(slice(None),) + crop]

def auroc(score, is_error):
    """Chance that a random wrong voxel is more uncertain than a random right one."""
    n1 = int(is_error.sum()); n0 = len(is_error) - n1
    if not n1 or not n0:
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    return (ranks[is_error].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

torch.manual_seed(0)
device = get_device()
model = UNet3D(base=16, depth=4, norm="instance").to(device)
model.load_state_dict(torch.load(ROOT / "experiments/dropout_seed42/best.pt",
                                 map_location=device, weights_only=True))
if not SINGLE:
    model.drop = AlwaysDropout()
model.eval()

idx = pd.read_csv(ROOT / "data/processed/index.csv", dtype=str)
rng = np.random.default_rng(0)
rows = []
for cid in idx.loc[idx["split"] == "val", "case_id"]:
    image = np.load(ROOT / f"data/processed/{cid}_image.npy", mmap_mode="r")
    seg = np.load(ROOT / f"data/processed/{cid}_seg.npy")
    prob = mc_predict(model, image, device)
    pred = prob.argmax(0).astype(np.uint8)
    entropy = -(prob * np.log(prob + 1e-8)).sum(0)                      # (D, H, W)

    region = (seg > 0) | (pred > 0)                  # skip the easy background
    e, wrong = entropy[region], (pred != seg)[region]
    keep = rng.choice(len(e), min(len(e), 200_000), replace=False)
    m = case_metrics(pred, seg)
    rows.append({
        "case_id": cid,
        "dice_mean": np.mean([m["dice_WT"], m["dice_TC"], m["dice_ET"]]),
        "uncertainty": float(entropy[pred > 0].mean()) if (pred > 0).any() else float("nan"),
        "entropy_wrong": float(e[wrong].mean()), "entropy_right": float(e[~wrong].mean()),
        "error_auroc": auroc(e[keep], wrong[keep]),
    })
    print(f"{len(rows):>2}/30 {cid}  dice {rows[-1]['dice_mean']:.3f}  "
          f"unc {rows[-1]['uncertainty']:.3f}  auroc {rows[-1]['error_auroc']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / OUT, index=False)

df = pd.DataFrame(rows)
print("\nmeans:", df[["dice_mean", "entropy_wrong", "entropy_right", "error_auroc"]].mean().round(3).to_dict())
rank = df[["uncertainty", "dice_mean"]].rank()
print("rank correlation, patient uncertainty vs Dice:", round(rank.uncertainty.corr(rank.dice_mean), 3))
