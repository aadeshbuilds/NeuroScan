from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch

from src.evaluation.evaluate import evaluate_split
from src.evaluation.sliding import sliding_window_predict
from src.models.unet3d import UNet3D
from src.training.trainer import get_device

MODELS = {42: "baseline_3d_unet", 43: "loss_dicece_seed43", 44: "loss_dicece_seed44"}
CONDITIONS = {"none": None, "drop_ch0": 0, "drop_ch1": 1, "drop_ch2": 2, "drop_ch3": 3}
device = get_device()
rows = []

def predict(model, image, device, channel):
    x = np.array(image)                      # (4, D, H, W) copy
    if channel is not None:
        x[channel] = 0.0
    with torch.no_grad():
        return sliding_window_predict(model, x, device)   # (D, H, W)

for seed, name in MODELS.items():
    model = UNet3D(base=16, depth=4, norm="instance").to(device)
    model.load_state_dict(torch.load(ROOT / f"experiments/{name}/best.pt",
                                     map_location=device, weights_only=True))
    model.eval()
    for cond, ch in CONDITIONS.items():
        df = evaluate_split(model, ROOT / "data/processed", ROOT / "data/processed/index.csv",
                            "val", device,
                            predict_fn=lambda m, im, dev, ch=ch: predict(m, im, dev, ch))
        means = df[["dice_WT", "dice_TC", "dice_ET"]].mean()
        rows.append({"seed": seed, "condition": cond, **means})
        print(seed, cond, means.round(3).to_dict(), flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "reports/modality_dropout_eval.csv", index=False)

print(pd.DataFrame(rows).groupby("condition")[["dice_WT", "dice_TC", "dice_ET"]].mean().round(3))
