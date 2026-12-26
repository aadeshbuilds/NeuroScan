from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import shutil
import tempfile
import zipfile
import numpy as np
import pandas as pd
import torch

from src.data.preprocessing import preprocess_case
from src.evaluation.metrics import case_metrics
from src.evaluation.sliding import sliding_window_predict
from src.models.unet3d import UNet3D
from src.training.trainer import get_device

p = argparse.ArgumentParser()
p.add_argument("--split", choices=["val", "test"], required=True)
p.add_argument("--zip", required=True)
p.add_argument("--weights", required=True, help="folder with dropout_seed42.pt, 43, 44")
p.add_argument("--out", required=True)
a = p.parse_args()

if a.split == "val":                                        # the 30 patients used so far
    dev = pd.read_csv(ROOT / "data/splits/dev_subset.csv", dtype=str)
    cases = sorted(dev.loc[dev["split"] == "val", "case_id"])
    assert len(cases) == 30
else:                                                       # fixed in the README: scan 000
    df = pd.read_csv(ROOT / "data/splits/splits_seed42.csv", dtype=str)
    cases = sorted(df.loc[(df["split"] == "test") & (df["scan"] == "000"), "case_id"])
    assert len(cases) == 170, len(cases)

device = get_device()
models = {}
for seed in (42, 43, 44):
    model = UNet3D(base=16, depth=4, norm="instance", dropout=0.2)
    model.load_state_dict(torch.load(Path(a.weights) / f"dropout_seed{seed}.pt",
                                     map_location="cpu", weights_only=True))
    models[seed] = model.to(device).eval()                  # eval: dropout off

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
rows = []
with zipfile.ZipFile(a.zip) as z:
    members = {}
    for info in z.infolist():
        if not info.is_dir():
            members.setdefault(info.filename.split("/")[-2], []).append(info)
    for n, cid in enumerate(cases, 1):
        with tempfile.TemporaryDirectory() as tmp:
            case_dir, done = Path(tmp) / cid, Path(tmp) / "processed"
            case_dir.mkdir()
            done.mkdir()
            for info in members[cid]:
                with z.open(info) as src, open(case_dir / info.filename.split("/")[-1], "wb") as dst:
                    shutil.copyfileobj(src, dst)
            preprocess_case(case_dir, done, margin=4)
            image = np.load(done / f"{cid}_image.npy")      # (4, D, H, W)
            seg = np.load(done / f"{cid}_seg.npy")          # (D, H, W)
        for seed, model in models.items():
            with torch.inference_mode():
                pred = sliding_window_predict(model, image, device)
            rows.append({"seed": seed, "case_id": cid, **case_metrics(pred, seg)})
        pd.DataFrame(rows).to_csv(out / f"{a.split}_per_case.csv", index=False)
        print(f"{n}/{len(cases)} {cid}", flush=True)

df = pd.DataFrame(rows)
cols = ["dice_WT", "dice_TC", "dice_ET"]
table = df.groupby("seed")[cols].mean()
table["mean"] = table.mean(axis=1)
print(f"\n===== {a.split} ({len(cases)} patients) =====")
print(table.round(3).to_string())
print("3-seed average:", table.mean().round(3).to_dict())
print("median (all seeds):", df[cols].median().round(3).to_dict())
