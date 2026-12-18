from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
from functools import partial
from src.models.unet3d import UNet3D
from src.training.trainer import set_seed, get_device
from src.evaluation.evaluate import evaluate_split, summarize
from src.evaluation.sliding import sliding_window_predict

PROC = ROOT / "data" / "processed"
set_seed(0)
device = get_device()
model = UNet3D(base=16, depth=4, norm="instance").to(device)      # random weights: the 3D "floor"
predict = partial(sliding_window_predict, patch=96, stride=48, batch_size=2)

t0 = time.time()
evaluate_split(model, PROC, PROC / "index.csv", "val", device, predict_fn=predict, limit=3)
per = (time.time() - t0) / 3
print(f"timing on 3 patients (includes GPU warm-up): {per:.1f} s per patient -> about {per * 30 / 60:.1f} min for all 30")

t0 = time.time()
df = evaluate_split(model, PROC, PROC / "index.csv", "val", device, predict_fn=predict)
print(f"evaluated {len(df)} validation patients in {(time.time() - t0) / 60:.1f} min on {device}")
print(summarize(df).round(3).to_string(index=False))
out = ROOT / "experiments" / "untrained_floor_3d_val.csv"
df.to_csv(out, index=False)
print("saved:", out.relative_to(ROOT))
