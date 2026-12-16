from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
from src.models.unet2d import UNet2D
from src.training.trainer import set_seed, get_device
from src.evaluation.evaluate import evaluate_split, summarize

PROC = ROOT / "data" / "processed"
set_seed(0)
device = get_device()
model = UNet2D(base=16).to(device)            # random weights: this is the "floor"

t0 = time.time()
df = evaluate_split(model, PROC, PROC / "index.csv", "val", device)
print(f"evaluated {len(df)} validation cases in {time.time() - t0:.1f} s on {device}")
print(summarize(df).round(3).to_string(index=False))

out = ROOT / "experiments" / "untrained_floor_val.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print("saved:", out.relative_to(ROOT))
