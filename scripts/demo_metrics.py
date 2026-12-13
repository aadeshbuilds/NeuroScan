from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from src.data.loading import find_case_dir, load_case
from src.evaluation.metrics import case_metrics

CASE = "BraTS-GLI-00000-000"
_, seg = load_case(find_case_dir(ROOT / "data" / "sample", CASE))   # (155, 240, 240) int64


def show(name, pred):
    m = case_metrics(pred, seg)
    acc = float((pred == seg).mean())
    print(f"{name:20s} voxel acc {acc:.4f} | Dice WT {m['dice_WT']:.3f}  TC {m['dice_TC']:.3f}  ET {m['dice_ET']:.3f}")


show("perfect", seg.copy())
show("all background", np.zeros_like(seg))
for s in (1, 2, 3, 5):
    show(f"shifted {s} voxel(s)", np.roll(seg, s, axis=2))   # slide the true mask sideways
