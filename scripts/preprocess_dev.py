from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.data.preprocessing import preprocess_case

dev = pd.read_csv(ROOT / "data" / "splits" / "dev_subset.csv", dtype=str)
out_dir = ROOT / "data" / "processed"
t0 = time.time()
rows = []
for _, r in tqdm(dev.iterrows(), total=len(dev)):
    info = preprocess_case(ROOT / "data" / "extracted" / r["case_id"], out_dir, margin=4)
    info["split"] = r["split"]
    rows.append(info)
idx = pd.DataFrame(rows)
idx.to_csv(out_dir / "index.csv", index=False)

full = 155 * 240 * 240
kept = (idx.shape_D * idx.shape_H * idx.shape_W) / full
gb = sum(p.stat().st_size for p in out_dir.glob("*.npy")) / 1e9
print(f"\nprocessed {len(idx)} cases in {(time.time() - t0) / 60:.1f} min | {gb:.2f} GB on disk")
for ax in ("D", "H", "W"):
    col = idx[f"shape_{ax}"]
    print(f"cropped {ax}: min {col.min()}  median {int(col.median())}  max {col.max()}")
print(f"voxels kept vs full volume: mean {kept.mean():.2f}  (min {kept.min():.2f}, max {kept.max():.2f})")
print("saved: data/processed/index.csv")
