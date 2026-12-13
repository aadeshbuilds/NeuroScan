from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import nibabel as nib

dev = pd.read_csv(ROOT / "data" / "splits" / "dev_subset.csv", dtype=str)
train = dev[dev["split"] == "train"]               # train only, never test

rows, shapes, spacings = [], set(), set()
for cid in train["case_id"]:
    img = nib.load(ROOT / "data" / "extracted" / cid / f"{cid}-seg.nii.gz")
    seg = np.rint(np.asarray(img.dataobj)).astype(np.int16)
    assert set(np.unique(seg)) <= {0, 1, 2, 3}, f"{cid}: unexpected label"
    shapes.add(seg.shape)
    zooms = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])
    spacings.add(zooms)
    cm3 = float(np.prod(zooms)) / 1000.0           # voxel volume in cm^3
    n1, n2, n3 = (int((seg == k).sum()) for k in (1, 2, 3))
    rows.append({"case_id": cid, "n1": n1, "n2": n2, "n3": n3,
                 "WT_cm3": (n1 + n2 + n3) * cm3, "TC_cm3": (n1 + n3) * cm3, "ET_cm3": n3 * cm3})

s = pd.DataFrame(rows)
print("train dev cases:", len(s))
print("shapes:", shapes)
print("spacings (mm):", spacings)
print("cases with no label 1 / 2 / 3:", int((s.n1 == 0).sum()), int((s.n2 == 0).sum()), int((s.n3 == 0).sum()))
print("\nregion volume in cm^3 (min, 25%, median, 75%, max):")
for r in ["WT_cm3", "TC_cm3", "ET_cm3"]:
    q = np.percentile(s[r], [0, 25, 50, 75, 100])
    print(f"  {r[:2]}: " + "  ".join(f"{v:7.1f}" for v in q))
s.to_csv(ROOT / "reports" / "label_stats_dev_train.csv", index=False)
print("saved: reports/label_stats_dev_train.csv")
