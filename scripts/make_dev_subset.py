from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import shutil
import zipfile
import numpy as np
import pandas as pd
import yaml

N = {"train": 120, "val": 30}
cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
dev_csv = ROOT / "data" / "splits" / "dev_subset.csv"

if dev_csv.exists():
    dev = pd.read_csv(dev_csv, dtype=str)                  # the committed list is the source of truth
    print("using the existing", dev_csv.relative_to(ROOT))
else:
    df = pd.read_csv(ROOT / cfg["splits_csv"], dtype=str)
    first = df[df["scan"] == "000"]                        # one case per patient
    assert first["patient_id"].is_unique
    assert first["patient_id"].nunique() == df["patient_id"].nunique()
    rng = np.random.default_rng(cfg["seed"])
    parts = []
    for split, n in N.items():
        pool = first[first["split"] == split].sort_values("patient_id")
        idx = np.sort(rng.choice(len(pool), size=n, replace=False))
        parts.append(pool.iloc[idx])
    dev = pd.concat(parts, ignore_index=True)
    dev.to_csv(dev_csv, index=False)
assert not (dev["split"] == "test").any()                  # test must stay untouched
assert dev["split"].value_counts().to_dict() == N
print(dev["split"].value_counts().to_dict())

out_root = ROOT / "data" / "extracted"
wanted = set(dev["case_id"])
n_files, n_bytes = 0, 0
with zipfile.ZipFile(ROOT / cfg["raw_zip"]) as z:
    for info in z.infolist():
        if info.is_dir():
            continue
        *_, case, fname = info.filename.split("/")
        if case in wanted:
            target = out_root / case / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n_files += 1
            n_bytes += info.file_size
assert n_files == 5 * len(dev), f"expected {5 * len(dev)} files, got {n_files}"
print(f"extracted {n_files} files for {len(dev)} cases, {n_bytes / 1e9:.2f} GB uncompressed")
