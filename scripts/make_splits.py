from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml
from src.data.manifest import build_manifest
from src.data.splits import make_patient_splits

cfg = yaml.safe_load(open(ROOT / "configs" / "data.yaml"))
manifest = build_manifest(ROOT / cfg["raw_zip"])
print("cases:", len(manifest), "| patients:", manifest["patient_id"].nunique())

df = make_patient_splits(manifest, cfg["seed"], cfg["fractions"])
assert df.groupby("patient_id")["split"].nunique().max() == 1   # no patient in two splits

per_patient = df.drop_duplicates("patient_id")["split"].value_counts()
per_case = df["split"].value_counts()
two_scan = df.groupby("patient_id").filter(lambda g: len(g) > 1).drop_duplicates("patient_id")["split"].value_counts()
for s in ["train", "val", "test"]:
    print(f"{s}: {per_patient[s]} patients, {per_case[s]} cases, {two_scan.get(s, 0)} two-scan patients")

out = ROOT / cfg["splits_csv"]
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print("saved:", out)
