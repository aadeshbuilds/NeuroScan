from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]

import argparse
import hashlib
import os
import subprocess
import time
import pandas as pd

SYN_ID = "syn51514132"
EXPECTED_MD5 = "1abc1e06776230cc440977e4472dd5e1"
ZIP_NAME = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData.zip"

p = argparse.ArgumentParser()
p.add_argument("--data-root", default="/tmp/neuroscan_data", help="where raw/extracted/processed live (not saved)")
DATA = Path(p.parse_args().data_root)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


# 1. data folders live in DATA; link them into the repo so every script runs unchanged
for name in ("raw", "extracted", "processed"):
    target = DATA / name
    target.mkdir(parents=True, exist_ok=True)
    link = ROOT / "data" / name
    if link.is_symlink() and link.resolve() == target.resolve():
        continue
    if link.exists() or link.is_symlink():
        raise SystemExit(f"{link} already exists and is not the link we need; remove it first")
    link.symlink_to(target, target_is_directory=True)

# 2. download (skipped if the zip is already there)
zip_path = DATA / "raw" / ZIP_NAME
if not zip_path.exists():
    token = os.environ.get("SYNAPSE_AUTH_TOKEN")
    if not token:
        raise SystemExit("SYNAPSE_AUTH_TOKEN is not set")
    import synapseclient
    log(f"downloading {SYN_ID} (13 GB) ...")
    syn = synapseclient.Synapse()
    syn.login(authToken=token, silent=True)
    entity = syn.get(SYN_ID, downloadLocation=str(DATA / "raw"))
    log(f"downloaded {entity.path}")

log("checking md5 ...")
got = md5_file(zip_path)
if got != EXPECTED_MD5:
    raise SystemExit(f"md5 mismatch: got {got}, expected {EXPECTED_MD5}")
log("md5 OK")

# 3. the same two steps as on the Mac
for script in ("make_dev_subset.py", "preprocess_dev.py"):
    log(f"running {script}")
    subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, check=True)

# 4. did we get the same crops as on the Mac?
mine = pd.read_csv(DATA / "processed" / "index.csv", dtype=str).sort_values("case_id").reset_index(drop=True)
ref_path = ROOT / "data" / "splits" / "processed_index_mac.csv"
if ref_path.exists():
    ref = pd.read_csv(ref_path, dtype=str).sort_values("case_id").reset_index(drop=True)
    if not mine.equals(ref):
        raise SystemExit("crop boxes differ from the Mac run: do not train on this data yet")
    log("crop boxes identical to the Mac run")
else:
    log("no Mac reference index found, skipped the comparison")
gb = sum(f.stat().st_size for f in (DATA / "processed").glob("*.npy")) / 1e9
log(f"ready: {len(mine)} cases, {gb:.2f} GB in {DATA / 'processed'}")
