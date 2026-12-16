from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import yaml
from src.training.run import train

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/training.yaml")
p.add_argument("--name")
p.add_argument("--epochs", type=int)
p.add_argument("--train-slices", choices=["all", "tumour"])
p.add_argument("--val-limit", type=int)
p.add_argument("--device")
a = p.parse_args()

cfg = yaml.safe_load(open(ROOT / a.config))
if a.name: cfg["experiment"] = a.name
if a.epochs: cfg["epochs"] = a.epochs
if a.train_slices: cfg["data"]["train_slices"] = a.train_slices
if a.val_limit: cfg["val_limit"] = a.val_limit
if a.device: cfg["device"] = a.device
train(cfg, ROOT)
