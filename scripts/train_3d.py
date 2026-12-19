from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse
import yaml
from src.training.run3d import train3d

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/training3d.yaml")
p.add_argument("--name")
p.add_argument("--steps", type=int)
p.add_argument("--val-every", type=int)
p.add_argument("--patch", type=int)
p.add_argument("--batch-size", type=int)
p.add_argument("--val-limit", type=int)
p.add_argument("--device")
p.add_argument("--amp", action="store_true", help="fp16 autocast (CUDA only)")
p.add_argument("--cache", action="store_true", help="load all train volumes into RAM")
a = p.parse_args()

cfg = yaml.safe_load(open(ROOT / a.config))
if a.name: cfg["experiment"] = a.name
if a.steps: cfg["steps"] = a.steps
if a.val_every: cfg["val_every"] = a.val_every
if a.patch: cfg["patch"]["size"] = a.patch
if a.batch_size: cfg["optim"]["batch_size"] = a.batch_size
if a.val_limit: cfg["val_limit"] = a.val_limit
if a.device: cfg["device"] = a.device
if a.amp: cfg["optim"]["amp"] = True
if a.cache: cfg["patch"]["cache"] = True
train3d(cfg, ROOT)
