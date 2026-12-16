import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import SliceDataset
from src.evaluation.evaluate import evaluate_split, summarize
from src.models.unet2d import UNet2D
from src.training.losses import DiceCELoss
from src.training.trainer import get_device, set_seed, train_step

REGIONS = ("WT", "TC", "ET")


def _git_commit(root):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def _mps_driver_gb(device):
    """Memory the MPS driver has reserved. NOT the peak usage."""
    if device.type != "mps":
        return None
    try:
        return round(torch.mps.driver_allocated_memory() / 1e9, 2)
    except Exception:
        return None


def train(cfg, root):
    root = Path(root)
    set_seed(cfg["seed"])
    device = get_device() if cfg.get("device", "auto") == "auto" else torch.device(cfg["device"])

    out = root / cfg["out_dir"] / cfg["experiment"]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files. Pick a new experiment name.")
    out.mkdir(parents=True, exist_ok=True)
    git_at_start = _git_commit(root)   # recorded at the START of the run
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    d = cfg["data"]
    proc, idx_csv = root / d["processed_dir"], root / d["index_csv"]
    train_ds = SliceDataset(proc, idx_csv, d["train_split"], d["train_slices"])
    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_ds, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                        generator=gen, num_workers=0)

    model = UNet2D(base=cfg["model"]["base"], depth=cfg["model"]["depth"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = DiceCELoss(cfg["loss"]["ce_weight"], cfg["loss"]["dice_weight"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optim"]["lr"])
    print(f"[{cfg['experiment']}] device={device} params={n_params:,} "
          f"train: {len(train_ds.cases)} cases / {len(train_ds)} slices ({d['train_slices']})")

    rows, best_val, best_epoch, n_val_cases = [], -np.inf, None, None
    t_run = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        losses = []
        it = tqdm(loader, desc=f"epoch {epoch}", leave=False) if cfg.get("progress", True) else loader
        for batch in it:
            x, y = batch["image"].to(device), batch["seg"].to(device)
            loss = train_step(model, x, y, criterion, optimizer)
            if not np.isfinite(loss):
                raise RuntimeError(f"non-finite loss in epoch {epoch}")
            losses.append(loss)
        train_s = time.time() - t0

        t1 = time.time()
        df = evaluate_split(model, proc, idx_csv, d["val_split"], device, limit=cfg.get("val_limit"))
        s = summarize(df).set_index("region")
        val_s = time.time() - t1
        n_val_cases = len(df)
        val = {r: float(s.loc[r, "mean_all"]) for r in REGIONS}
        val_mean = float(np.mean(list(val.values())))

        rows.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                     "val_dice_WT": val["WT"], "val_dice_TC": val["TC"], "val_dice_ET": val["ET"],
                     "val_dice_mean": val_mean, "train_s": round(train_s, 1), "val_s": round(val_s, 1),
                     "mps_driver_gb": _mps_driver_gb(device)})
        pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
        print(f"epoch {epoch:2d} | loss {rows[-1]['train_loss']:.4f} | val Dice "
              f"WT {val['WT']:.3f} TC {val['TC']:.3f} ET {val['ET']:.3f} (mean {val_mean:.3f}) "
              f"| {train_s:.0f}s train + {val_s:.0f}s val")

        if val_mean > best_val:
            best_val, best_epoch = val_mean, epoch
            torch.save(model.state_dict(), out / "best.pt")
            df.to_csv(out / "best_val_per_patient.csv", index=False)

    info = {"experiment": cfg["experiment"], "git_commit": git_at_start, "seed": cfg["seed"],
            "device": str(device), "torch": torch.__version__, "parameters": n_params,
            "train_cases": len(train_ds.cases), "train_slices": len(train_ds),
            "val_cases": n_val_cases, "epochs": cfg["epochs"], "best_epoch": best_epoch,
            "best_val_dice_mean": best_val, "total_minutes": round((time.time() - t_run) / 60, 2)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"done: best epoch {best_epoch} (val mean Dice {best_val:.3f}) in {info['total_minutes']} min -> {out}")
    return info
