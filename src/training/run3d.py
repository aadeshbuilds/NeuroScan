import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.patches import PatchDataset
from src.evaluation.evaluate import evaluate_split, summarize
from src.evaluation.sliding import sliding_window_predict
from src.models.unet3d import UNet3D
from src.training.losses import DiceCELoss
from src.training.run import REGIONS, _git_commit, _mps_driver_gb
from src.training.trainer import get_device, set_seed, train_step


def _batches(loader):
    """Endless stream of batches: a fresh shuffled pass whenever the loader runs out."""
    while True:
        for batch in loader:
            yield batch


def train3d(cfg, root):
    root = Path(root)
    steps, val_every = int(cfg["steps"]), int(cfg["val_every"])
    if steps <= 0 or val_every <= 0:
        raise ValueError("steps and val_every must be positive")

    set_seed(cfg["seed"])
    device = get_device() if cfg.get("device", "auto") == "auto" else torch.device(cfg["device"])
    amp = bool(cfg["optim"].get("amp", False))
    if amp and device.type != "cuda":
        raise ValueError(f"optim.amp needs a CUDA device, but the device is {device}")

    out = root / cfg["out_dir"] / cfg["experiment"]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files. Pick a new experiment name.")
    out.mkdir(parents=True, exist_ok=True)
    git_at_start = _git_commit(root)                     # recorded at the START of the run
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    d = cfg["data"]
    proc, idx_csv = root / d["processed_dir"], root / d["index_csv"]
    patch = int(cfg["patch"]["size"])
    cache = bool(cfg["patch"].get("cache", False))
    t_load = time.time()
    train_ds = PatchDataset(proc, idx_csv, d["train_split"], patch=patch, fg_prob=cfg["patch"]["fg_prob"],
                            patches_per_case=cfg["patch"]["patches_per_case"], seed=cfg["seed"], cache=cache,
                            flip=bool(cfg["patch"].get("flip", False)))
    load_s = time.time() - t_load
    gen = torch.Generator().manual_seed(cfg["seed"])
    loader = DataLoader(train_ds, batch_size=cfg["optim"]["batch_size"], shuffle=True,
                        generator=gen, num_workers=0)
    batches = _batches(loader)

    ev = cfg.get("eval") or {}
    eval_patch = int(ev.get("patch") or patch)
    eval_stride = int(ev.get("stride") or eval_patch // 2)
    predict = partial(sliding_window_predict, patch=eval_patch, stride=eval_stride,
                      batch_size=ev.get("batch_size", 2))

    model = UNet3D(base=cfg["model"]["base"], depth=cfg["model"]["depth"], norm="instance",
                   dropout=float(cfg["model"].get("dropout", 0.0))).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    criterion = DiceCELoss(cfg["loss"]["ce_weight"], cfg["loss"]["dice_weight"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optim"]["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    amp_device = "cuda" if amp else None
    print(f"[{cfg['experiment']}] device={device} amp={amp} ram_cache={cache} (loaded in {load_s:.0f}s) "
          f"params={n_params:,} patch={patch} eval window={eval_patch}/{eval_stride} "
          f"train cases={len(train_ds.cases)} steps={steps} validate every {val_every}")

    rows, losses = [], []
    best_val, best_step, n_val_cases = -np.inf, None, None
    bar = tqdm(total=steps, desc="steps", leave=False) if cfg.get("progress", True) else None
    t_run = t_train = time.time()
    for step in range(1, steps + 1):
        b = next(batches)
        loss = train_step(model, b["image"].to(device), b["seg"].to(device), criterion, optimizer,
                          scaler=scaler, amp_device=amp_device)
        if not np.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        losses.append(loss)
        if bar:
            bar.update(1)

        if step % val_every == 0 or step == steps:
            train_s = time.time() - t_train
            t1 = time.time()
            df = evaluate_split(model, proc, idx_csv, d["val_split"], device,
                                predict_fn=predict, limit=cfg.get("val_limit"))
            val_s = time.time() - t1
            s = summarize(df).set_index("region")
            val = {r: float(s.loc[r, "mean_all"]) for r in REGIONS}
            val_mean = float(np.mean(list(val.values())))
            n_val_cases = len(df)
            rows.append({"step": step, "train_loss": float(np.mean(losses)),
                         "val_dice_WT": val["WT"], "val_dice_TC": val["TC"], "val_dice_ET": val["ET"],
                         "val_dice_mean": val_mean, "s_per_step": round(train_s / len(losses), 3),
                         "train_s": round(train_s, 1), "val_s": round(val_s, 1),
                         "mps_driver_gb": _mps_driver_gb(device)})
            pd.DataFrame(rows).to_csv(out / "log.csv", index=False)
            print(f"step {step:6d} | loss {rows[-1]['train_loss']:.4f} | val Dice WT {val['WT']:.3f} "
                  f"TC {val['TC']:.3f} ET {val['ET']:.3f} (mean {val_mean:.3f}) | "
                  f"{rows[-1]['s_per_step']:.2f} s/step + {val_s:.0f}s val")
            if val_mean > best_val:
                best_val, best_step = val_mean, step
                torch.save(model.state_dict(), out / "best.pt")
                df.to_csv(out / "best_val_per_patient.csv", index=False)
            losses = []
            t_train = time.time()                       # validation time is not counted as training time
    if bar:
        bar.close()

    info = {"experiment": cfg["experiment"], "git_commit": git_at_start, "seed": cfg["seed"],
            "device": str(device), "amp": amp, "ram_cache": cache, "torch": torch.__version__,
            "parameters": n_params, "patch": patch, "eval_patch": eval_patch, "eval_stride": eval_stride,
            "batch_size": cfg["optim"]["batch_size"], "train_cases": len(train_ds.cases),
            "val_cases": n_val_cases, "steps": steps, "val_every": val_every,
            "best_step": best_step, "best_val_dice_mean": best_val,
            "total_minutes": round((time.time() - t_run) / 60, 2)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2))
    print(f"done: best step {best_step} (val mean Dice {best_val:.3f}) in {info['total_minutes']} min -> {out}")
    return info
