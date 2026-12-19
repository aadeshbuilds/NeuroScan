import json
import numpy as np
import pandas as pd
import pytest
import torch
from src.models.unet3d import UNet3D
from src.training.run3d import train3d


def make_data(root):
    proc = root / "proc"
    proc.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for cid, split in [("T1", "train"), ("T2", "train"), ("V1", "val")]:
        img = rng.normal(size=(4, 20, 24, 20)).astype(np.float32)
        seg = (img[0] > 0.7).astype(np.uint8) + 2 * (img[0] > 1.5).astype(np.uint8)   # learnable from channel 0
        np.save(proc / f"{cid}_image.npy", img)
        np.save(proc / f"{cid}_seg.npy", seg)
        rows.append({"case_id": cid, "split": split})
    pd.DataFrame(rows).to_csv(proc / "index.csv", index=False)


def cfg(name="t", steps=7, val_every=3):
    return {"experiment": name, "seed": 0, "device": "cpu", "progress": False,
            "data": {"processed_dir": "proc", "index_csv": "proc/index.csv",
                     "train_split": "train", "val_split": "val"},
            "patch": {"size": 16, "fg_prob": 0.5, "patches_per_case": 2},
            "model": {"base": 4, "depth": 2}, "loss": {"ce_weight": 1.0, "dice_weight": 1.0},
            "optim": {"lr": 0.01, "batch_size": 2}, "steps": steps, "val_every": val_every,
            "val_limit": None, "eval": {"patch": None, "stride": None, "batch_size": 2},
            "out_dir": "experiments"}


def test_run_writes_files_and_validates_on_schedule(tmp_path):
    make_data(tmp_path)
    info = train3d(cfg(steps=7, val_every=3), tmp_path)
    out = tmp_path / "experiments" / "t"
    for f in ("config.yaml", "log.csv", "run_info.json", "best.pt", "best_val_per_patient.csv"):
        assert (out / f).exists(), f
    log = pd.read_csv(out / "log.csv")
    assert list(log["step"]) == [3, 6, 7]                       # every 3 steps, plus a final validation
    assert {"train_loss", "val_dice_WT", "val_dice_TC", "val_dice_ET", "val_dice_mean", "s_per_step"} <= set(log.columns)
    assert np.isfinite(log["train_loss"]).all()
    saved = json.loads((out / "run_info.json").read_text())
    assert saved["best_step"] in (3, 6, 7) and saved["val_cases"] == 1 and saved["train_cases"] == 2
    assert saved["eval_patch"] == 16 and saved["eval_stride"] == 8      # defaults to the training patch
    assert info["best_step"] == saved["best_step"]


def test_loss_decreases_on_learnable_data(tmp_path):
    make_data(tmp_path)
    train3d(cfg(steps=60, val_every=30), tmp_path)
    log = pd.read_csv(tmp_path / "experiments" / "t" / "log.csv")
    assert log["train_loss"].iloc[-1] < log["train_loss"].iloc[0]


def test_refuses_to_overwrite_an_existing_run(tmp_path):
    make_data(tmp_path)
    train3d(cfg(steps=2, val_every=2), tmp_path)
    with pytest.raises(FileExistsError):
        train3d(cfg(steps=2, val_every=2), tmp_path)


def test_best_checkpoint_loads_and_runs(tmp_path):
    make_data(tmp_path)
    train3d(cfg(steps=2, val_every=2), tmp_path)
    model = UNet3D(base=4, depth=2, norm="instance")
    model.load_state_dict(torch.load(tmp_path / "experiments" / "t" / "best.pt", map_location="cpu"))
    out = model.eval()(torch.zeros(1, 4, 16, 16, 16))
    assert tuple(out.shape) == (1, 4, 16, 16, 16)


def test_invalid_schedule_raises_before_creating_anything(tmp_path):
    make_data(tmp_path)
    with pytest.raises(ValueError):
        train3d(cfg(steps=5, val_every=0), tmp_path)
    assert not (tmp_path / "experiments").exists()


def test_amp_on_cpu_raises_before_creating_anything(tmp_path):
    make_data(tmp_path)
    c = cfg()
    c["optim"]["amp"] = True
    with pytest.raises(ValueError):
        train3d(c, tmp_path)
    assert not (tmp_path / "experiments").exists()


def test_run_with_ram_cache(tmp_path):
    make_data(tmp_path)
    c = cfg(steps=3, val_every=3)
    c["patch"]["cache"] = True
    info = train3d(c, tmp_path)
    assert info["best_step"] == 3 and info["ram_cache"] is True and info["amp"] is False
