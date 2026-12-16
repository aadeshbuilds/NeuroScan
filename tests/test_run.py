import json
import numpy as np
import pandas as pd
import pytest
import torch
from src.models.unet2d import UNet2D
from src.training.run import train


def make_data(root):
    proc = root / "proc"
    proc.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for cid, split in [("T1", "train"), ("T2", "train"), ("V1", "val")]:
        img = rng.normal(size=(4, 6, 32, 24)).astype(np.float32)
        seg = (img[0] > 0.7).astype(np.uint8) + 2 * (img[0] > 1.5).astype(np.uint8)   # learnable from channel 0
        np.save(proc / f"{cid}_image.npy", img)
        np.save(proc / f"{cid}_seg.npy", seg)
        rows.append({"case_id": cid, "split": split})
    pd.DataFrame(rows).to_csv(proc / "index.csv", index=False)


def cfg(name="t", epochs=8):
    return {"experiment": name, "seed": 0, "device": "cpu", "progress": False,
            "data": {"processed_dir": "proc", "index_csv": "proc/index.csv",
                     "train_split": "train", "val_split": "val", "train_slices": "all"},
            "model": {"base": 4, "depth": 4}, "loss": {"ce_weight": 1.0, "dice_weight": 1.0},
            "optim": {"lr": 0.01, "batch_size": 4}, "epochs": epochs, "val_limit": None,
            "out_dir": "experiments"}


def test_run_writes_files_and_log(tmp_path):
    make_data(tmp_path)
    info = train(cfg(epochs=3), tmp_path)
    out = tmp_path / "experiments" / "t"
    for f in ("config.yaml", "log.csv", "run_info.json", "best.pt", "best_val_per_patient.csv"):
        assert (out / f).exists(), f
    log = pd.read_csv(out / "log.csv")
    assert list(log["epoch"]) == [1, 2, 3]
    assert {"train_loss", "val_dice_WT", "val_dice_TC", "val_dice_ET", "val_dice_mean"} <= set(log.columns)
    assert np.isfinite(log["train_loss"]).all()
    saved = json.loads((out / "run_info.json").read_text())
    assert saved["best_epoch"] in (1, 2, 3) and saved["val_cases"] == 1 and saved["train_slices"] == 12
    assert info["best_epoch"] == saved["best_epoch"]


def test_loss_decreases_on_learnable_data(tmp_path):
    make_data(tmp_path)
    train(cfg(epochs=8), tmp_path)
    log = pd.read_csv(tmp_path / "experiments" / "t" / "log.csv")
    assert log["train_loss"].iloc[-1] < log["train_loss"].iloc[0]


def test_refuses_to_overwrite_an_existing_run(tmp_path):
    make_data(tmp_path)
    train(cfg(epochs=1), tmp_path)
    with pytest.raises(FileExistsError):
        train(cfg(epochs=1), tmp_path)


def test_best_checkpoint_loads_and_runs(tmp_path):
    make_data(tmp_path)
    train(cfg(epochs=2), tmp_path)
    model = UNet2D(base=4, depth=4)
    model.load_state_dict(torch.load(tmp_path / "experiments" / "t" / "best.pt", map_location="cpu"))
    out = model.eval()(torch.zeros(1, 4, 208, 176))
    assert tuple(out.shape) == (1, 4, 208, 176)
