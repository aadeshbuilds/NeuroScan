import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from src.data.dataset import pad_to_canvas
from src.evaluation.evaluate import unpad_from_canvas, predict_volume, evaluate_split, summarize


class Decode(nn.Module):
    """Fake model: input channel 0 holds the class labels; returns confident logits for them."""
    def forward(self, x):
        lab = x[:, 0].round().long().clamp(0, 3)
        return nn.functional.one_hot(lab, 4).movedim(-1, 1).float() * 10


class Zeros(nn.Module):
    """Fake model: predicts background everywhere."""
    def forward(self, x):
        out = torch.zeros(x.shape[0], 4, *x.shape[2:])
        out[:, 0] = 10
        return out


def fill_all(seg):
    seg[1:3, 4:8, 3:6] = 1
    seg[2:4, 5:9, 4:7] = 2
    seg[3:5, 6:8, 5:7] = 3


def fill_no_et(seg):
    seg[2:4, 4:8, 3:6] = 1
    seg[3:5, 5:9, 4:7] = 2


SPECS = [("CASE-A", "val", (7, 31, 21), fill_all),       # odd sizes: padding parity matters
         ("CASE-B", "val", (5, 28, 18), fill_no_et)]


def build(tmp_path, specs=SPECS):
    rows = []
    for cid, split, shape, fill in specs:
        seg = np.zeros(shape, dtype=np.uint8)
        fill(seg)
        img = np.zeros((4,) + shape, dtype=np.float32)
        img[0] = seg                                       # labels hidden in channel 0 for the fake model
        np.save(tmp_path / f"{cid}_image.npy", img)
        np.save(tmp_path / f"{cid}_seg.npy", seg)
        rows.append({"case_id": cid, "split": split})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path / "index.csv"


def test_unpad_is_the_inverse_of_pad():
    arr = np.random.default_rng(0).random((3, 31, 21)).astype(np.float32)
    assert np.array_equal(unpad_from_canvas(pad_to_canvas(arr), 31, 21), arr)


def test_predict_volume_reconstructs_labels_exactly(tmp_path):
    build(tmp_path)
    img = np.load(tmp_path / "CASE-A_image.npy")
    seg = np.load(tmp_path / "CASE-A_seg.npy")
    pred = predict_volume(Decode(), img, "cpu", batch_size=3)    # 7 slices -> chunks of 3, 3, 1
    assert pred.shape == seg.shape and pred.dtype == np.uint8
    assert np.array_equal(pred, seg)


def test_perfect_fake_model_scores_one_and_flags_empty_et(tmp_path):
    csv = build(tmp_path)
    df = evaluate_split(Decode(), tmp_path, csv, "val", "cpu", batch_size=3)
    assert list(df["case_id"]) == ["CASE-A", "CASE-B"]
    assert (df[["dice_WT", "dice_TC", "dice_ET"]] == 1.0).all().all()
    assert df["gt_empty_ET"].tolist() == [False, True]


def test_background_model_scores_zero_where_tumour_exists(tmp_path):
    csv = build(tmp_path)
    df = evaluate_split(Zeros(), tmp_path, csv, "val", "cpu")
    assert (df["dice_WT"] == 0.0).all()
    assert df["dice_ET"].tolist() == [0.0, 1.0]       # case B has no ET: empty vs empty = 1.0


def test_limit_and_unknown_split(tmp_path):
    csv = build(tmp_path)
    assert len(evaluate_split(Decode(), tmp_path, csv, "val", "cpu", limit=1)) == 1
    with pytest.raises(ValueError):
        evaluate_split(Decode(), tmp_path, csv, "test", "cpu")


def test_summarize_separates_empty_truth_cases(tmp_path):
    csv = build(tmp_path)
    s = summarize(evaluate_split(Zeros(), tmp_path, csv, "val", "cpu")).set_index("region")
    assert s.loc["ET", "n_gt_empty"] == 1
    assert s.loc["ET", "mean_all"] == pytest.approx(0.5)
    assert s.loc["ET", "mean_nonempty"] == pytest.approx(0.0)
    assert s.loc["WT", "n_gt_empty"] == 0
