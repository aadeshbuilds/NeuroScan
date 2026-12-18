from functools import partial
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from src.evaluation.evaluate import evaluate_split
from src.evaluation.sliding import window_starts, sliding_window_predict


class Decode(nn.Module):
    """Fake model: input channel 0 holds the class labels; returns confident logits for them."""
    def forward(self, x):
        lab = x[:, 0].round().long().clamp(0, 3)
        return nn.functional.one_hot(lab, 4).movedim(-1, 1).float() * 10


class Constant(nn.Module):
    """Fake model: predicts class 3 everywhere."""
    def forward(self, x):
        out = torch.zeros(x.shape[0], 4, *x.shape[2:])
        out[:, 3] = 10
        return out


class HalfSplit(nn.Module):
    """Fake model whose answer depends on the position INSIDE the window (axis 0, first vs second half)."""
    def forward(self, x):
        P = x.shape[2]
        eps = 1e-6
        first = torch.tensor([eps, 0.6, 0.4, eps]).log()
        second = torch.tensor([eps, eps, 1.0, eps]).log()
        out = torch.zeros(x.shape[0], 4, *x.shape[2:])
        out[:, :, : P // 2] = first.view(1, 4, 1, 1, 1)
        out[:, :, P // 2:] = second.view(1, 4, 1, 1, 1)
        return out


def make_volume(shape, seed=0):
    rng = np.random.default_rng(seed)
    seg = rng.integers(0, 4, size=shape).astype(np.uint8)
    img = np.zeros((4,) + shape, dtype=np.float32)
    img[0] = seg
    return img, seg


def test_window_starts_small_axis_is_single_window():
    assert window_starts(10, 16, 8) == [0]
    assert window_starts(16, 16, 8) == [0]


def test_window_starts_known_values():
    assert window_starts(144, 96, 48) == [0, 48]
    assert window_starts(97, 96, 48) == [0, 1]
    assert window_starts(179, 96, 48) == [0, 42, 83]


@pytest.mark.parametrize("patch,stride", [(96, 48), (16, 8), (16, 16)])
def test_windows_cover_every_index_with_small_gaps(patch, stride):
    for n in range(patch + 1, 4 * patch, 5):
        s = window_starts(n, patch, stride)
        assert s[0] == 0 and s[-1] == n - patch
        assert all(b - a <= stride for a, b in zip(s, s[1:]))
        covered = np.zeros(n, dtype=bool)
        for a in s:
            covered[a:a + patch] = True
        assert covered.all()


def test_constant_model_covers_every_voxel_including_padded_axes():
    for shape in [(20, 33, 17), (10, 40, 12), (16, 16, 16)]:
        img = np.zeros((4,) + shape, dtype=np.float32)
        pred = sliding_window_predict(Constant(), img, "cpu", patch=16, stride=8, batch_size=3)
        assert pred.shape == shape and pred.dtype == np.uint8
        assert (pred == 3).all()


def test_decode_model_reconstructs_labels_exactly():
    for shape in [(20, 33, 17), (10, 40, 12), (37, 16, 21)]:
        img, seg = make_volume(shape)
        pred = sliding_window_predict(Decode(), img, "cpu", patch=16, stride=8, batch_size=2)
        assert np.array_equal(pred, seg)


def test_batch_size_does_not_change_the_result():
    img, _ = make_volume((20, 33, 17), seed=1)
    a = sliding_window_predict(Decode(), img, "cpu", patch=16, stride=8, batch_size=1)
    b = sliding_window_predict(Decode(), img, "cpu", patch=16, stride=8, batch_size=7)
    assert np.array_equal(a, b)


def test_bad_stride_raises():
    img = np.zeros((4, 20, 20, 20), dtype=np.float32)
    with pytest.raises(ValueError):
        sliding_window_predict(Decode(), img, "cpu", patch=16, stride=17)
    with pytest.raises(ValueError):
        sliding_window_predict(Decode(), img, "cpu", patch=16, stride=0)


def test_non_4d_image_raises():
    with pytest.raises(ValueError):
        sliding_window_predict(Decode(), np.zeros((20, 20, 20), dtype=np.float32), "cpu", patch=16, stride=8)


def test_overlapping_windows_are_averaged_not_overwritten():
    img = np.zeros((4, 24, 16, 16), dtype=np.float32)       # axis 0 gets two windows: starts 0 and 8
    assert window_starts(24, 16, 8) == [0, 8]
    pred = sliding_window_predict(HalfSplit(), img, "cpu", patch=16, stride=8, batch_size=1)
    expected = np.array([1] * 8 + [2] * 16)                 # overlap z=8..15: mean of (0,1.0) and (0.6,0.4) -> class 2
    assert np.array_equal(pred[:, 0, 0], expected)
    assert (pred == pred[:, :1, :1]).all()


def test_evaluate_split_accepts_a_3d_predict_fn(tmp_path):
    shape = (20, 33, 17)
    seg = np.zeros(shape, dtype=np.uint8)
    seg[2:6, 4:9, 3:8] = 1
    seg[3:7, 5:10, 4:9] = 2
    seg[4:6, 6:8, 5:7] = 3
    img = np.zeros((4,) + shape, dtype=np.float32)
    img[0] = seg
    np.save(tmp_path / "V1_image.npy", img)
    np.save(tmp_path / "V1_seg.npy", seg)
    pd.DataFrame([{"case_id": "V1", "split": "val"}]).to_csv(tmp_path / "index.csv", index=False)
    fn = partial(sliding_window_predict, patch=16, stride=8, batch_size=2)
    df = evaluate_split(Decode(), tmp_path, tmp_path / "index.csv", "val", "cpu", predict_fn=fn)
    assert len(df) == 1
    assert (df[["dice_WT", "dice_TC", "dice_ET"]] == 1.0).all().all()
