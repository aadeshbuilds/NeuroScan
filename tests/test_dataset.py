import numpy as np
import pandas as pd
import pytest
from torch.utils.data import DataLoader
from src.data.dataset import SliceDataset, pad_to_canvas, CANVAS

SPECS = {   # case_id: (split, (D, H, W), slices that contain tumour)
    "CASE-A": ("train", (6, 30, 20), [2, 3]),
    "CASE-B": ("train", (4, 28, 22), [0]),
    "CASE-C": ("val", (5, 26, 18), [1, 4]),
}


def make_processed(tmp_path, specs=SPECS):
    rng = np.random.default_rng(0)
    rows = []
    for cid, (split, (d, h, w), tumour_slices) in specs.items():
        img = rng.uniform(1, 2, size=(4, d, h, w)).astype(np.float32)   # all non-zero
        seg = np.zeros((d, h, w), dtype=np.uint8)
        for k in tumour_slices:
            seg[k, 5:8, 5:8] = 3
        np.save(tmp_path / f"{cid}_image.npy", img)
        np.save(tmp_path / f"{cid}_seg.npy", seg)
        rows.append({"case_id": cid, "split": split})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path / "index.csv"


def test_len_all_and_tumour(tmp_path):
    csv = make_processed(tmp_path)
    assert len(SliceDataset(tmp_path, csv, "train", "all")) == 6 + 4
    assert len(SliceDataset(tmp_path, csv, "train", "tumour")) == 3
    assert len(SliceDataset(tmp_path, csv, "val", "all")) == 5
    assert len(SliceDataset(tmp_path, csv, "val", "tumour")) == 2


def test_item_shapes_and_dtypes(tmp_path):
    csv = make_processed(tmp_path)
    s = SliceDataset(tmp_path, csv, "train", "all")[0]
    assert tuple(s["image"].shape) == (4,) + CANVAS and str(s["image"].dtype) == "torch.float32"
    assert tuple(s["seg"].shape) == CANVAS and str(s["seg"].dtype) == "torch.int64"
    assert (s["h"], s["w"]) == (30, 20)


def test_padding_is_centred_and_content_preserved(tmp_path):
    csv = make_processed(tmp_path)
    ds = SliceDataset(tmp_path, csv, "train", "tumour")
    s = ds[0]                                           # CASE-A, slice 2
    assert (s["case_id"], s["slice"]) == ("CASE-A", 2)
    img = np.load(tmp_path / "CASE-A_image.npy")
    top, left = (CANVAS[0] - 30) // 2, (CANVAS[1] - 20) // 2
    x = s["image"].numpy()
    assert np.array_equal(x[:, top:top + 30, left:left + 20], img[:, 2])
    assert x[:, :top].sum() == 0 and x[:, top + 30:].sum() == 0
    assert x[:, :, :left].sum() == 0 and x[:, :, left + 20:].sum() == 0
    assert int((s["seg"] == 3).sum()) == 9              # the 3x3 tumour block survived


def test_slice_too_big_raises(tmp_path):
    csv = make_processed(tmp_path, {"BIG": ("train", (2, 210, 20), [0])})
    ds = SliceDataset(tmp_path, csv, "train", "all")
    with pytest.raises(ValueError):
        ds[0]


def test_split_filter(tmp_path):
    csv = make_processed(tmp_path)
    assert set(SliceDataset(tmp_path, csv, "val", "all").cases) == {"CASE-C"}
    assert set(SliceDataset(tmp_path, csv, "train", "all").cases) == {"CASE-A", "CASE-B"}


def test_unknown_split_raises(tmp_path):
    csv = make_processed(tmp_path)
    with pytest.raises(ValueError):
        SliceDataset(tmp_path, csv, "test", "all")


def test_dataloader_batches_have_equal_shapes(tmp_path):
    csv = make_processed(tmp_path)
    ds = SliceDataset(tmp_path, csv, "train", "all")
    batch = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    assert tuple(batch["image"].shape) == (3, 4) + CANVAS
    assert tuple(batch["seg"].shape) == (3,) + CANVAS
    assert len(batch["case_id"]) == 3


def test_pad_to_canvas_values():
    arr = np.ones((2, 3, 4), dtype=np.float32)
    out = pad_to_canvas(arr, (8, 9))
    assert out.shape == (2, 8, 9)
    assert np.all(out[:, 2:5, 2:6] == 1)
    assert out.sum() == arr.sum()
