import numpy as np
import pandas as pd
import pytest
from torch.utils.data import DataLoader
from src.data.patches import PatchDataset, pad_to_cube

SPECS = {
    "A": ("train", (20, 24, 22), (15, 18, 3)),     # tumour near a corner
    "B": ("train", (18, 20, 26), (2, 3, 22)),      # tumour near the opposite corner
    "C": ("val", (20, 20, 20), (5, 5, 5)),
}


def make_processed(tmp_path, specs):
    rng = np.random.default_rng(0)
    rows = []
    for cid, (split, shape, box) in specs.items():
        img = rng.normal(size=(4,) + shape).astype(np.float32)
        seg = np.zeros(shape, dtype=np.uint8)
        if box is not None:
            z, y, x = box
            seg[z:z + 2, y:y + 2, x:x + 2] = 3
        np.save(tmp_path / f"{cid}_image.npy", img)
        np.save(tmp_path / f"{cid}_seg.npy", seg)
        rows.append({"case_id": cid, "split": split})
    pd.DataFrame(rows).to_csv(tmp_path / "index.csv", index=False)
    return tmp_path / "index.csv"


def test_shapes_and_dtypes(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    s = PatchDataset(tmp_path, csv, "train", patch=8)[0]
    assert tuple(s["image"].shape) == (4, 8, 8, 8) and str(s["image"].dtype) == "torch.float32"
    assert tuple(s["seg"].shape) == (8, 8, 8) and str(s["seg"].dtype) == "torch.int64"
    assert tuple(s["start"].shape) == (3,)


def test_patch_matches_cache_at_start(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    ds = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=0.5, seed=0)
    for i in range(20):
        s = ds[i % len(ds)]
        z, y, x = s["start"].tolist()
        img = np.load(tmp_path / f"{s['case_id']}_image.npy")
        seg = np.load(tmp_path / f"{s['case_id']}_seg.npy")
        assert np.array_equal(s["image"].numpy(), img[:, z:z + 8, y:y + 8, x:x + 8])
        assert np.array_equal(s["seg"].numpy(), seg[z:z + 8, y:y + 8, x:x + 8].astype(np.int64))


def test_fg_prob_one_always_contains_tumour(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    ds = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=1.0, seed=0)
    for i in range(40):
        s = ds[i % len(ds)]
        assert s["forced_fg"] and bool((s["seg"] > 0).any())


def test_fg_prob_zero_starts_in_range_and_can_be_empty(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    ds = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=0.0, seed=0, patches_per_case=30)
    empties = 0
    for i in range(len(ds)):
        s = ds[i]
        shape = np.load(tmp_path / f"{s['case_id']}_seg.npy").shape
        for st, n in zip(s["start"].tolist(), shape):
            assert 0 <= st <= n - 8
        empties += int(not bool((s["seg"] > 0).any()))
    assert empties > 0


def test_small_volume_is_padded_and_content_preserved(tmp_path):
    csv = make_processed(tmp_path, {"S": ("train", (10, 12, 14), (4, 5, 6))})
    s = PatchDataset(tmp_path, csv, "train", patch=16, fg_prob=1.0)[0]
    img = np.load(tmp_path / "S_image.npy")
    x = s["image"].numpy()
    assert x.shape == (4, 16, 16, 16)
    assert np.array_equal(x[:, 3:13, 2:14, 1:15], img)               # centred: (16-10)//2, (16-12)//2, (16-14)//2
    assert float(np.abs(x).sum()) == pytest.approx(float(np.abs(img).sum()), rel=1e-5)   # padding adds only zeros
    assert int((s["seg"] == 3).sum()) == 8
    assert s["start"].tolist() == [0, 0, 0]


def test_same_seed_same_patches_different_seed_differs(tmp_path):
    csv = make_processed(tmp_path, SPECS)

    def starts(seed):
        ds = PatchDataset(tmp_path, csv, "train", patch=8, seed=seed)
        return [ds[i % len(ds)]["start"].tolist() for i in range(10)]

    assert starts(3) == starts(3)
    assert starts(3) != starts(4)


def test_split_filter_and_length(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    tr = PatchDataset(tmp_path, csv, "train", patch=8, patches_per_case=3)
    assert set(tr.cases) == {"A", "B"} and len(tr) == 6
    assert set(PatchDataset(tmp_path, csv, "val", patch=8).cases) == {"C"}


def test_unknown_split_raises(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    with pytest.raises(ValueError):
        PatchDataset(tmp_path, csv, "test", patch=8)


def test_dataloader_batch_shapes(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    ds = PatchDataset(tmp_path, csv, "train", patch=8)
    b = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert tuple(b["image"].shape) == (2, 4, 8, 8, 8)
    assert tuple(b["seg"].shape) == (2, 8, 8, 8)
    assert tuple(b["start"].shape) == (2, 3)
    assert len(b["case_id"]) == 2


def test_tumour_free_case_with_fg_prob_one_does_not_crash(tmp_path):
    csv = make_processed(tmp_path, {"E": ("train", (20, 20, 20), None)})
    s = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=1.0)[0]
    assert tuple(s["seg"].shape) == (8, 8, 8) and int(s["seg"].sum()) == 0


def test_pad_to_cube_rejects_oversize_and_pads_centred():
    with pytest.raises(ValueError):
        pad_to_cube(np.zeros((2, 9, 4, 4)), 8)
    out = pad_to_cube(np.ones((1, 3, 4, 5), dtype=np.float32), 8)
    assert out.shape == (1, 8, 8, 8) and out.sum() == 60
    assert np.all(out[:, 2:5, 2:6, 1:6] == 1)


def test_ram_cache_gives_identical_patches(tmp_path):
    csv = make_processed(tmp_path, SPECS)
    a = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=0.5, seed=5, patches_per_case=3)
    b = PatchDataset(tmp_path, csv, "train", patch=8, fg_prob=0.5, seed=5, patches_per_case=3, cache=True)
    for i in range(len(a)):
        sa, sb = a[i], b[i]
        assert np.array_equal(sa["image"].numpy(), sb["image"].numpy())
        assert np.array_equal(sa["seg"].numpy(), sb["seg"].numpy())
        assert sa["start"].tolist() == sb["start"].tolist()
