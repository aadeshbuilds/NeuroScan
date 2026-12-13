import numpy as np
import nibabel as nib
import pytest
from src.data.loading import MODALITIES
from src.data.preprocessing import brain_bbox, preprocess_case


def test_bbox_tight():
    raw = np.zeros((2, 10, 12, 14), dtype=np.float32)
    raw[0, 2:5, 3:9, 4:6] = 1
    assert brain_bbox(raw) == (slice(2, 5), slice(3, 9), slice(4, 6))


def test_bbox_margin_is_clipped_to_volume():
    raw = np.zeros((2, 10, 12, 14), dtype=np.float32)
    raw[0, 0:2, 0:2, 12:14] = 1
    assert brain_bbox(raw, margin=3) == (slice(0, 5), slice(0, 5), slice(9, 14))


def test_bbox_covers_any_modality():
    raw = np.zeros((2, 10, 12, 14), dtype=np.float32)
    raw[0, 1:2, 1:2, 1:2] = 1
    raw[1, 6:8, 7:9, 9:11] = 1
    assert brain_bbox(raw) == (slice(1, 8), slice(1, 9), slice(1, 11))


def test_bbox_empty_raises():
    with pytest.raises(ValueError):
        brain_bbox(np.zeros((2, 4, 4, 4), dtype=np.float32))


def make_case(tmp_path, cid="BraTS-GLI-99999-000", shape=(12, 14, 10)):
    d = tmp_path / cid
    d.mkdir()
    rng = np.random.default_rng(0)
    brain = np.zeros(shape, dtype=np.float32)
    brain[3:9, 2:11, 2:8] = 1                          # file order (x, y, z)
    for m in MODALITIES:
        vol = brain * rng.uniform(100, 500, size=shape).astype(np.float32)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), d / f"{cid}-{m}.nii.gz")
    seg = np.zeros(shape, dtype=np.int16)
    seg[4:6, 4:7, 3:5] = 1
    seg[5:7, 5:8, 4:6] = 3
    nib.save(nib.Nifti1Image(seg, np.eye(4)), d / f"{cid}-seg.nii.gz")
    return d, seg, cid


def test_preprocess_shapes_dtypes_and_label_counts(tmp_path):
    d, seg, cid = make_case(tmp_path)
    out = tmp_path / "out"
    info = preprocess_case(d, out, margin=1)
    image = np.load(out / f"{cid}_image.npy")
    segc = np.load(out / f"{cid}_seg.npy")
    assert image.shape == (4, 8, 11, 8) and image.dtype == np.float32
    assert segc.shape == (8, 11, 8) and segc.dtype == np.uint8
    for k in (1, 2, 3):
        assert int((segc == k).sum()) == int((seg == k).sum())
    assert (info["d0"], info["d1"]) == (1, 9)


def test_preprocess_background_zero_and_brain_normalized(tmp_path):
    d, _, cid = make_case(tmp_path)
    out = tmp_path / "out"
    preprocess_case(d, out, margin=1)
    image = np.load(out / f"{cid}_image.npy")
    assert (image[:, 0] == 0).all()                    # first slice is margin, no brain
    for c in range(4):
        nz = image[c][image[c] != 0]
        assert abs(nz.mean()) < 1e-3 and abs(nz.std() - 1) < 1e-2
