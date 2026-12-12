from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
from src.data.loading import MODALITIES, to_dhw, zscore_brain, find_case_dir, load_case

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
CASE = "BraTS-GLI-00000-000"


def test_modality_order_is_fixed():
    assert MODALITIES == ("t1n", "t1c", "t2w", "t2f")


def test_to_dhw_moves_slice_axis_first():
    vol = np.zeros((5, 6, 7), dtype=np.float32)      # (x, y, z)
    assert to_dhw(vol).shape == (7, 6, 5)            # (z, y, x)


def test_to_dhw_keeps_values():
    vol = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)
    out = to_dhw(vol)
    assert out[3, 2, 1] == vol[1, 2, 3]


def test_zscore_uses_brain_only():
    rng = np.random.default_rng(0)
    vol = np.zeros((10, 10, 10), dtype=np.float32)
    vol[2:8, 2:8, 2:8] = rng.uniform(100, 900, size=(6, 6, 6))
    out = zscore_brain(vol)
    brain = vol > 0
    assert abs(out[brain].mean()) < 1e-4
    assert abs(out[brain].std() - 1) < 1e-3
    assert (out[~brain] == 0).all()
    assert out.dtype == np.float32


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample case not extracted")
def test_real_case_shapes_dtypes_and_orientation():
    case_dir = find_case_dir(SAMPLE, CASE)
    image, seg = load_case(case_dir)
    assert image.shape == (4, 155, 240, 240) and image.dtype == np.float32
    assert seg.shape == (155, 240, 240) and seg.dtype == np.int64
    assert set(np.unique(seg)) <= {0, 1, 2, 3}
    raw = nib.load(case_dir / f"{CASE}-t1c.nii.gz").get_fdata(dtype=np.float32)
    raw_img, _ = load_case(case_dir, normalize=False)
    assert np.array_equal(raw_img[1, 74], raw[:, :, 74].T)   # same layout as our viewer
