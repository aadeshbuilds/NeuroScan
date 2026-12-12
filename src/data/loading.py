from pathlib import Path
import numpy as np
import nibabel as nib

MODALITIES = ("t1n", "t1c", "t2w", "t2f")   # fixed channel order, matched by file suffix


def find_case_dir(root, case_id):
    """Find the folder named case_id anywhere under root."""
    return next(Path(root).rglob(case_id))


def _load_nifti(path):
    return nib.load(path).get_fdata(dtype=np.float32)


def to_dhw(vol):
    """File order (x, y, z) -> (D, H, W) = (z, y, x)."""
    return np.transpose(vol, (2, 1, 0))


def zscore_brain(vol):
    """Z-score using brain voxels (> 0) only. Background stays exactly 0."""
    out = np.zeros_like(vol)
    mask = vol > 0
    vals = vol[mask]
    if vals.size == 0:
        return out
    std = max(float(vals.std()), 1e-6)
    out[mask] = (vals - vals.mean()) / std
    return out


def load_case(case_dir, normalize=True):
    """Return image (4, D, H, W) float32 and seg (D, H, W) int64."""
    case_dir = Path(case_dir)
    case_id = case_dir.name
    channels = []
    for m in MODALITIES:
        vol = to_dhw(_load_nifti(case_dir / f"{case_id}-{m}.nii.gz"))
        channels.append(zscore_brain(vol) if normalize else vol)
    image = np.stack(channels, axis=0)
    seg = to_dhw(np.rint(_load_nifti(case_dir / f"{case_id}-seg.nii.gz")).astype(np.int64))
    assert set(np.unique(seg)) <= {0, 1, 2, 3}, "unexpected label value"
    return image, seg
