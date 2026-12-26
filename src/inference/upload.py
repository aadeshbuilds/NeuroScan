"""Prepare four uploaded NIfTI scans the same way as the training data."""
import nibabel as nib
import numpy as np

from src.data.loading import to_dhw, zscore_brain
from src.data.preprocessing import brain_bbox


def prepare(paths):
    """paths in order t1n, t1c, t2w, t2f -> (image (4, D, H, W) float32, list of warnings)."""
    scans = [nib.load(p) for p in paths]
    if any(s.ndim != 3 or s.shape != scans[0].shape for s in scans):
        raise ValueError("all four scans must be 3D and have the same shape")
    if any(not np.allclose(s.affine, scans[0].affine, atol=1e-3) for s in scans):
        raise ValueError("the scans are not aligned with each other (affines differ)")
    raw = np.stack([to_dhw(s.get_fdata(dtype=np.float32)) for s in scans])
    warnings = []
    if not np.allclose(scans[0].header.get_zooms()[:3], 1.0, atol=0.05):
        warnings.append("Voxels are not 1 mm, unlike the training data.")
    if nib.aff2axcodes(scans[0].affine) != ("L", "P", "S"):
        warnings.append("Orientation differs from the training data (expected LPS).")
    if (raw == 0).mean() < 0.3:
        warnings.append("Little zero background: the scan may not be skull-stripped.")
    box = brain_bbox(raw, margin=4)
    image = np.stack([zscore_brain(channel) for channel in raw])
    return image[(slice(None),) + tuple(box)].astype(np.float32), warnings
