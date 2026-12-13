from pathlib import Path
import numpy as np
from src.data.loading import load_case, zscore_brain


def brain_bbox(raw, margin=0):
    """raw: (C, D, H, W). Slices (D, H, W) covering every voxel where ANY modality > 0,
    padded by `margin` voxels and clipped to the volume."""
    mask = (raw > 0).any(axis=0)                       # (D, H, W) bool
    if not mask.any():
        raise ValueError("empty brain mask")
    box = []
    for ax in range(3):
        other = tuple(a for a in range(3) if a != ax)
        idx = np.where(mask.any(axis=other))[0]        # indices along this axis containing brain
        lo = max(int(idx[0]) - margin, 0)
        hi = min(int(idx[-1]) + 1 + margin, mask.shape[ax])
        box.append(slice(lo, hi))
    return tuple(box)


def preprocess_case(case_dir, out_dir, margin=4):
    """Normalize, crop to brain, save <case>_image.npy (4,D',H',W') float32 and
    <case>_seg.npy (D',H',W') uint8. Returns a dict with the crop box and shapes."""
    case_dir, out_dir = Path(case_dir), Path(out_dir)
    cid = case_dir.name
    raw, seg = load_case(case_dir, normalize=False)    # (4,D,H,W) float32, (D,H,W) int64
    box = brain_bbox(raw, margin)
    image = np.stack([zscore_brain(c) for c in raw], axis=0)[(slice(None),) + box]
    seg_c = seg[box]
    for k in (1, 2, 3):                                # never lose tumour voxels
        if int((seg == k).sum()) != int((seg_c == k).sum()):
            raise RuntimeError(f"{cid}: crop removed voxels of label {k}")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{cid}_image.npy", image.astype(np.float32))
    np.save(out_dir / f"{cid}_seg.npy", seg_c.astype(np.uint8))
    return {"case_id": cid,
            "d0": box[0].start, "d1": box[0].stop,
            "h0": box[1].start, "h1": box[1].stop,
            "w0": box[2].start, "w1": box[2].stop,
            "shape_D": image.shape[1], "shape_H": image.shape[2], "shape_W": image.shape[3],
            "orig_D": seg.shape[0], "orig_H": seg.shape[1], "orig_W": seg.shape[2]}
