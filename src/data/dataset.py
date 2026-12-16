from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

CANVAS = (208, 176)   # (H, W): multiples of 16, with headroom over the dev maxima (200, 160)


def pad_to_canvas(arr, canvas=CANVAS):
    """arr (..., H, W) -> (..., canvas_H, canvas_W), zero-padded and centred.
    Raises instead of cropping, so tumour can never be cut off silently."""
    h, w = arr.shape[-2:]
    ch, cw = canvas
    if h > ch or w > cw:
        raise ValueError(f"slice {h}x{w} does not fit canvas {ch}x{cw}")
    top, left = (ch - h) // 2, (cw - w) // 2
    pad = [(0, 0)] * (arr.ndim - 2) + [(top, ch - h - top), (left, cw - w - left)]
    return np.pad(arr, pad, mode="constant")


class SliceDataset(Dataset):
    """One item = one axial 2D slice of one preprocessed case.
    Returns a dict: image (4, ch, cw) float32, seg (ch, cw) int64, plus case_id, slice, h, w."""

    def __init__(self, processed_dir, index_csv, split, slices="all", canvas=CANVAS):
        if slices not in ("all", "tumour"):
            raise ValueError("slices must be 'all' or 'tumour'")
        self.dir = Path(processed_dir)
        self.canvas = canvas
        idx = pd.read_csv(index_csv, dtype={"case_id": str, "split": str})
        self.cases = idx.loc[idx["split"] == split, "case_id"].tolist()
        if not self.cases:
            raise ValueError(f"no cases for split '{split}'")
        self.items = []                                   # list of (case_index, slice_index)
        for ci, cid in enumerate(self.cases):
            seg = np.load(self.dir / f"{cid}_seg.npy", mmap_mode="r")      # (D, H, W) uint8
            if slices == "all":
                ks = range(seg.shape[0])
            else:
                ks = np.flatnonzero((seg > 0).any(axis=(1, 2)))
            self.items.extend((ci, int(k)) for k in ks)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ci, k = self.items[i]
        cid = self.cases[ci]
        img = np.load(self.dir / f"{cid}_image.npy", mmap_mode="r")        # (4, D, H, W)
        seg = np.load(self.dir / f"{cid}_seg.npy", mmap_mode="r")          # (D, H, W)
        x = np.array(img[:, k])                                            # (4, H, W) copy
        y = np.array(seg[k])                                               # (H, W)
        h, w = y.shape
        x = pad_to_canvas(x, self.canvas)
        y = pad_to_canvas(y, self.canvas)
        return {"image": torch.from_numpy(x),
                "seg": torch.from_numpy(y.astype(np.int64)),
                "case_id": cid, "slice": k, "h": h, "w": w}
