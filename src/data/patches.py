from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def pad_to_cube(arr, patch):
    """arr (..., d, h, w), every spatial size <= patch -> (..., patch, patch, patch), zero-padded and centred."""
    sizes = arr.shape[-3:]
    if any(s > patch for s in sizes):
        raise ValueError(f"array {tuple(sizes)} is larger than patch {patch}")
    pad = [(0, 0)] * (arr.ndim - 3)
    for s in sizes:
        before = (patch - s) // 2
        pad.append((before, patch - s - before))
    return np.pad(arr, pad, mode="constant")


class PatchDataset(Dataset):
    """Random 3D patches from the cached volumes.
    Item: image (4, P, P, P) float32, seg (P, P, P) int64, case_id, start (z0, y0, x0), forced_fg.
    A fraction fg_prob of the patches is centred on a random tumour voxel; the rest are placed uniformly.
    Index i maps to case i % n_cases, the patch location comes from a seeded RNG.
    cache=True loads every volume of the split into RAM once (patches are then cut from memory)."""

    def __init__(self, processed_dir, index_csv, split, patch=96, fg_prob=0.5, patches_per_case=1, seed=0,
                 cache=False, flip=False):
        if patch <= 0 or patches_per_case <= 0:
            raise ValueError("patch and patches_per_case must be positive")
        if not 0.0 <= fg_prob <= 1.0:
            raise ValueError("fg_prob must be in [0, 1]")
        self.dir = Path(processed_dir)
        self.patch = patch
        self.fg_prob = fg_prob
        self.patches_per_case = patches_per_case
        idx = pd.read_csv(index_csv, dtype={"case_id": str, "split": str})
        self.cases = idx.loc[idx["split"] == split, "case_id"].tolist()
        if not self.cases:
            raise ValueError(f"no cases for split '{split}'")
        self.rng = np.random.default_rng(seed)
        self.flip = flip
        self.flip_rng = np.random.default_rng([seed, 1])   # separate: patch locations stay unchanged
        self._cache = None
        if cache:
            self._cache = {cid: (np.load(self.dir / f"{cid}_image.npy"), np.load(self.dir / f"{cid}_seg.npy"))
                           for cid in self.cases}

    def __len__(self):
        return len(self.cases) * self.patches_per_case

    def _start(self, shape, seg, force_fg):
        P = self.patch
        centre = None
        if force_fg:
            coords = np.argwhere(seg > 0)
            if len(coords):
                centre = coords[self.rng.integers(len(coords))]
        start = []
        for ax, n in enumerate(shape):
            if n <= P:
                start.append(0)                                   # whole axis used, padded afterwards
            elif centre is None:
                start.append(int(self.rng.integers(0, n - P + 1)))
            else:
                start.append(int(min(max(int(centre[ax]) - P // 2, 0), n - P)))   # clipped, still contains the centre
        return start

    def __getitem__(self, i):
        cid = self.cases[i % len(self.cases)]
        if self._cache is not None:
            img, seg = self._cache[cid]
        else:
            seg = np.load(self.dir / f"{cid}_seg.npy")                       # (D, H, W) uint8, small
            img = np.load(self.dir / f"{cid}_image.npy", mmap_mode="r")      # (4, D, H, W), read only the patch
        force_fg = bool(self.rng.random() < self.fg_prob)
        start = self._start(seg.shape, seg, force_fg)
        sl = tuple(slice(s, min(s + self.patch, n)) for s, n in zip(start, seg.shape))
        x = pad_to_cube(np.array(img[(slice(None),) + sl]), self.patch)
        y = pad_to_cube(seg[sl], self.patch)
        if self.flip:
            axes = [ax for ax in range(3) if self.flip_rng.random() < 0.5]
            if axes:                                   # image has a leading channel axis
                x = np.flip(x, [ax + 1 for ax in axes])
                y = np.ascontiguousarray(np.flip(y, axes))
        return {"image": torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                "seg": torch.from_numpy(y.astype(np.int64)),
                "case_id": cid,
                "start": torch.tensor(start, dtype=torch.int64),
                "forced_fg": force_fg}
