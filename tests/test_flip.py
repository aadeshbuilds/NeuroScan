from itertools import combinations
import numpy as np
from src.data.patches import PatchDataset
from tests.test_patches import SPECS, make_processed

SUBSETS = [c for r in range(4) for c in combinations(range(3), r)]


def test_flip_moves_image_and_seg_together(tmp_path):
    idx = make_processed(tmp_path, SPECS)
    kw = dict(patch=16, patches_per_case=8, seed=0)
    plain = PatchDataset(tmp_path, idx, "train", **kw)
    flipped = PatchDataset(tmp_path, idx, "train", flip=True, **kw)
    seen = set()
    for i in range(len(plain)):
        a, b = plain[i], flipped[i]
        assert a["start"].tolist() == b["start"].tolist()
        img, seg = a["image"].numpy(), a["seg"].numpy()
        axes = next(s for s in SUBSETS
                    if np.array_equal(np.flip(img, [x + 1 for x in s]), b["image"].numpy()))
        assert np.array_equal(np.flip(seg, s if (s := axes) else ()), b["seg"].numpy())
        seen.add(axes)
    assert len(seen) > 1
