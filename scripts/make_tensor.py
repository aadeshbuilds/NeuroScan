from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))          # lets "from src..." work when run as a script

import numpy as np
import torch
from src.data.loading import find_case_dir, load_case, MODALITIES

CASE = "BraTS-GLI-00000-000"
case_dir = find_case_dir(ROOT / "data" / "sample", CASE)

raw, _ = load_case(case_dir, normalize=False)
image, seg = load_case(case_dir)
print("image (numpy):", image.shape, image.dtype)
print("seg   (numpy):", seg.shape, seg.dtype, "| labels:", np.unique(seg))

for c, m in enumerate(MODALITIES):
    b = raw[c] > 0
    print(f"{m}: raw brain mean/std = {raw[c][b].mean():.1f}/{raw[c][b].std():.1f}"
          f" | normalized = {image[c][b].mean():.3f}/{image[c][b].std():.3f}"
          f" | background still 0: {bool((image[c][~b] == 0).all())}")

x = torch.from_numpy(image)            # shares memory with the numpy array, no copy
y = torch.from_numpy(seg)
print("x:", tuple(x.shape), x.dtype, "| y:", tuple(y.shape), y.dtype)
print("batched x:", tuple(x.unsqueeze(0).shape))
print("one patient tensor (MB):", round(x.element_size() * x.nelement() / 1e6, 1))
