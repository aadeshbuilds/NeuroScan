from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

CASE = "BraTS-GLI-00000-000"
case_dir = next(Path("data/sample").rglob(CASE))

def load(suffix):
    return nib.load(case_dir / f"{CASE}-{suffix}.nii.gz").get_fdata(dtype=np.float32)

t1c, flair = load("t1c"), load("t2f")
seg = np.rint(load("seg")).astype(np.int16)           # (240, 240, 155), values 0..3
assert set(np.unique(seg)) <= {0, 1, 2, 3}, "unexpected label value"

# ---- counts for the whole volume ----
brain_vox = int((t1c > 0).sum())                       # rough brain mask
print("brain voxels (T1ce > 0):", brain_vox)
for lab, name in [(1, "necrotic/non-enh core"), (2, "edema"), (3, "enhancing")]:
    n = int((seg == lab).sum())
    print(f"label {lab} ({name}): {n} voxels = {100*n/brain_vox:.2f}% of brain")

# ---- the evaluation regions, as boolean masks ----
WT = np.isin(seg, [1, 2, 3])   # whole tumour
TC = np.isin(seg, [1, 3])      # tumour core
ET = seg == 3                  # enhancing tumour
for name, m in [("WT", WT), ("TC", TC), ("ET", ET)]:
    print(f"{name}: {int(m.sum())} voxels, mask shape {m.shape}, dtype {m.dtype}")

# ---- plot the slice with the most tumour ----
k = int((seg > 0).sum(axis=(0, 1)).argmax())
def disp(vol):                       # (240,240,155) -> 2D slice shaped for display
    return vol[:, :, k].T

def window(vol):
    lo, hi = np.percentile(vol[vol > 0], [1, 99])
    return lo, hi

cmap = ListedColormap(["tab:blue", "tab:green", "tab:red"])   # labels 1, 2, 3
seg_ov = np.ma.masked_where(disp(seg) == 0, disp(seg))        # hide background

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
lo, hi = window(t1c)
axes[0].imshow(disp(t1c), cmap="gray", vmin=lo, vmax=hi);  axes[0].set_title("T1ce")
axes[1].imshow(disp(t1c), cmap="gray", vmin=lo, vmax=hi)
axes[1].imshow(seg_ov, cmap=cmap, vmin=0.5, vmax=3.5, alpha=0.5, interpolation="nearest")
axes[1].set_title("T1ce + segmentation")
lo, hi = window(flair)
axes[2].imshow(disp(flair), cmap="gray", vmin=lo, vmax=hi)
axes[2].imshow(seg_ov, cmap=cmap, vmin=0.5, vmax=3.5, alpha=0.5, interpolation="nearest")
axes[2].set_title("FLAIR + segmentation")
axes[3].imshow(np.zeros_like(disp(seg)), cmap="gray")
axes[3].imshow(seg_ov, cmap=cmap, vmin=0.5, vmax=3.5, interpolation="nearest")
axes[3].set_title("segmentation only")
for ax in axes: ax.axis("off")
fig.legend(handles=[Patch(color="tab:blue", label="1 core"),
                    Patch(color="tab:green", label="2 edema"),
                    Patch(color="tab:red", label="3 enhancing")],
           loc="lower center", ncol=3)
fig.suptitle(f"{CASE} | axial slice {k}")

out = "reports/figures/explorer_overlay.png"
fig.savefig(out, dpi=120, bbox_inches="tight")
print("slice:", k, "| saved:", out)
