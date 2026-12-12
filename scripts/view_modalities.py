from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")                      # draw to a file, no window needed
import matplotlib.pyplot as plt

CASE = "BraTS-GLI-00000-000"
case_dir = next(Path("data/sample").rglob(CASE))
MODS = [("t1n", "T1"), ("t1c", "T1ce"), ("t2w", "T2"), ("t2f", "FLAIR")]

def load(suffix):
    return nib.load(case_dir / f"{CASE}-{suffix}.nii.gz").get_fdata(dtype=np.float32)

vols = {s: load(s) for s, _ in MODS}       # each (240, 240, 155)
seg = np.rint(load("seg")).astype(np.int16)
print("seg labels present:", np.unique(seg))

# pick the axial slice with the most tumour voxels
tumour_per_slice = (seg > 0).sum(axis=(0, 1))          # shape (155,)
k = int(tumour_per_slice.argmax())
print("slice:", k, "| tumour voxels in it:", int(tumour_per_slice[k]))

fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, (s, name) in zip(axes, MODS):
    sl = vols[s][:, :, k].T                            # (240, 240), rearranged for display
    brain = vols[s][vols[s] > 0]
    lo, hi = np.percentile(brain, [1, 99])
    ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi, origin="upper")
    ax.set_title(f"{name} ({s})")
    ax.axis("off")
fig.suptitle(f"{CASE} | axial slice {k}")

Path("reports/figures").mkdir(parents=True, exist_ok=True)
out = "reports/figures/explorer_4modalities.png"
fig.savefig(out, dpi=120, bbox_inches="tight")
print("saved:", out)