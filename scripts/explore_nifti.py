from pathlib import Path
import nibabel as nib
import numpy as np

CASE = "BraTS-GLI-00000-000"
case_dir = next(Path("data/sample").rglob(CASE))      # find the case folder
path = case_dir / f"{CASE}-t1n.nii.gz"                # pick the file by suffix
print("file:", path)

img = nib.load(path)                                  # reads the header only, lazy
print("type:", type(img).__name__)
print("shape:", img.shape)
print("stored dtype:", img.get_data_dtype())
print("voxel size (mm):", img.header.get_zooms())
print("orientation:", nib.aff2axcodes(img.affine))
print("affine:\n", np.round(img.affine, 2))

data = img.get_fdata(dtype=np.float32)                # now actually loads the voxels
print("array dtype:", data.dtype, "| shape:", data.shape)
print("min / max:", data.min(), data.max())
print("mean (all voxels):", data.mean())
print("fraction of voxels == 0:", (data == 0).mean())
print("memory (MB):", data.nbytes / 1e6)
