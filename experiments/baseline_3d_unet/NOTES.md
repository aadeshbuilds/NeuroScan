# 3D baseline: error analysis (val, seed 42, step 9000)

Visual read of one max-disagreement slice per case. Hypotheses, not
verified, and not reviewed by a radiologist.

- 00493 (WT 0.243): bright periventricular white matter predicted as
  edema where truth has no label on that slice. Also misses 63% of true WT.
- 01490 (TC 0.296): large cystic core mostly not predicted; rim only.
- 01511 (TC 0.559): part of core predicted as edema; false ET (1651 voxels).
- 01494 (TC 0.747): edema predicted as core; false ET (1381 voxels).

No post-processing threshold applied: choosing one from these cases
would be tuning on val.
