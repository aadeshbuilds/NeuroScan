# 3D feasibility probe on MacBook Air M4 (MPS), torch 2.15.0

Model: UNet3D, depth 4, instance norm, DiceCE loss, Adam. Synthetic random inputs; median of 3 timed steps after 1 warm-up.
Script: scripts/probe_3d.py

## CPU vs MPS parity (base 4, input (2, 4, 32, 32, 32), train mode)
- instance norm: loss 2.227865 vs 2.227865, worst relative gradient difference 7.26e-06
- batch norm:    loss 2.227913 vs 2.227914, worst relative gradient difference 1.16e-02 (cause not investigated)
- decision: 3D models use instance norm

## One training step
| base | patch | batch | params | step (s) | per patch (s) | held after forward (GB) | after step (GB) | driver reserved (GB) |
|---|---|---|---|---|---|---|---|---|
| 8 | 64^3 | 1 | 1,413,180 | 0.21 | 0.21 | 0.15 | 0.03 | 1.24 |
| 16 | 64^3 | 1 | 5,647,732 | 0.27 | 0.27 | 0.32 | 0.10 | 1.21 |
| 16 | 96^3 | 1 | 5,647,732 | 0.92 | 0.92 | 0.91 | 0.11 | 2.40 |
| 16 | 96^3 | 2 | 5,647,732 | 1.87 | 0.94 | 1.76 | 0.13 | 3.56 |
| 16 | 128^3 | 1 | 5,647,732 | 2.14 | 2.14 | 2.07 | 0.14 | 3.61 |

## Reading
- Step time is about 1.0 microsecond per voxel (0.27 s / 64^3, 0.92 s / 96^3, 2.14 s / 128^3).
- "Held after forward" is a lower bound on peak memory (backward needs more); "driver reserved" is reserved, not used.
- Projection, not measurement: 10,000 steps at 96^3 batch 1 is about 2.6 h; batch 2 about 5.2 h. The 2D baseline slowed about 25% as the laptop heated, so sustained runs may be slower.
- About 13 3D runs are planned (4 loss comparisons, 8 ablation runs, 1 uncertainty run): too long to run all on this laptop.

## Decision
Develop and debug 3D locally (96^3, batch 1; 64^3 for fast checks). Run the experiment sweeps on a cloud GPU (Kaggle/Colab). Cloud speed not measured yet.
