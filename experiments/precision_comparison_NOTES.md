# fp32 vs fp16 (AMP) on Kaggle T4, Dec 22-23, 2026

Setup: 3D U-Net (base 16, instance norm), DiceCE, Adam, seed 42,
96^3 patches, batch 2, RAM cache, 2,000 steps, validation every 500
steps on all 30 dev val patients.

## Val mean Dice by step
| run      | 500   | 1000  | 1500  | 2000  | s/step | total min |
|----------|-------|-------|-------|-------|--------|-----------|
| fp32 A   | 0.744 | 0.758 | 0.793 | 0.799 | 0.89   | 34.36     |
| fp32 B   | 0.723 | 0.769 | 0.764 | 0.808 | 0.85   | 33.0      |
| fp16     | 0.671 | 0.780 | 0.784 | 0.793 | 0.20   | 11.83     |

## Step 2000 by region
| run    | WT    | TC    | ET    |
|--------|-------|-------|-------|
| fp32 A | 0.864 | 0.794 | 0.739 |
| fp32 B | 0.873 | 0.805 | 0.746 |
| fp16   | 0.851 | 0.783 | 0.744 |

## Decision
Rule fixed in advance: use fp16 if step-2000 val mean is within 0.02
of fp32 and the loss stays finite. Gap: 0.006 (A), 0.015 (B). Passed.
fp16 is used for the sweeps.

## Caveats
- fp16 is slightly lower on WT and TC (0.011-0.022), level on ET.
- fp16 started slower (step 500); cause not investigated.
- Identical fp32 attempts (including one interrupted run) differ by
  about 0.02-0.03 per checkpoint. Single-run gaps under ~0.03 are not
  meaningful; loss and ablation comparisons need repeated seeds.
- The headline full baseline gets one fp32 repeat as a check.
