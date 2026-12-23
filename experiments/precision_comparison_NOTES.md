# fp16 autocast vs fp32 (3D U-Net, Kaggle T4)

Purpose: decide whether the cloud sweeps may use fp16 autocast. An engineering decision, not a headline result.

## Setup (identical for all runs)
- UNet3D base 16, depth 4, instance norm, 5,647,732 parameters; DiceCE loss 1:1; Adam lr 1e-3; batch 2
- 96^3 patches, fg_prob 0.5, 4 patches per case; seed 42; training volumes cached in RAM; 2,000 steps
- Data: BraTS 2023 GLI dev subset, 120 train / 30 validation patients (scan -000), the same patients as the 2D baseline
- Validation: sliding window 96 / stride 48 in fp32, per-patient Dice, mean over the 30 validation patients, every 500 steps
- Hardware: Kaggle, 1 of 2 Tesla T4 GPUs, torch 2.11.0+cu130; code commit 70c94cf

## Validation mean Dice (train loss in brackets)
| step | fp16 | fp32 interrupted | fp32 run A | fp32 run B |
|---|---|---|---|---|
| 500 | 0.671 (0.9917) | 0.730 (0.9942) | 0.744 (0.9930) | 0.723 (0.9958) |
| 1000 | 0.780 (0.4277) | 0.779 (0.4364) | 0.758 (0.4188) | 0.769 (0.4380) |
| 1500 | 0.784 (0.3509) | not reached | 0.793 (0.3479) | 0.764 (0.3553) |
| 2000 | 0.793 (0.3182) | not reached | 0.799 (0.3266) | 0.808 (0.3328) |

Step 2000 per region (WT / TC / ET): fp16 0.851 / 0.783 / 0.744; fp32 A 0.864 / 0.794 / 0.739; fp32 B 0.873 / 0.805 / 0.746.

## Speed
- fp16: 0.20-0.21 s/step, 11.83 min for the run. fp32: 0.85-0.89 s/step, 34.36 min (A) and 33.0 min (B).
- One validation pass over 30 patients takes 66-78 s.

## Decision rule (set before the runs)
Use fp16 if the step-2000 validation mean is within 0.02 of fp32 and the losses are finite.
Result: gap to run A -0.006, to run B -0.015, losses finite. fp16 is approved for the sweeps.

## Observations
- Three fp32 attempts with the same seed and settings differ by about 0.02 (steps 500 and 1000) and 0.029 (step 1500) in validation mean Dice: this is GPU non-determinism alone. Differences below about 0.03 between single runs are not meaningful.
- fp16 started slower (0.671 at step 500 against 0.723-0.744) and matched from step 1000 on; cause not investigated.
- At step 2000 fp16 is slightly below both fp32 runs on WT and TC (0.013-0.022) and level on ET; this is within the noise above.

## Limitations
- One seed, 2,000 steps (training loss still falling), 30 validation patients.
- The effect of fp16 after full training is not tested. Plan: repeat the headline full baseline once in fp32.
- The fp16 run files were lost with its Kaggle session; its numbers are transcribed from the console output. The first fp32 attempt was interrupted.
