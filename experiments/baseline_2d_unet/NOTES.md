# baseline_2d_unet

## What this is
The first reference run: a plain 2D slice-wise U-Net with no augmentation and no learning-rate schedule.
Later changes (3D model, loss comparison, modality ablation) are compared against it. It is not a final model.

## Setup
- Model: UNet2D, base 16, depth 4, 1,942,772 parameters; input (4, 208, 176) per slice, 4 output classes
- Loss: soft Dice + cross-entropy, weights 1:1. Adam, lr 1e-3, batch 16, 15 epochs, seed 42
- Data: BraTS 2023 adult glioma, pre-treatment. Dev subset, scan -000 only: 120 train patients
  (17,312 axial slices, all slices including tumour-free ones) and 30 validation patients. Test split not used.
- Preprocessing: per-modality z-score over brain voxels, crop to brain bounding box + 4 voxels,
  zero-pad slices to 208 x 176. Channel order [t1n, t1c, t2w, t2f].
- Model selection: epoch with the best mean validation Dice over WT/TC/ET (mean over the 30 patients)
- Hardware: MacBook Air M4, MPS. Total 67.82 min (about 63.1 min training, 4.7 min validation).
  Epoch time rose from 222 s to about 277 s (consistent with thermal throttling; temperature not measured).
  MPS driver-reserved memory about 2.27 GB (reserved, not a peak measurement).
- git commit in run_info.json: 35adc13afc5b... (this run recorded it when the run ended, later runs record it at the start)

## Results: 30 validation patients, Dice per patient, selected epoch 3
| region | mean | median | p10 | p25 | p75 | p90 | min | max | <0.5 | <0.7 | rough 95% bootstrap interval of the mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| WT | 0.867 | 0.937 | 0.738 | 0.870 | 0.956 | 0.966 | 0.100 | 0.979 | 2 | 3 | [0.794, 0.922] |
| TC | 0.822 | 0.923 | 0.615 | 0.744 | 0.947 | 0.964 | 0.155 | 0.982 | 2 | 6 | [0.746, 0.888] |
| ET | 0.761 | 0.895 | 0.409 | 0.689 | 0.938 | 0.950 | 0.000 | 0.966 | 5 | 8 | [0.657, 0.848] |

- ET: 2 of the 30 patients have no enhancing tumour in the ground truth. Mean ET Dice over the other 28 is 0.815.
  Empty-region rule (ours, not verified against the official BraTS rule): both empty = 1.0, exactly one empty = 0.0.
- Mean of the three regions at epoch 3: 0.817. At epoch 15: WT 0.866, TC 0.794, ET 0.750 (mean 0.803).
- Validation mean Dice over epochs 3-15: min 0.795, max 0.817, std 0.008. Train loss 0.654 (epoch 1) -> 0.152 (epoch 15).
- For comparison on the same 30 patients: untrained network WT 0.058 / TC 0.025 / ET 0.011;
  2-epoch smoke run (tumour-only training) WT 0.862 / TC 0.763 / ET 0.738.

## Worst patients (WT Dice): WT / TC / ET
- BraTS-GLI-00493-000: 0.100 / 0.731 / 0.676
- BraTS-GLI-01490-000: 0.440 / 0.155 / 0.567
- BraTS-GLI-01064-000: 0.622 / 0.298 / 0.235
- BraTS-GLI-00705-000: 0.751 / 0.783 / 0.829
- BraTS-GLI-01232-000: 0.798 / 0.822 / 0.790
All five were among the six worst-WT patients of the 2-epoch smoke run.

## Observations
- Validation Dice plateaus from about epoch 3 while training loss keeps falling (early overfitting pattern).
- Medians are much higher than means: most patients score well and a minority fail badly.
- Epoch-to-epoch differences of about 0.02 and the gap to the 2-epoch smoke run are inside the bootstrap interval.
- The selected epoch is the maximum of a noisy curve chosen on the same patients it is scored on, so its score is slightly optimistic.

## Hypotheses, not tested
- Patient 00493: the model finds the core but misses most of the edema (consistent with its Dice values; images not inspected yet).
- Missing 3D context between slices may explain part of the failures (to be tested with the 3D model).

## Not shown
- Any comparison with nnU-Net or published results.
- Performance with more than 120 training patients, with augmentation, or on the test split.

## Limitations
- 120 training patients and 30 validation patients, one scan per patient, single seed, no augmentation.
- 2D slice-wise model without 3D context. Evaluation is done inside the cropped brain box (crop keeps all tumour voxels).
- The empty-region Dice rule is our own convention.

## Reproduce
python scripts/train_2d.py --name baseline_2d_unet     (uses configs/training.yaml)
python scripts/summarize_run.py baseline_2d_unet
