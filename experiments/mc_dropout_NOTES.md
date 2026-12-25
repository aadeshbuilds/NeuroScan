# MC Dropout (dropout_seed42, T=10, 30 val patients)

Per-patient numbers in reports/mc_dropout_val.csv.

- Mean Dice 0.832.
- Entropy on wrong voxels 0.448 vs right voxels 0.144 (inside the union
  of true and predicted tumour). Error AUROC 0.806.
- Patient uncertainty vs Dice: rank correlation -0.83.
- Failure: 01490 is confidently wrong (AUROC 0.28); 01523 is at chance.

## Comparison with one pass, dropout off (same model)

Error AUROC 0.806 (MC) vs 0.806 (single); rank correlation -0.827 vs
-0.824; MC higher on 15/30 patients. Below the +0.02 bar set in advance:
no benefit from MC Dropout here. Use single-pass entropy.

One seed, val only.
