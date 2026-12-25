# MC Dropout (dropout_seed42, T=10, 30 val patients)

Per-patient numbers in reports/mc_dropout_val.csv.

- Mean Dice 0.832.
- Entropy on wrong voxels 0.448 vs right voxels 0.144 (inside the union
  of true and predicted tumour). Error AUROC 0.806.
- Patient uncertainty vs Dice: rank correlation -0.83.
- Failure: 01490 is confidently wrong (AUROC 0.28); 01523 is at chance.

One seed, val only. Not yet compared with plain softmax entropy.
