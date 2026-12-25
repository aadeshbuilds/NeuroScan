# Test-time modality dropout (val, 30 patients, 3 Dice+CE seeds)

One channel set to zero at inference; no retraining. Numbers in
reports/modality_dropout_eval.csv.

- No t1c: ET 0.766 -> 0.049, TC 0.831 -> 0.272.
- No FLAIR (t2f): WT 0.879 -> 0.285.
- No t2w: small drop (0.02-0.03).
- No t1n: moderate drop, varies a lot between seeds.

Measures reliance of these trained models, not what a model trained
without that scan could reach. Zeroing is a crude stand-in for a
missing scan. Test set untouched.
