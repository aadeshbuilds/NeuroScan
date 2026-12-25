# Loss comparison (3 seeds each, 10,000 steps, 30 val patients)

Dice+CE seed 42 is baseline_3d_unet.

```
         best   last  dice_WT  dice_TC  dice_ET
loss                                           
ce      0.832  0.825    0.892    0.846    0.757
dice    0.825  0.820    0.874    0.837    0.763
dicece  0.826  0.823    0.879    0.831    0.766
```

No clear winner: gaps are smaller than the spread between seeds. Dice+CE stays the default. Test set untouched.
