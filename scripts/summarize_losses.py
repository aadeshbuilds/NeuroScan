from pathlib import Path
import csv
import pandas as pd

cols = ["dice_WT", "dice_TC", "dice_ET"]
path = Path("reports/results.csv")
rows = []
for loss in ("dicece", "ce", "dice"):
    for seed in (42, 43, 44):
        name = f"loss_{loss}_seed{seed}"
        if (loss, seed) == ("dicece", 42):
            name = "baseline_3d_unet"
        d = Path("experiments") / name
        p = pd.read_csv(d / "best_val_per_patient.csv")
        log = pd.read_csv(d / "log.csv")
        step = int(log.loc[log.val_dice_mean.idxmax(), "step"])
        rows.append({"loss": loss, "best": p[cols].mean().mean(),
                     "last": log.val_dice_mean.iloc[-1], **p[cols].mean()})
        if name + "," not in path.read_text():
            with path.open("a", newline="") as f:
                csv.writer(f, lineterminator="\n").writerow(
                    [name, "UNet3D base16 fp16", 120, 30, f"step{step}",
                     *p[cols].mean().round(3), *p[cols].median().round(3),
                     round((log.train_s + log.val_s).sum() / 60, 1),
                     f"loss comparison: {loss} seed {seed}"])

t = pd.DataFrame(rows).groupby("loss").mean().round(3).to_string()
print(t)
Path("experiments/loss_comparison_NOTES.md").write_text(
    "# Loss comparison (3 seeds each, 10,000 steps, 30 val patients)\n\n"
    "Dice+CE seed 42 is baseline_3d_unet.\n\n```\n" + t + "\n```\n\n"
    "No clear winner: gaps are smaller than the spread between seeds. "
    "Dice+CE stays the default. Test set untouched.\n")
