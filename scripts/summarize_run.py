from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.evaluation.evaluate import summarize

name = sys.argv[1] if len(sys.argv) > 1 else "baseline_2d_unet"
run = ROOT / "experiments" / name
log = pd.read_csv(run / "log.csv")
info = json.loads((run / "run_info.json").read_text())
df = pd.read_csv(run / "best_val_per_patient.csv", dtype={"case_id": str})
be = info["best_epoch"]
print(f"run: {name} | selected epoch {be} | {len(df)} validation patients | {info['total_minutes']} min")

print("\nper-patient summary at the selected epoch:")
print(summarize(df).round(3).to_string(index=False))

print("\nper-patient distribution (Dice):")
rng = np.random.default_rng(0)
for r in ("WT", "TC", "ET"):
    v = df[f"dice_{r}"].to_numpy()
    q = np.percentile(v, [10, 25, 50, 75, 90])
    boots = rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    print(f"  {r}: p10 {q[0]:.3f} p25 {q[1]:.3f} median {q[2]:.3f} p75 {q[3]:.3f} p90 {q[4]:.3f}"
          f" | below 0.5: {int((v < 0.5).sum())} | below 0.7: {int((v < 0.7).sum())}"
          f" | mean {v.mean():.3f}, rough 95% bootstrap interval [{lo:.3f}, {hi:.3f}]")

print("\n5 worst WT patients:")
print(df.sort_values("dice_WT").head(5)[["case_id", "dice_WT", "dice_TC", "dice_ET", "gt_empty_ET"]]
      .round(3).to_string(index=False))

m = log["val_dice_mean"]
late = log[log["epoch"] >= be]
print(f"\nvalidation mean Dice: epoch {be} = {m[log['epoch'] == be].iloc[0]:.3f} | "
      f"epochs {be}-{int(log['epoch'].max())}: min {late['val_dice_mean'].min():.3f}, "
      f"max {late['val_dice_mean'].max():.3f}, std {late['val_dice_mean'].std():.3f}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(log["epoch"], log["train_loss"], marker="o")
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("train loss (DiceCE)"); ax[0].set_title("training loss")
for col, lab in [("val_dice_WT", "WT"), ("val_dice_TC", "TC"), ("val_dice_ET", "ET"), ("val_dice_mean", "mean")]:
    ax[1].plot(log["epoch"], log[col], marker="o", label=lab)
ax[1].axvline(be, color="gray", linestyle="--", label="selected epoch")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val Dice (mean of 30 patients)")
ax[1].set_title("validation")
ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=5, fontsize=8)
fig.suptitle(name); fig.tight_layout()
f1 = ROOT / "reports" / "figures" / f"{name}_curves.png"
fig.savefig(f1, dpi=110, bbox_inches="tight")

fig, ax = plt.subplots(figsize=(6, 4))
for i, r in enumerate(("WT", "TC", "ET")):
    v = df[f"dice_{r}"].to_numpy()
    ax.scatter(i + rng.normal(0, 0.05, len(v)), v, alpha=0.7)
    ax.hlines(np.median(v), i - 0.25, i + 0.25, color="black")
ax.set_xticks(range(3)); ax.set_xticklabels(["WT", "TC", "ET"]); ax.set_ylim(-0.02, 1.02)
ax.set_ylabel("Dice per patient")
ax.set_title(f"{name}: epoch {be} checkpoint, {len(df)} val patients (line = median)", fontsize=9)
fig.tight_layout()
f2 = ROOT / "reports" / "figures" / f"{name}_per_patient.png"
fig.savefig(f2, dpi=110)
print("\nsaved:", f1.relative_to(ROOT), "and", f2.relative_to(ROOT))
