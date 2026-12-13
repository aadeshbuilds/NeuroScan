import numpy as np

REGIONS = ("WT", "TC", "ET")


def region_masks(labels):
    """Integer label map (values 0..3, any shape) -> dict of boolean masks, same shape."""
    labels = np.asarray(labels)
    return {
        "WT": np.isin(labels, (1, 2, 3)),   # whole tumour
        "TC": np.isin(labels, (1, 3)),      # tumour core
        "ET": labels == 3,                  # enhancing tumour
    }


def dice_binary(pred, target):
    """Dice of two BOOLEAN masks of equal shape.
    Empty-region rule: both empty -> 1.0; exactly one empty -> 0.0."""
    pred, target = np.asarray(pred), np.asarray(target)
    if pred.dtype != bool or target.dtype != bool:
        raise TypeError("dice_binary expects boolean masks (use region_masks for label maps)")
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    n_pred = int(np.count_nonzero(pred))
    n_true = int(np.count_nonzero(target))
    if n_pred == 0 and n_true == 0:
        return 1.0
    if n_pred == 0 or n_true == 0:
        return 0.0
    inter = int(np.count_nonzero(pred & target))
    return 2.0 * inter / (n_pred + n_true)


def case_metrics(pred_labels, true_labels):
    """Per-region Dice for one case, plus flags marking regions that are empty in the truth."""
    p, t = region_masks(pred_labels), region_masks(true_labels)
    out = {}
    for r in REGIONS:
        out[f"dice_{r}"] = dice_binary(p[r], t[r])
        out[f"gt_empty_{r}"] = not bool(t[r].any())
    return out
