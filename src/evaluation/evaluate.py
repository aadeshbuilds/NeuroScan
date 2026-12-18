from pathlib import Path
import numpy as np
import pandas as pd
import torch
from src.data.dataset import CANVAS, pad_to_canvas
from src.evaluation.metrics import case_metrics


def unpad_from_canvas(arr, h, w, canvas=CANVAS):
    """Inverse of pad_to_canvas for an (..., canvas_H, canvas_W) array: cut the (h, w) centre out."""
    ch, cw = canvas
    top, left = (ch - h) // 2, (cw - w) // 2
    return arr[..., top:top + h, left:left + w]


@torch.no_grad()
def predict_volume(model, image, device, canvas=CANVAS, batch_size=16):
    """image: (C, D, H, W) float32 array (a memmap is fine). Returns labels (D, H, W) uint8."""
    model.eval()
    C, D, H, W = image.shape
    out = np.zeros((D, H, W), dtype=np.uint8)
    for k0 in range(0, D, batch_size):
        k1 = min(k0 + batch_size, D)
        chunk = np.array(image[:, k0:k1])                  # (C, n, H, W) copied into RAM
        chunk = np.transpose(chunk, (1, 0, 2, 3))          # (n, C, H, W)
        chunk = pad_to_canvas(chunk, canvas)               # (n, C, ch, cw)
        x = torch.from_numpy(np.ascontiguousarray(chunk)).to(device)
        pred = model(x).argmax(dim=1).cpu().numpy()        # (n, ch, cw)
        out[k0:k1] = unpad_from_canvas(pred, H, W, canvas)
    return out


def evaluate_split(model, processed_dir, index_csv, split, device,
                   batch_size=16, canvas=CANVAS, limit=None, predict_fn=None):
    """One row per case: dice_WT/TC/ET plus gt_empty_* flags."""
    processed_dir = Path(processed_dir)
    idx = pd.read_csv(index_csv, dtype={"case_id": str, "split": str})
    cases = idx.loc[idx["split"] == split, "case_id"].tolist()
    if not cases:
        raise ValueError(f"no cases for split '{split}'")
    if limit:
        cases = cases[:limit]
    rows = []
    for cid in cases:
        image = np.load(processed_dir / f"{cid}_image.npy", mmap_mode="r")
        seg = np.load(processed_dir / f"{cid}_seg.npy")
        if predict_fn is None:
            pred = predict_volume(model, image, device, canvas, batch_size)
        else:
            pred = predict_fn(model, image, device)
        if pred.shape != seg.shape:
            raise ValueError(f"{cid}: predicted {pred.shape} but truth is {seg.shape}")
        m = case_metrics(pred, seg)
        m["case_id"] = cid
        rows.append(m)
    cols = ["case_id", "dice_WT", "dice_TC", "dice_ET", "gt_empty_WT", "gt_empty_TC", "gt_empty_ET"]
    return pd.DataFrame(rows)[cols]


def summarize(df):
    """Per-region distribution over cases, with and without cases whose truth region is empty."""
    rows = []
    for r in ("WT", "TC", "ET"):
        d = df[f"dice_{r}"]
        empty = df[f"gt_empty_{r}"].astype(bool)
        ne = d[~empty]
        rows.append({"region": r, "n_cases": len(d), "n_gt_empty": int(empty.sum()),
                     "mean_all": d.mean(), "median_all": d.median(),
                     "min_all": d.min(), "max_all": d.max(),
                     "mean_nonempty": ne.mean() if len(ne) else float("nan")})
    return pd.DataFrame(rows)
