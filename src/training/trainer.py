import random
import numpy as np
import torch
from src.evaluation.metrics import case_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_step(model, images, targets, criterion, optimizer, scaler=None, amp_device=None):
    """One optimisation step. images (N, C, ...) float32, targets (N, ...) int64. Returns the loss as a float.
    amp_device=None: plain fp32. amp_device="cuda": fp16 autocast, which needs a GradScaler in `scaler`."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if amp_device is None:
        loss = criterion(model(images), targets)
        loss.backward()
        optimizer.step()
    else:
        if scaler is None:
            raise ValueError("fp16 autocast needs a GradScaler")
        with torch.autocast(device_type=amp_device, dtype=torch.float16):
            loss = criterion(model(images), targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    return float(loss.item())


@torch.no_grad()
def predict_labels(model, images):
    """Hard class labels, shape (N, ...): argmax over the class axis. Uses eval mode."""
    model.eval()
    return model(images).argmax(dim=1)


def pooled_dice(model, images, targets):
    """Dice per region (WT/TC/ET), pooling ALL items in the batch as one volume.
    A sanity-check tool. It is NOT a per-patient evaluation."""
    pred = predict_labels(model, images).cpu().numpy()
    return case_metrics(pred, targets.cpu().numpy())
