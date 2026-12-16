import random
import numpy as np
import torch
from src.evaluation.metrics import case_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def train_step(model, images, targets, criterion, optimizer):
    """One optimisation step. images (N,C,H,W) float32, targets (N,H,W) int64. Returns the loss as a float."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(images)                    # (N, num_classes, H, W)
    loss = criterion(logits, targets)         # scalar
    loss.backward()
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def predict_labels(model, images):
    """Hard class labels, shape (N, H, W): argmax over the class axis. Uses eval mode."""
    model.eval()
    return model(images).argmax(dim=1)


def pooled_dice(model, images, targets):
    """Dice per region (WT/TC/ET), pooling ALL images in the batch as one volume.
    Useful as a sanity check. It is NOT a per-patient evaluation."""
    pred = predict_labels(model, images).cpu().numpy()
    return case_metrics(pred, targets.cpu().numpy())
