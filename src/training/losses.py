import torch
from torch import nn
import torch.nn.functional as F


def _check(logits, target):
    if logits.ndim < 3:
        raise ValueError("logits must be (N, C, *spatial)")
    if target.dtype != torch.int64:
        raise TypeError("target must be int64 class indices")
    if tuple(target.shape) != (logits.shape[0],) + tuple(logits.shape[2:]):
        raise ValueError(f"target shape {tuple(target.shape)} does not match logits {tuple(logits.shape)}")
    c = logits.shape[1]
    if int(target.min()) < 0 or int(target.max()) >= c:
        raise ValueError(f"target labels must be in [0, {c - 1}]")


def soft_dice_loss(logits, target, eps=1e-5, include_background=False):
    """1 - mean over classes of soft Dice.
    logits (N, C, *spatial) raw scores, target (N, *spatial) int64 labels.
    Sums run over batch and space together, so each class gets ONE Dice per batch."""
    _check(logits, target)
    c = logits.shape[1]
    probs = torch.softmax(logits, dim=1)                           # (N, C, *spatial)
    onehot = F.one_hot(target, c).movedim(-1, 1).to(probs.dtype)   # (N, C, *spatial)
    dims = (0,) + tuple(range(2, logits.ndim))                     # all axes except the class axis
    inter = (probs * onehot).sum(dims)                             # (C,)
    denom = probs.sum(dims) + onehot.sum(dims)                     # (C,)
    dice = (2 * inter + eps) / (denom + eps)                       # (C,)
    if not include_background:
        dice = dice[1:]
    return 1.0 - dice.mean()


class DiceCELoss(nn.Module):
    """ce_weight * cross-entropy + dice_weight * soft Dice loss."""

    def __init__(self, ce_weight=1.0, dice_weight=1.0, include_background=False):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.include_background = include_background

    def forward(self, logits, target):
        _check(logits, target)
        ce = F.cross_entropy(logits, target)
        dice = soft_dice_loss(logits, target, include_background=self.include_background)
        return self.ce_weight * ce + self.dice_weight * dice
