import pytest
import torch
import torch.nn.functional as F
from src.training.losses import soft_dice_loss, DiceCELoss


def confident_logits(labels, n_classes=4, gap=40.0):
    """Logits putting essentially all probability on `labels`. (N, ...) -> (N, C, ...)."""
    return F.one_hot(labels, n_classes).movedim(-1, 1).float() * gap


def test_perfect_prediction_gives_near_zero_loss():
    torch.manual_seed(0)
    labels = torch.randint(0, 4, (2, 8, 8))
    assert soft_dice_loss(confident_logits(labels), labels).item() < 1e-3


def test_hand_computed_value_without_background():
    # uniform probs 0.25, labels [0,1,1,2]: Dice(c1)=1/3, Dice(c2)=1/4, Dice(c3)=0
    logits = torch.zeros(1, 4, 4)
    target = torch.tensor([[0, 1, 1, 2]])
    expected = 1 - (1 / 3 + 0.25 + 0.0) / 3
    assert soft_dice_loss(logits, target).item() == pytest.approx(expected, abs=1e-3)


def test_hand_computed_value_with_background():
    # same case plus class 0: Dice(c0) = 0.25
    logits = torch.zeros(1, 4, 4)
    target = torch.tensor([[0, 1, 1, 2]])
    expected = 1 - (0.25 + 1 / 3 + 0.25 + 0.0) / 4
    got = soft_dice_loss(logits, target, include_background=True).item()
    assert got == pytest.approx(expected, abs=1e-3)


def test_empty_classes_and_correct_prediction_gives_near_zero():
    target = torch.zeros(2, 8, 8, dtype=torch.int64)             # background only
    assert soft_dice_loss(confident_logits(target), target).item() < 1e-3


def test_false_positive_on_empty_class_costs_one_third():
    target = torch.zeros(2, 8, 8, dtype=torch.int64)             # truth: no tumour
    wrong = torch.full((2, 8, 8), 3, dtype=torch.int64)          # prediction: class 3 everywhere
    got = soft_dice_loss(confident_logits(wrong), target).item()
    assert got == pytest.approx(1 / 3, abs=1e-3)                 # classes 1,2 fine, class 3 Dice = 0


def test_gradients_flow_and_are_finite():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8, 8, requires_grad=True)
    target = torch.randint(0, 4, (2, 8, 8))
    DiceCELoss()(logits, target).backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        soft_dice_loss(torch.randn(2, 4, 8, 8), torch.zeros(2, 8, 9, dtype=torch.int64))


def test_float_target_raises():
    with pytest.raises(TypeError):
        soft_dice_loss(torch.randn(2, 4, 8, 8), torch.zeros(2, 8, 8))


def test_out_of_range_label_raises():
    with pytest.raises(ValueError):
        soft_dice_loss(torch.randn(2, 4, 8, 8), torch.full((2, 8, 8), 4, dtype=torch.int64))
    with pytest.raises(ValueError):
        soft_dice_loss(torch.randn(2, 4, 8, 8), torch.full((2, 8, 8), -1, dtype=torch.int64))


def test_dicece_is_weighted_sum():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8, 8)
    target = torch.randint(0, 4, (2, 8, 8))
    got = DiceCELoss(ce_weight=0.5, dice_weight=2.0)(logits, target).item()
    expected = 0.5 * F.cross_entropy(logits, target).item() + 2.0 * soft_dice_loss(logits, target).item()
    assert got == pytest.approx(expected, rel=1e-5)


def test_zero_dice_weight_equals_plain_cross_entropy():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 8, 8)
    target = torch.randint(0, 4, (2, 8, 8))
    got = DiceCELoss(ce_weight=1.0, dice_weight=0.0)(logits, target).item()
    assert got == pytest.approx(F.cross_entropy(logits, target).item(), rel=1e-6)


def test_works_for_3d_volumes():
    torch.manual_seed(0)
    labels = torch.randint(0, 4, (1, 4, 6, 6))
    logits = confident_logits(labels)                            # (1, 4, 4, 6, 6)
    assert tuple(logits.shape) == (1, 4, 4, 6, 6)
    assert soft_dice_loss(logits, labels).item() < 1e-3
    assert DiceCELoss()(logits, labels).item() < 1e-3
