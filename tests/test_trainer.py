import numpy as np
import torch
from src.models.unet2d import UNet2D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed, train_step, pooled_dice


def synthetic(n=8, size=16):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, size, size, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 1).long()      # a learnable rule, labels 0..2
    return x, y


def test_set_seed_is_reproducible():
    set_seed(3)
    a, b = torch.rand(3), np.random.rand(2)
    set_seed(3)
    c, d = torch.rand(3), np.random.rand(2)
    assert torch.equal(a, c) and np.array_equal(b, d)


def test_train_step_lowers_loss_on_a_learnable_task():
    set_seed(0)
    x, y = synthetic()
    model = UNet2D(base=4, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    crit = DiceCELoss()
    losses = [train_step(model, x, y, crit, opt) for _ in range(40)]
    assert all(np.isfinite(losses))
    assert losses[-1] < 0.7 * losses[0]


def test_train_step_changes_parameters():
    set_seed(0)
    x, y = synthetic()
    model = UNet2D(base=4, depth=2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    before = [p.detach().clone() for p in model.parameters()]
    train_step(model, x, y, DiceCELoss(), opt)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_pooled_dice_is_one_for_a_perfect_model():
    y = torch.randint(0, 4, (2, 8, 8))

    class Perfect(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.one_hot(y, 4).movedim(-1, 1).float() * 10

    m = pooled_dice(Perfect(), torch.zeros(2, 4, 8, 8), y)
    assert m["dice_WT"] == 1.0 and m["dice_TC"] == 1.0 and m["dice_ET"] == 1.0
