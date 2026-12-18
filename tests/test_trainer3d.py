import numpy as np
import torch
from src.models.unet3d import UNet3D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed, train_step, predict_labels, pooled_dice


def synthetic3d(n=4, size=16):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, 4, size, size, size, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 1).long()        # a learnable voxel-wise rule, labels 0..2
    return x, y


def test_train_step_lowers_loss_in_3d():
    set_seed(0)
    x, y = synthetic3d()
    model = UNet3D(base=4, depth=2, norm="instance")
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    crit = DiceCELoss()
    losses = [train_step(model, x, y, crit, opt) for _ in range(50)]
    assert all(np.isfinite(losses))
    assert losses[-1] < 0.85 * losses[0]


def test_predict_labels_shape_and_dtype_in_3d():
    model = UNet3D(base=4, depth=2, norm="instance")
    pred = predict_labels(model, torch.randn(1, 4, 8, 8, 8))
    assert tuple(pred.shape) == (1, 8, 8, 8) and pred.dtype == torch.int64


def test_pooled_dice_is_one_for_a_perfect_3d_model():
    y = torch.randint(0, 4, (2, 6, 6, 6))

    class Perfect(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.one_hot(y, 4).movedim(-1, 1).float() * 10

    m = pooled_dice(Perfect(), torch.zeros(2, 4, 6, 6, 6), y)
    assert m["dice_WT"] == 1.0 and m["dice_TC"] == 1.0 and m["dice_ET"] == 1.0
