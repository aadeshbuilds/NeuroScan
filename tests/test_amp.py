import numpy as np
import pytest
import torch
from src.models.unet3d import UNet3D
from src.training.losses import DiceCELoss
from src.training.trainer import set_seed, train_step


def test_amp_without_scaler_raises():
    model = UNet3D(base=4, depth=2)
    x = torch.randn(1, 4, 8, 8, 8)
    y = torch.randint(0, 4, (1, 8, 8, 8))
    opt = torch.optim.Adam(model.parameters())
    with pytest.raises(ValueError):
        train_step(model, x, y, DiceCELoss(), opt, scaler=None, amp_device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_amp_train_step_lowers_loss_on_cuda():
    set_seed(0)
    dev = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 4, 16, 16, 16, generator=g).to(dev)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 1).long()
    model = UNet3D(base=4, depth=2).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cuda")
    losses = [train_step(model, x, y, DiceCELoss(), opt, scaler=scaler, amp_device="cuda") for _ in range(50)]
    assert all(np.isfinite(losses)) and losses[-1] < 0.85 * losses[0]
