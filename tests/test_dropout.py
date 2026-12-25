import torch
from src.models.unet3d import UNet3D


def test_dropout_is_optional_and_only_random_in_train_mode():
    x = torch.randn(1, 4, 16, 16, 16)
    plain = UNet3D(base=4, depth=2)
    drop = UNet3D(base=4, depth=2, dropout=0.5)
    drop.load_state_dict(plain.state_dict())          # same weights, same keys
    with torch.no_grad():
        plain.eval(), drop.eval()
        assert torch.equal(plain(x), drop(x))
        drop.train()
        torch.manual_seed(0)
        assert not torch.equal(drop(x), drop(x))
