import pytest
import torch
from src.models.unet3d import UNet3D


def small(**kw):
    torch.manual_seed(0)
    return UNet3D(base=4, **kw)


def test_output_shape_cube():
    out = small().eval()(torch.randn(1, 4, 32, 32, 32))
    assert tuple(out.shape) == (1, 4, 32, 32, 32)


def test_output_shape_non_cubic_patch():
    out = small().eval()(torch.randn(2, 4, 16, 32, 48))
    assert tuple(out.shape) == (2, 4, 16, 32, 48)


def test_size_not_divisible_raises():
    with pytest.raises(ValueError):
        small().eval()(torch.randn(1, 4, 32, 30, 32))


def test_gradients_reach_every_parameter():
    model = small().train()
    logits = model(torch.randn(2, 4, 32, 32, 32))
    target = torch.randint(0, 4, (2, 32, 32, 32))
    torch.nn.functional.cross_entropy(logits, target).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"


def test_eval_mode_is_deterministic():
    model = small().eval()
    x = torch.randn(1, 4, 32, 32, 32)
    assert torch.equal(model(x), model(x))


def test_norm_option():
    for norm in ("instance", "batch"):
        out = UNet3D(base=4, norm=norm).eval()(torch.randn(1, 4, 32, 32, 32))
        assert tuple(out.shape) == (1, 4, 32, 32, 32)
    with pytest.raises(ValueError):
        UNet3D(base=4, norm="layer")


def test_parameter_count_matches_hand_count():
    # hand count for base 16, depth 4 (same method reproduces the 2D model's 1,942,772 exactly)
    assert sum(p.numel() for p in UNet3D(base=16).parameters()) == 5_647_732
