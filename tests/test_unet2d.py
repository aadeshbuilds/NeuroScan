import pytest
import torch
from src.models.unet2d import UNet2D


def small(**kw):
    torch.manual_seed(0)
    return UNet2D(base=4, **kw)


def test_output_shape_matches_canvas():
    out = small().eval()(torch.randn(2, 4, 208, 176))
    assert tuple(out.shape) == (2, 4, 208, 176)


def test_small_input_shape():
    out = small().eval()(torch.randn(1, 4, 32, 32))
    assert tuple(out.shape) == (1, 4, 32, 32)


def test_size_not_divisible_raises():
    with pytest.raises(ValueError):
        small().eval()(torch.randn(1, 4, 30, 32))


def test_gradients_reach_every_parameter():
    model = small().train()
    logits = model(torch.randn(2, 4, 32, 32))
    target = torch.randint(0, 4, (2, 32, 32))
    torch.nn.functional.cross_entropy(logits, target).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    assert not missing, f"no gradient for: {missing}"


def test_eval_mode_is_deterministic():
    model = small().eval()
    x = torch.randn(1, 4, 32, 32)
    assert torch.equal(model(x), model(x))


def test_depth_and_class_count_are_configurable():
    model = UNet2D(in_channels=2, num_classes=3, base=4, depth=2).eval()
    out = model(torch.randn(1, 2, 8, 8))              # 8 is divisible by 2**2
    assert tuple(out.shape) == (1, 3, 8, 8)
