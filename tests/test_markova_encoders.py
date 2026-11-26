"""Run from project root: uv run pytest tests/test_markova_encoders.py -q"""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ctus.native_registration.markova_encoders import (
    MarkovaCTDescriptorEncoder3D,
    MarkovaUSDescriptorEncoder2D,
)


def test_us_stride_eight_and_training_gradients():
    torch.manual_seed(17)
    model = MarkovaUSDescriptorEncoder2D()
    out = model(torch.randn(1, 1, 64, 64))

    assert out.shape == (1, 32, 8, 8)
    assert torch.isfinite(out).all()

    out.square().mean().backward()
    assert model.projection.weight.grad is not None
    assert torch.isfinite(model.projection.weight.grad).all()


def test_ct_stride_eight_and_training_gradients():
    torch.manual_seed(17)
    model = MarkovaCTDescriptorEncoder3D()
    out = model(torch.randn(1, 1, 32, 32, 32))

    assert out.shape == (1, 32, 4, 4, 4)
    assert torch.isfinite(out).all()

    out.square().mean().backward()
    assert model.projection.weight.grad is not None
    assert torch.isfinite(model.projection.weight.grad).all()


def test_original_input_dimensions():
    with torch.no_grad():
        model = MarkovaUSDescriptorEncoder2D().eval()
        us_features = model(torch.randn(1, 1, 256, 256))

    assert us_features.shape == (1, 32, 32, 32)


def test_reject_unaligned_input():
    model = MarkovaCTDescriptorEncoder3D()

    with pytest.raises(ValueError, match="multiples of 16"):
        model(torch.randn(1, 1, 35, 32, 32))


def test_default_output_channels_are_32():
    assert MarkovaCTDescriptorEncoder3D().projection.out_channels == 32
    assert MarkovaUSDescriptorEncoder2D().projection.out_channels == 32
