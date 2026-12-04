"""Experiment 7: encoder-context geometry, gradient and checkpoint tests."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ctus.models.markova.markova_encoders import (
    MarkovaUSDescriptorEncoder2D, MarkovaCTDescriptorEncoder3D,
)


def test_default_state_dict_is_bitwise_backward_compatible():
    a = MarkovaUSDescriptorEncoder2D()
    b = MarkovaUSDescriptorEncoder2D(context_mode="none")
    assert set(a.state_dict()) == set(b.state_dict())
    b.load_state_dict(a.state_dict(), strict=True)
    torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
    c = MarkovaCTDescriptorEncoder3D()
    d = MarkovaCTDescriptorEncoder3D(context_mode="none")
    assert set(c.state_dict()) == set(d.state_dict())
    assert not any("context." in key for key in a.state_dict())
    assert not any("context." in key for key in c.state_dict())


@pytest.mark.parametrize("encoder,input_shape,output_shape", [
    (MarkovaUSDescriptorEncoder2D, (1, 1, 64, 64), (1, 32, 8, 8)),
    (MarkovaCTDescriptorEncoder3D, (1, 1, 32, 32, 32), (1, 32, 4, 4, 4)),
])
def test_context_preserves_descriptor_shape_and_backpropagates(encoder, input_shape, output_shape):
    torch.manual_seed(23)
    net = encoder(context_mode="dilated")
    out = net(torch.randn(input_shape))
    assert out.shape == output_shape
    out.square().mean().backward()
    assert net.context.fusion.weight.grad is not None
    assert torch.isfinite(net.context.fusion.weight.grad).all()
    assert torch.isfinite(net.projection.weight.grad).all()


@pytest.mark.parametrize("encoder,input_shape", [
    (MarkovaUSDescriptorEncoder2D, (1, 1, 32, 32)),
    (MarkovaCTDescriptorEncoder3D, (1, 1, 32, 32, 32)),
])
def test_initial_context_identity_while_preserving_existing_weights(encoder, input_shape):
    torch.manual_seed(74)
    original = encoder().eval()
    experimental = encoder(context_mode="dilated").eval()
    experimental.load_state_dict(original.state_dict(), strict=False)
    with torch.no_grad():
        same_input = torch.randn(input_shape)
        torch.testing.assert_close(original(same_input), experimental(same_input), atol=0, rtol=0)



def test_new_context_does_not_change_common_layer_initialization():
    torch.manual_seed(42)
    reference_us = MarkovaUSDescriptorEncoder2D()
    reference_ct = MarkovaCTDescriptorEncoder3D()
    torch.manual_seed(42)
    proposed_us = MarkovaUSDescriptorEncoder2D(context_mode="dilated")
    proposed_ct = MarkovaCTDescriptorEncoder3D(context_mode="dilated")
    for reference, proposed in ((reference_us, proposed_us), (reference_ct, proposed_ct)):
        for key, value in reference.state_dict().items():
            torch.testing.assert_close(value, proposed.state_dict()[key], atol=0, rtol=0)

def test_invalid_context_rejected():
    with pytest.raises(ValueError, match="context_mode"):
        MarkovaUSDescriptorEncoder2D(context_mode="unknown")


def test_checkpoint_context_inferred_from_metadata():
    # Load a fake checkpoint using the production model loader; no TRUSTED data.
    pytest.importorskip("nibabel", reason="CT NIfTI reader dependency not installed in test runtime")
    from ctus.evaluation.evaluate_markova import load_models
    from tempfile import TemporaryDirectory
    from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "context.pt"
        a, b, m = (MarkovaUSDescriptorEncoder2D(context_mode="dilated"),
                   MarkovaCTDescriptorEncoder3D(context_mode="dilated"),
                   MarkovaDualSoftmaxMatcher())
        torch.save({"us_encoder": a.state_dict(), "ct_encoder": b.state_dict(),
                    "matcher": m.state_dict(), "epoch": 1,
                    "manifest_sha256": "dummy", "train_args": {"encoder_context": "dilated"}}, path)
        (aa, bb, mm), epoch = load_models(path, torch.device("cpu"), "dummy")
        assert epoch == 1 and aa.context is not None and bb.context is not None
        assert set(aa.state_dict()) == set(a.state_dict())


def test_strict_old_checkpoint_loads_without_context():
    pytest.importorskip("nibabel", reason="CT NIfTI reader dependency not installed in test runtime")
    from ctus.evaluation.evaluate_markova import load_models
    from ctus.models.markova.markova_matching import MarkovaDualSoftmaxMatcher
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "old.pt"
        a, b, m = MarkovaUSDescriptorEncoder2D(), MarkovaCTDescriptorEncoder3D(), MarkovaDualSoftmaxMatcher()
        torch.save({"us_encoder": a.state_dict(), "ct_encoder": b.state_dict(),
                    "matcher": m.state_dict(), "epoch": 2,
                    "manifest_sha256": "dummy", "train_args": {}}, path)
        (aa, bb, mm), epoch = load_models(path, torch.device("cpu"), "dummy")
        assert epoch == 2 and aa.context is None and bb.context is None
