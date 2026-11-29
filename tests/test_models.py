import importlib.util

import pytest
import torch

from src.explainability.gradcam import attention_timeline, gradcam
from src.models.networks import MODEL_NAMES, build_model
from src.utils import load_config


def _cfg(name):
    cfg = load_config()
    cfg["model"].update(name=name, channels=[4, 4, 8, 8], lstm_hidden=8, attn_dim=8)
    return cfg


@pytest.mark.parametrize("name", ["cnn", "cnn_bilstm", "cnn_bilstm_attn"])
def test_forward_backward(name):
    m = build_model(_cfg(name))
    out = m(torch.randn(3, 16000))
    assert out.shape == (3,)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_attention_is_a_distribution():
    m = build_model(_cfg("cnn_bilstm_attn")).eval()
    _, w = m(torch.randn(2, 32000), return_attention=True)
    assert torch.allclose(w.sum(1), torch.ones(2), atol=1e-5) and (w >= 0).all()


def test_ablation_variants_share_the_conv_stack():
    a, b, c = (build_model(_cfg(n)) for n in ("cnn", "cnn_bilstm", "cnn_bilstm_attn"))
    sd = lambda m: {k: v.shape for k, v in m.backbone.conv.state_dict().items()}  # noqa: E731
    assert sd(a) == sd(b) == sd(c)


def test_gradcam_and_attention_timeline(tmp_path):
    m = build_model(_cfg("cnn_bilstm_attn"))
    feat, cam = gradcam(m, torch.randn(16000))
    assert feat.shape == cam.shape and 0 <= cam.min() and cam.max() <= 1
    w = attention_timeline(m, torch.randn(16000), 1.0, tmp_path / "att.png")
    assert (tmp_path / "att.png").exists() and abs(w.sum() - 1) < 1e-4
    with pytest.raises(ValueError):
        attention_timeline(build_model(_cfg("cnn")), torch.randn(16000), 1.0)


def test_unknown_model_rejected():
    with pytest.raises(ValueError):
        build_model(_cfg("resnet"))
    assert set(MODEL_NAMES) >= {"cnn", "cnn_bilstm", "cnn_bilstm_attn", "wav2vec2", "wavlm"}


@pytest.mark.skipif(importlib.util.find_spec("transformers") is None, reason="transformers not installed")
@pytest.mark.parametrize("name", ["wav2vec2", "wavlm"])
def test_pretrained_wrapper_tiny_random_init(name):
    cfg = load_config()
    cfg["model"]["name"] = name
    cfg["model"]["pretrained"].update(tiny=True, freeze=True)
    cfg["model"]["pretrained"]["name"] = "microsoft/wavlm-base" if name == "wavlm" else "facebook/wav2vec2-base"
    m = build_model(cfg)
    m.train()
    assert not m.backbone.encoder.training, "frozen encoder must stay in eval mode"
    out = m(torch.randn(2, 16000))
    out.sum().backward()
    assert out.shape == (2,)
    assert all(not p.requires_grad for p in m.backbone.encoder.parameters())
    assert all(p.grad is not None for p in m.backbone.head.parameters())
