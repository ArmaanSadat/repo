"""Grad-CAM over the last conv block (CNN-based models) and attention timelines.

CAUTION (framework sec. 1 / 5 Phase 9): these are attribution *aids*. A heat-map shows where
the network's decision was sensitive, not where audio was synthesised; attention weights are not
validated localisation. Do not claim precise fake-segment localisation without time-aligned labels.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def gradcam(model, wav: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Return (feature map [F, frames], cam [F, frames] in 0..1) for one window ``wav`` (T,)."""
    if getattr(model, "frontend", None) is None or not hasattr(model.backbone, "conv"):
        raise ValueError("Grad-CAM needs a spectrogram CNN model (cnn / cnn_bilstm / cnn_bilstm_attn)")
    store = {}
    layer = model.backbone.conv.blocks[-1]
    h1 = layer.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    was_training = model.training
    model.eval()
    try:
        # cuDNN RNN backward requires train mode; the plain kernels work in eval mode
        with torch.backends.cudnn.flags(enabled=False), torch.enable_grad():
            x = model.frontend(wav[None])
            logit = model.backbone(x)
            act = store["act"]
            grad = torch.autograd.grad(logit.sum(), act)[0]
    finally:
        h1.remove()
        model.train(was_training)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
    return x[0, 0].detach().cpu().numpy(), cam.detach().cpu().numpy()


def plot_gradcam(feat: np.ndarray, cam: np.ndarray, path, hop_seconds: float = 0.01, title: str = "") -> None:
    ext = [0, feat.shape[1] * hop_seconds, 0, feat.shape[0]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    axes[0].imshow(feat, origin="lower", aspect="auto", extent=ext, cmap="magma")
    axes[0].set(title="log-Mel (normalised)", xlabel="seconds", ylabel="Mel bin")
    axes[1].imshow(feat, origin="lower", aspect="auto", extent=ext, cmap="gray")
    axes[1].imshow(cam, origin="lower", aspect="auto", extent=ext, cmap="jet", alpha=0.45)
    axes[1].set(title=title or "Grad-CAM (sensitivity, not localisation)", xlabel="seconds")
    fig.tight_layout()
    fig.savefig(Path(path), dpi=130)
    plt.close(fig)


def attention_timeline(model, wav: torch.Tensor, window_seconds: float, path=None):
    """Attention weights over time for one window (CNN-BiLSTM-Attention only)."""
    model.eval()
    with torch.no_grad():
        _, w = model(wav[None], return_attention=True)
    if w is None:
        raise ValueError("model has no attention")
    w = w[0].cpu().numpy()
    if path is not None:
        t = (np.arange(len(w)) + 0.5) * window_seconds / len(w)
        fig, ax = plt.subplots(figsize=(7, 2))
        ax.plot(t, w)
        ax.set(xlabel="seconds", ylabel="attention", title="Temporal attention (not validated localisation)")
        fig.tight_layout()
        fig.savefig(Path(path), dpi=130)
        plt.close(fig)
    return w
