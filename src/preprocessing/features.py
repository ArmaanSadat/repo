"""Acoustic front-end. Lives *inside* the model so training and inference can never diverge
(framework section 7: inference preprocessing must equal training preprocessing)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchaudio


class Frontend(nn.Module):
    """waveform (B, T) -> feature map (B, 1, F, frames); log-Mel or LFCC."""

    def __init__(self, fcfg: dict, sample_rate: int):
        super().__init__()
        self.kind = fcfg["type"]
        self.normalize = fcfg.get("normalize", "utterance")
        speck = dict(n_fft=fcfg["n_fft"], win_length=fcfg["win_length"], hop_length=fcfg["hop_length"])
        if self.kind == "logmel":
            self.tf = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, f_min=fcfg["f_min"], f_max=fcfg["f_max"],
                n_mels=fcfg["n_mels"], power=2.0, **speck)
            self.n_freq = fcfg["n_mels"]
        elif self.kind == "lfcc":
            self.tf = torchaudio.transforms.LFCC(
                sample_rate=sample_rate, n_filter=max(fcfg["n_lfcc"] * 2, 128),
                n_lfcc=fcfg["n_lfcc"], f_min=0.0, f_max=None, speckwargs=speck)
            self.n_freq = fcfg["n_lfcc"]
        else:
            raise ValueError(f"unknown feature type {self.kind!r}")

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=wav.device.type, enabled=False):
            x = self.tf(wav.float())
            if self.kind == "logmel":
                x = torch.log(x.clamp(min=1e-10))
            if self.normalize == "utterance":
                # Removes overall gain as a shortcut cue. Log-Mel: one mean/std over the whole map
                # (a gain change is a constant shift in the log domain). LFCC: gain lands almost entirely
                # in coefficient 0, so each coefficient is mean/std-normalised over time instead.
                dims = (-1,) if self.kind == "lfcc" else (-2, -1)
                x = (x - x.mean(dim=dims, keepdim=True)) / (x.std(dim=dims, keepdim=True) + 1e-5)
            return x.unsqueeze(1)
