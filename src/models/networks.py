"""CNN baseline, CNN-BiLSTM and CNN-BiLSTM-Attention, plus a Wav2Vec2/WavLM wrapper.

All models take a *waveform* (B, T) and return logits (B,) where logit > 0 means "spoof".
The three from-scratch models share an identical ConvStack, so the ablation
(CNN -> +BiLSTM -> +attention) changes only the temporal head.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..preprocessing.features import Frontend


class ConvStack(nn.Module):
    def __init__(self, channels: list[int], pools: list[list[int]], dropout: float):
        super().__init__()
        blocks, cin = [], 1
        for cout, pool in zip(channels, pools):
            blocks.append(nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(tuple(pool)),
                nn.Dropout2d(dropout * 0.5),
            ))
            cin = cout
        self.blocks = nn.ModuleList(blocks)
        self.out_channels = cin
        self.freq_reduction = 1
        self.time_reduction = 1
        for p in pools:
            self.freq_reduction *= p[0]
            self.time_reduction *= p[1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for b in self.blocks:
            x = b(x)
        return x


class CNNBaseline(nn.Module):
    """ConvStack -> global average pooling -> linear."""

    def __init__(self, n_freq: int, mcfg: dict):
        super().__init__()
        self.conv = ConvStack(mcfg["channels"], mcfg["pools"], mcfg["dropout"])
        self.head = nn.Sequential(nn.Dropout(mcfg["dropout"]), nn.Linear(self.conv.out_channels, 1))

    def forward(self, x, return_attention: bool = False):
        h = self.conv(x).mean(dim=(2, 3))
        out = self.head(h).squeeze(-1)
        return (out, None) if return_attention else out


class CNNBiLSTM(nn.Module):
    """ConvStack -> sequence over time -> BiLSTM -> (attention | mean) pooling -> linear."""

    def __init__(self, n_freq: int, mcfg: dict, attention: bool):
        super().__init__()
        self.conv = ConvStack(mcfg["channels"], mcfg["pools"], mcfg["dropout"])
        f_out = max(n_freq // self.conv.freq_reduction, 1)
        self.lstm = nn.LSTM(self.conv.out_channels * f_out, mcfg["lstm_hidden"],
                            num_layers=mcfg["lstm_layers"], batch_first=True, bidirectional=True,
                            dropout=mcfg["dropout"] if mcfg["lstm_layers"] > 1 else 0.0)
        d = 2 * mcfg["lstm_hidden"]
        self.attention = attention
        if attention:
            self.attn_proj = nn.Linear(d, mcfg["attn_dim"])
            self.attn_score = nn.Linear(mcfg["attn_dim"], 1, bias=False)
        self.head = nn.Sequential(nn.Dropout(mcfg["dropout"]), nn.Linear(d, 1))

    def forward(self, x, return_attention: bool = False):
        h = self.conv(x)                                   # (B, C, F', T')
        b, c, f, t = h.shape
        seq = h.permute(0, 3, 1, 2).reshape(b, t, c * f)   # (B, T', C*F')
        seq, _ = self.lstm(seq)                            # (B, T', 2H)
        w = None
        if self.attention:
            scores = self.attn_score(torch.tanh(self.attn_proj(seq))).squeeze(-1)   # (B, T')
            w = torch.softmax(scores, dim=1)
            pooled = (w.unsqueeze(-1) * seq).sum(dim=1)
        else:
            pooled = seq.mean(dim=1)
        out = self.head(pooled).squeeze(-1)
        return (out, w) if return_attention else out


class PretrainedBackbone(nn.Module):
    """Wav2Vec 2.0 / WavLM encoder + mean-pool + linear head (frozen features by default)."""

    def __init__(self, name: str, freeze: bool = True, tiny: bool = False, dropout: float = 0.2):
        super().__init__()
        try:
            from transformers import AutoConfig, AutoModel, WavLMConfig, Wav2Vec2Config
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install transformers to use the pretrained models") from e
        if tiny:  # random-init miniature, for unit tests without downloading weights
            kw = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                      conv_dim=(16, 16, 16), conv_stride=(5, 4, 4), conv_kernel=(10, 4, 4),
                      num_feat_extract_layers=3, num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2)
            cfg = WavLMConfig(**kw) if "wavlm" in name.lower() else Wav2Vec2Config(**kw)
            self.encoder = AutoModel.from_config(cfg)
        else:
            self.encoder = AutoModel.from_pretrained(name)
        self.frozen = freeze
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.encoder.config.hidden_size, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.encoder.eval()
        return self

    def forward(self, wav, return_attention: bool = False):
        wav = (wav - wav.mean(-1, keepdim=True)) / (wav.std(-1, keepdim=True) + 1e-7)
        ctx = torch.no_grad() if self.frozen else torch.enable_grad()
        with ctx:
            h = self.encoder(wav).last_hidden_state
        out = self.head(h.mean(dim=1)).squeeze(-1)
        return (out, None) if return_attention else out


class AudioClassifier(nn.Module):
    """waveform -> (optional frontend) -> backbone -> logit."""

    def __init__(self, frontend: Frontend | None, backbone: nn.Module, name: str):
        super().__init__()
        self.frontend = frontend
        self.backbone = backbone
        self.name = name

    def forward(self, wav: torch.Tensor, return_attention: bool = False):
        x = self.frontend(wav) if self.frontend is not None else wav
        return self.backbone(x, return_attention=return_attention)


MODEL_NAMES = ("cnn", "cnn_bilstm", "cnn_bilstm_attn", "wav2vec2", "wavlm")


def build_model(cfg: dict) -> AudioClassifier:
    name = cfg["model"]["name"]
    m = cfg["model"]
    sr = cfg["audio"]["sample_rate"]
    if name in ("wav2vec2", "wavlm"):
        pre = m["pretrained"]
        pname = pre["name"] if name == "wav2vec2" or "wavlm" in pre["name"].lower() else "microsoft/wavlm-base"
        return AudioClassifier(None, PretrainedBackbone(pname, pre.get("freeze", True), pre.get("tiny", False)), name)
    fe = Frontend(cfg["features"], sr)
    if name == "cnn":
        bb = CNNBaseline(fe.n_freq, m)
    elif name == "cnn_bilstm":
        bb = CNNBiLSTM(fe.n_freq, m, attention=False)
    elif name == "cnn_bilstm_attn":
        bb = CNNBiLSTM(fe.n_freq, m, attention=True)
    else:
        raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    return AudioClassifier(fe, bb, name)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
