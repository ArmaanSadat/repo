"""Inference wrapper shared by the API and scripts. Uses the checkpoint's own config, so the
preprocessing is identical to training by construction."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from .explainability.gradcam import gradcam
from .models.checkpoint import load_checkpoint
from .preprocessing.audio import AudioLoadError, load_audio, tile_to_length, window_starts
from .training.metrics import sigmoid

# magic-byte allow-list: never trust the filename extension
_MAGIC = [(b"RIFF", "wav"), (b"fLaC", "flac"), (b"OggS", "ogg"), (b"ID3", "mp3")]
SUPPORTED_FORMATS = ["wav", "flac", "ogg", "mp3"]


class InputError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def sniff_format(data: bytes) -> str | None:
    for magic, fmt in _MAGIC:
        if data.startswith(magic):
            return fmt
    if len(data) > 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:  # bare MPEG frame
        return "mp3"
    return None


class Detector:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu", max_seconds: float = 120.0):
        self.device = torch.device(device)
        self.model, self.ckpt = load_checkpoint(ckpt_path, self.device)
        self.cfg = self.ckpt["cfg"]
        self.sr = self.cfg["audio"]["sample_rate"]
        self.win_s = self.cfg["audio"]["clip_seconds"]
        self.win = int(round(self.win_s * self.sr))
        self.max_windows = self.cfg["audio"]["max_windows"]
        self.max_seconds = max_seconds
        self.threshold = self.ckpt.get("threshold")
        self.calibration = self.ckpt.get("calibration")
        h = hashlib.sha256(Path(ckpt_path).read_bytes()).hexdigest()
        self.version = h[:12]

    # ------------------------------------------------------------------ info
    def info(self) -> dict:
        return {
            "model": self.cfg["model"]["name"], "version": self.version,
            "expected_sample_rate": self.sr, "window_seconds": self.win_s,
            "max_windows_scored": self.max_windows, "supported_formats": SUPPORTED_FORMATS,
            "max_duration_seconds": self.max_seconds,
            "threshold_logit": self.threshold, "calibrated": self.calibration is not None,
            "features": self.cfg["features"]["type"],
            "dev_eer": self.ckpt.get("dev_eer_final"),
            "notice": "Research prototype. Output is a statistical score, not forensic proof or an identity claim.",
        }

    # ------------------------------------------------------------------ decode
    def decode(self, data: bytes) -> tuple[torch.Tensor, dict]:
        fmt = sniff_format(data)
        if fmt is None:
            raise InputError("unsupported_format", f"unrecognised audio container; supported: {SUPPORTED_FORMATS}", 415)
        try:
            meta = sf.info(io.BytesIO(data))
        except Exception as e:  # noqa: BLE001
            raise InputError("corrupt_audio", f"could not read audio header: {e}") from e
        if meta.frames <= 0 or meta.samplerate <= 0:
            raise InputError("corrupt_audio", "audio contains no samples")
        duration = meta.frames / meta.samplerate
        if duration > self.max_seconds:  # checked from the header, before decoding
            raise InputError("too_long", f"audio is {duration:.1f}s; limit is {self.max_seconds:.0f}s", 413)
        try:
            wav, orig_sr = load_audio(data, self.sr)
        except AudioLoadError as e:
            raise InputError("corrupt_audio", str(e)) from e
        return wav, {"format": fmt, "original_sample_rate": orig_sr, "channels": meta.channels, "duration_seconds": duration}

    # ------------------------------------------------------------------ predict
    @torch.no_grad()
    def _score_windows(self, wav: torch.Tensor):
        w = tile_to_length(wav, self.win)
        starts = window_starts(w.numel(), self.win, self.max_windows)
        batch = torch.stack([w[s:s + self.win] for s in starts]).to(self.device)
        logits, attn = self.model(batch, return_attention=True)
        return starts, logits.float().cpu().numpy(), None if attn is None else attn.float().cpu().numpy()

    def predict(self, wav: torch.Tensor) -> dict:
        starts, logits, _ = self._score_windows(wav)
        return self._summary(starts, logits, wav.numel())

    def _summary(self, starts, logits, n_samples) -> dict:
        score = float(np.mean(logits))
        if self.calibration:
            prob = float(sigmoid(self.calibration["a"] * score + self.calibration["b"]))
        else:
            prob = float(sigmoid(score))
        thr = self.threshold if self.threshold is not None else 0.0
        return {
            "label": "spoof" if score >= thr else "bonafide",
            "score_logit": score, "threshold_logit": thr,
            "spoof_probability": prob,
            "probability_is_calibrated": self.calibration is not None,
            "windows": [{"start_s": s / self.sr, "end_s": min(s + self.win, max(n_samples, self.win)) / self.sr,
                         "score_logit": float(l)} for s, l in zip(starts, logits)],
        }

    def analyze(self, wav: torch.Tensor, explain: bool = False, spec_cols: int = 300, wave_points: int = 600) -> dict:
        starts, logits, attn = self._score_windows(wav)
        out = self._summary(starts, logits, wav.numel())
        # waveform envelope (peak per bin)
        x = wav.numpy()
        bins = np.array_split(np.arange(len(x)), min(wave_points, len(x)))
        out["waveform_peaks"] = [float(np.abs(x[b]).max()) for b in bins]
        # spectrogram for display: the model's own front-end, per-recording normalised
        fe = getattr(self.model, "frontend", None)
        if fe is not None:
            with torch.no_grad():
                feat = fe(wav[None].to(self.device))[0, 0].cpu().numpy()
            cols = np.array_split(np.arange(feat.shape[1]), min(spec_cols, feat.shape[1]))
            small = np.stack([feat[:, c].mean(1) for c in cols], axis=1)
            lo, hi = np.percentile(small, [2, 98])
            q = np.clip((small - lo) / (hi - lo + 1e-9), 0, 1)
            hop = self.cfg["features"]["hop_length"] / self.sr
            out["spectrogram"] = {"n_freq": q.shape[0], "n_cols": q.shape[1],
                                  "seconds_per_col": feat.shape[1] * hop / q.shape[1],
                                  "data": (q * 255).astype(np.uint8).tolist()}
        if attn is not None:
            out["attention"] = [{"start_s": s / self.sr, "window_seconds": self.win_s,
                                 "weights": [float(v) for v in a]} for s, a in zip(starts, attn)]
        if explain and fe is not None and hasattr(self.model.backbone, "conv"):
            i = int(np.argmax(logits))
            w = tile_to_length(wav, self.win)[starts[i]:starts[i] + self.win].to(self.device)
            _, cam = gradcam(self.model, w)
            small = cam[:, ::4]  # downsample time for the payload; n_cols must describe what is sent
            out["gradcam"] = {"window_start_s": starts[i] / self.sr, "window_seconds": self.win_s,
                              "n_freq": small.shape[0], "n_cols": small.shape[1],
                              "data": (small * 255).astype(np.uint8).tolist()}
        out["notes"] = [
            "Window scores indicate which parts of the recording the model found more/less spoof-like; "
            "they are NOT validated localisation of manipulated regions.",
            "Output is a statistical estimate from a research model and is not forensic evidence.",
        ]
        return out
