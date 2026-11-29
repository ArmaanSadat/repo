"""Robust audio loading, length handling and windowing."""
from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


class AudioLoadError(Exception):
    """Raised for unreadable, empty or non-finite audio."""


@lru_cache(maxsize=16)
def _resampler(orig: int, target: int) -> torchaudio.transforms.Resample:
    return torchaudio.transforms.Resample(orig, target)


def resample(wav: torch.Tensor, orig_sr: int, target_sr: int) -> torch.Tensor:
    if orig_sr == target_sr:
        return wav
    return _resampler(int(orig_sr), int(target_sr))(wav)


def load_audio(source: str | Path | bytes, target_sr: int) -> tuple[torch.Tensor, int]:
    """Decode to mono float32 at ``target_sr``. Returns (waveform[T], original_sr)."""
    try:
        f = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
        data, sr = sf.read(f, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise AudioLoadError(f"cannot decode audio: {e}") from e
    if data.size == 0:
        raise AudioLoadError("audio contains no samples")
    wav = data.mean(axis=1)
    if not np.isfinite(wav).all():
        raise AudioLoadError("audio contains NaN/Inf samples")
    return resample(torch.from_numpy(np.ascontiguousarray(wav)), sr, target_sr), int(sr)


def tile_to_length(wav: torch.Tensor, n: int) -> torch.Tensor:
    if wav.numel() >= n:
        return wav
    reps = int(np.ceil(n / wav.numel()))
    return wav.repeat(reps)[:n]


def fix_length(wav: torch.Tensor, n: int, mode: str = "center", rng: np.random.Generator | None = None) -> torch.Tensor:
    """Crop (random / center / start) or tile-pad ``wav`` to exactly ``n`` samples."""
    wav = tile_to_length(wav, n)
    extra = wav.numel() - n
    if extra == 0:
        return wav
    if mode == "random":
        start = int((rng or np.random.default_rng()).integers(0, extra + 1))
    elif mode == "start":
        start = 0
    else:
        start = extra // 2
    return wav[start:start + n]


def window_starts(length: int, win: int, max_windows: int) -> list[int]:
    """Start indices of up to ``max_windows`` evenly spread windows covering the recording."""
    if length <= win:
        return [0]
    n = min(max_windows, int(np.ceil(length / win)))
    return sorted({int(s) for s in np.linspace(0, length - win, n).round()})


def windows_from_wave(wav: torch.Tensor, win: int, max_windows: int) -> tuple[torch.Tensor, list[int]]:
    """Stack of windows (K, win) and their start samples. Shorter audio is tile-padded."""
    wav = tile_to_length(wav, win)
    starts = window_starts(wav.numel(), win, max_windows)
    return torch.stack([wav[s:s + win] for s in starts]), starts
