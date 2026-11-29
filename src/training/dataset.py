"""Datasets and recording-level scoring."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from ..preprocessing.audio import AudioLoadError, fix_length, load_audio, windows_from_wave
from ..preprocessing.augment import random_augment


class ClipDataset(Dataset):
    """One fixed-length clip per file. Training: random crop + augmentation. Eval: center crop."""

    def __init__(self, df: pd.DataFrame, cfg: dict, train: bool):
        self.paths = df["audio_path"].tolist()
        self.y = df["y"].to_numpy(dtype=np.float32)
        self.sr = cfg["audio"]["sample_rate"]
        self.n = int(round(cfg["audio"]["clip_seconds"] * self.sr))
        self.train = train
        self.aug = cfg.get("augmentation", {})

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if self.train:
            # Seed from torch's global RNG (re-seeded per worker / per epoch, and fixed by seed_everything),
            # NOT from initial_seed()+i: with num_workers=0 that is constant, so every epoch would see
            # identical crops and augmentations.
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))
            wav = self._load_train(i)
            wav = fix_length(wav, self.n, "random", rng)
            wav = random_augment(wav, self.sr, rng, self.aug)
        else:
            wav, _ = load_audio(self.paths[i], self.sr)  # eval: an unreadable file must fail loudly
            wav = fix_length(wav, self.n, "center")
        return wav, self.y[i]

    def _load_train(self, i: int) -> torch.Tensor:
        """Load training audio; skip over a few unreadable files instead of killing a long run."""
        for k in range(5):
            try:
                return load_audio(self.paths[(i + k) % len(self.paths)], self.sr)[0]
            except AudioLoadError as e:
                warnings.warn(f"skipping unreadable training file {self.paths[(i + k) % len(self.paths)]}: {e}")
        raise AudioLoadError(f"5 consecutive unreadable training files starting at index {i}")


class WindowDataset(Dataset):
    """All scoring windows of a recording (up to max_windows). Scores are averaged per file."""

    def __init__(self, df: pd.DataFrame, cfg: dict, max_windows: int | None = None):
        self.paths = df["audio_path"].tolist()
        self.sr = cfg["audio"]["sample_rate"]
        self.win = int(round(cfg["audio"]["clip_seconds"] * self.sr))
        self.max_windows = max_windows or cfg["audio"]["max_windows"]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        wav, _ = load_audio(self.paths[i], self.sr)
        w, _ = windows_from_wave(wav, self.win, self.max_windows)
        return w


def _collate_windows(batch):
    return torch.cat(batch, dim=0), torch.tensor([b.shape[0] for b in batch])


@torch.no_grad()
def score_manifest(model, df: pd.DataFrame, cfg: dict, device, batch_size: int = 16,
                   num_workers: int = 0, max_windows: int | None = None) -> pd.DataFrame:
    """Recording-level logits (mean over windows). Returns df copy with ``score`` and ``n_windows``."""
    model.eval()
    dl = DataLoader(WindowDataset(df, cfg, max_windows), batch_size=batch_size, shuffle=False,
                    num_workers=num_workers, collate_fn=_collate_windows)
    scores, counts = [], []
    for wins, k in dl:
        logits = model(wins.to(device)).float().cpu()
        for part in torch.split(logits, k.tolist()):
            scores.append(float(part.mean()))
        counts.extend(k.tolist())
    out = df.reset_index(drop=True).copy()
    out["score"] = scores
    out["n_windows"] = counts
    return out
