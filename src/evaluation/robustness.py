"""Robustness experiment D: corrupted COPIES of held-out test audio (originals untouched).

  python -m src.evaluation.robustness --ckpt experiments/expA/best.pt --manifest data/manifest.csv \
      --filter dataset=ASVspoof2019_LA partition=eval --max-files 2000 \
      --work data/robustness --out experiments/expA/robustness

Clean results stay separate from corrupted results. The threshold is the dev-chosen one from the
checkpoint (it is NOT re-tuned per condition), so the table shows how a deployed detector degrades.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

from ..data.manifest import load_manifest, select
from ..evaluation.evaluate import parse_filter
from ..evaluation.plots import plt  # headless matplotlib
from ..models.checkpoint import load_checkpoint
from ..preprocessing.audio import load_audio
from ..preprocessing.augment import ROBUST_CONDITIONS, available_conditions
from ..training.dataset import score_manifest
from ..training.metrics import full_metrics
from ..training.train import pick_device
from ..utils import to_builtin


def make_corrupted_copies(df: pd.DataFrame, condition: str, work_dir: Path, sr: int, seed: int = 0) -> pd.DataFrame:
    fn = ROBUST_CONDITIONS[condition]
    out_dir = Path(work_dir) / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        rng = np.random.default_rng(seed * 1_000_003 + i)
        wav, _ = load_audio(r.audio_path, sr)
        cor = fn(wav, sr, rng)
        if cor is None:
            raise RuntimeError(f"condition {condition} unavailable (ffmpeg missing?)")
        p = out_dir / f"{i:07d}.wav"
        sf.write(str(p), np.clip(cor.numpy(), -1, 1), sr, subtype="PCM_16")
        rows.append(str(p))
    out = df.reset_index(drop=True).copy()
    out["original_audio_path"] = out["audio_path"]
    out["audio_path"] = rows
    out["condition"] = condition
    return out


def run_robustness(model, ckpt: dict, df: pd.DataFrame, device, work_dir, out_dir, conditions=None,
                   num_workers: int = 0) -> pd.DataFrame:
    cfg = ckpt["cfg"]
    sr = cfg["audio"]["sample_rate"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conditions = conditions or available_conditions()
    rows = []
    clean = score_manifest(model, df, cfg, device, num_workers=num_workers)
    rows.append({"condition": "clean", **full_metrics(clean["y"], clean["score"], ckpt["threshold"], ckpt.get("calibration"))})
    for c in conditions:
        cor = make_corrupted_copies(df, c, Path(work_dir), sr)
        sc = score_manifest(model, cor, cfg, device, num_workers=num_workers)
        sc.to_csv(out_dir / f"scores_{c}.csv", index=False)
        rows.append({"condition": c, **full_metrics(sc["y"], sc["score"], ckpt["threshold"], ckpt.get("calibration"))})
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "robustness.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(tab["condition"], tab["eer"])
    ax.axhline(float(tab.loc[tab["condition"] == "clean", "eer"].iloc[0]), color="k", ls="--", lw=1, label="clean")
    ax.set(ylabel="EER", title="Robustness: EER by condition (threshold fixed from dev)")
    ax.tick_params(axis="x", rotation=40)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "robustness_eer.png", dpi=130)
    plt.close(fig)
    return tab


def stratified_subset(df: pd.DataFrame, max_files: int, seed: int = 0) -> pd.DataFrame:
    """Up to ``max_files`` rows, split evenly between classes (0 = keep everything)."""
    if not max_files or len(df) <= max_files:
        return df.reset_index(drop=True)
    return pd.concat([g.sample(min(len(g), max_files // 2), random_state=seed)
                      for _, g in df.groupby("label")]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--filter", nargs="*", default=[])
    ap.add_argument("--max-files", type=int, default=0, help="stratified-random subset (0 = all)")
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--work", default="data/robustness")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = pick_device()
    model, ckpt = load_checkpoint(a.ckpt, device)
    df = select(load_manifest(a.manifest), parse_filter(a.filter))
    df = stratified_subset(df, a.max_files)
    tab = run_robustness(model, ckpt, df, device, a.work, a.out, a.conditions)
    print(tab[["condition", "eer", "roc_auc", "accuracy", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
