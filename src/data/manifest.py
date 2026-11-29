"""Unified metadata manifest (framework section 3).

Every corpus is converted into the same table by a dataset adapter. Training, evaluation
and the audit scripts only ever see this table, so label semantics, partitions and
provenance are explicit and reproducible.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

COLUMNS = [
    "audio_path",      # path to the original audio file
    "dataset",         # ASVspoof2019_LA / WaveFake / InTheWild / MLAAD / Synthetic
    "label",           # bonafide | spoof
    "original_label",  # label exactly as the source corpus wrote it
    "speaker_id",
    "source_id",       # original utterance / source recording (leakage group key)
    "generator_id",    # TTS / VC system where known, "" otherwise
    "language",
    "partition",       # train | dev | eval | test | test_seen | test_unseen | external | unassigned
    "sample_rate",
    "channels",
    "duration",
    "license",
    "provenance",
]
NUMERIC = ["sample_rate", "channels", "duration"]
LABELS = ("bonafide", "spoof")
PARTITIONS = (
    "train", "dev", "eval", "test", "test_seen", "test_unseen", "external", "unassigned",
)


def make_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = np.nan if c in NUMERIC else ""
    extra = [c for c in df.columns if c not in COLUMNS]
    df = df[COLUMNS + extra]
    for c in COLUMNS:
        if c not in NUMERIC:
            df[c] = df[c].fillna("").astype(str)
    return df.reset_index(drop=True)


def save_manifest(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["y"], errors="ignore").to_csv(path, index=False)


def load_manifest(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = ""
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["y"] = (df["label"] == "spoof").astype(int)  # spoof = positive class
    return df


def validate_manifest(df: pd.DataFrame, check_files: bool = False) -> list[str]:
    """Return a list of human-readable problems (empty list = manifest is usable)."""
    problems: list[str] = []
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        problems.append(f"missing columns: {missing}")
        return problems
    bad = sorted(set(df["label"]) - set(LABELS))
    if bad:
        problems.append(f"invalid label values: {bad}")
    bad = sorted(set(df["partition"]) - set(PARTITIONS))
    if bad:
        problems.append(f"invalid partition values: {bad}")
    if (df["audio_path"] == "").any():
        problems.append("empty audio_path values")
    dup = int(df["audio_path"].duplicated().sum())
    if dup:
        problems.append(f"{dup} duplicated audio_path rows")
    if (df["dataset"] == "").any():
        problems.append("empty dataset values")
    if check_files:
        absent = [p for p in df["audio_path"] if not Path(p).is_file()]
        if absent:
            problems.append(f"{len(absent)} files not found (first: {absent[0]})")
    return problems


def select(df: pd.DataFrame, filt: dict | None, exclude: dict | None = None) -> pd.DataFrame:
    """Filter rows by ``{column: value-or-list}``; all conditions are AND-ed."""
    out = df
    for key, vals in (filt or {}).items():
        if key not in out.columns:
            raise KeyError(f"filter column {key!r} not in manifest")
        vals = vals if isinstance(vals, (list, tuple, set)) else [vals]
        out = out[out[key].isin(vals)]
    for key, vals in (exclude or {}).items():
        vals = vals if isinstance(vals, (list, tuple, set)) else [vals]
        out = out[~out[key].isin(vals)]
    return out.reset_index(drop=True)


def _info(path: str) -> tuple[float, float, float, str]:
    try:
        i = sf.info(path)
        return float(i.samplerate), float(i.channels), float(i.duration), ""
    except Exception as e:  # noqa: BLE001 - record any decode failure
        return np.nan, np.nan, np.nan, f"{type(e).__name__}: {e}"[:200]


def add_audio_info(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    """Fill sample_rate / channels / duration; record unreadable files in ``decode_error``."""
    df = df.copy()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_info, df["audio_path"].tolist()))
    df["sample_rate"] = [r[0] for r in res]
    df["channels"] = [r[1] for r in res]
    df["duration"] = [r[2] for r in res]
    df["decode_error"] = [r[3] for r in res]
    return df
