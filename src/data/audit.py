"""Dataset audit (Phase 3): class / duration / sample-rate statistics, corrupt and duplicate
files, cross-partition leakage, simple shortcut probes, example waveform + log-Mel plots.

  python -m src.data.audit --manifest data/manifest.csv --out reports/audit [--hash] [--sample 2000]

The shortcut probe computes, per corpus, how well trivial recording properties (duration,
level, leading silence, sample rate) separate bona fide from spoof. An AUC far from 0.5 means a
model could "cheat" on that cue, so results on that corpus need a caveat.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from ..preprocessing.audio import AudioLoadError, load_audio  # noqa: E402
from ..preprocessing.features import Frontend  # noqa: E402
from ..utils import load_config  # noqa: E402
from .manifest import add_audio_info, load_manifest, validate_manifest  # noqa: E402
from .splits import check_leakage  # noqa: E402


def file_hash(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clip_features(path: str, sr: int = 16000) -> dict:
    wav, orig_sr = load_audio(path, sr)
    x = wav.numpy()
    frame = int(0.025 * sr)
    n = len(x) // frame
    frames = x[: n * frame].reshape(n, frame) if n else x[None]
    fdb = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-8)
    active = fdb > (fdb.max() - 40)
    lead = int(np.argmax(active)) * frame / sr if active.any() else 0.0
    return {
        "duration_s": len(x) / sr,
        "rms_db": float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-8)),
        "peak": float(np.abs(x).max()),
        "leading_silence_s": lead,
        "silence_ratio": float((~active).mean()),
        "orig_sr": orig_sr,
    }


def shortcut_probe(df: pd.DataFrame, sample: int = 2000, seed: int = 0) -> pd.DataFrame:
    rows = []
    for ds, g in df.groupby("dataset"):
        if g["y"].nunique() < 2:
            continue
        g = pd.concat([s.sample(min(len(s), sample // 2), random_state=seed) for _, s in g.groupby("y")])
        feats = []
        for p in g["audio_path"]:
            try:
                feats.append(clip_features(p))
            except (AudioLoadError, OSError):
                feats.append({})
        f = pd.DataFrame(feats)
        for col in f.columns:
            ok = f[col].notna().to_numpy()
            if ok.sum() > 20 and f.loc[ok, col].nunique() > 1 and g["y"].to_numpy()[ok].min() != g["y"].to_numpy()[ok].max():
                auc = roc_auc_score(g["y"].to_numpy()[ok], f.loc[ok, col])
                rows.append({"dataset": ds, "feature": col, "auc_vs_spoof": auc,
                             "flag": "SHORTCUT RISK" if abs(auc - 0.5) > 0.2 else ""})
    return pd.DataFrame(rows)


def plot_examples(df: pd.DataFrame, out_dir: Path, n_per_class: int = 3, seed: int = 0) -> None:
    cfg = load_config()
    fe = Frontend(cfg["features"], cfg["audio"]["sample_rate"])
    sr = cfg["audio"]["sample_rate"]
    for ds, g in df.groupby("dataset"):
        picks = [g[g["label"] == lab].sample(min(n_per_class, (g["label"] == lab).sum()), random_state=seed)
                 for lab in ("bonafide", "spoof") if (g["label"] == lab).any()]
        if not picks:
            continue
        sel = pd.concat(picks)
        fig, axes = plt.subplots(2, len(sel), figsize=(3.2 * len(sel), 5), squeeze=False)
        for j, r in enumerate(sel.itertuples()):
            try:
                wav, _ = load_audio(r.audio_path, sr)
            except AudioLoadError:
                continue
            wav = wav[: 4 * sr]
            axes[0, j].plot(np.arange(len(wav)) / sr, wav.numpy(), lw=0.5)
            axes[0, j].set_title(f"{r.label} {r.generator_id}".strip(), fontsize=8)
            with torch.no_grad():
                m = fe(wav[None])[0, 0].numpy()
            axes[1, j].imshow(m, origin="lower", aspect="auto", cmap="magma")
            axes[1, j].set_xlabel("frames")
        axes[0, 0].set_ylabel("waveform")
        axes[1, 0].set_ylabel("log-Mel bin")
        fig.suptitle(ds)
        fig.tight_layout()
        fig.savefig(out_dir / f"examples_{ds}.png", dpi=120)
        plt.close(fig)


def audit(df: pd.DataFrame, out_dir: str | Path, do_hash: bool = False, sample: int = 2000,
          group_cols=("source_id",)) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Dataset audit", ""]
    problems = validate_manifest(df, check_files=True)
    lines += ["## Manifest validation", *(f"- {p}" for p in problems), "" if problems else "- no problems found", ""]

    if "decode_error" not in df.columns or df["duration"].isna().all():
        df = add_audio_info(df)
    bad = df[df.get("decode_error", "") != ""] if "decode_error" in df else df.iloc[0:0]
    lines += [f"## Unreadable files: {len(bad)}"]
    if len(bad):
        bad[["audio_path", "decode_error"]].to_csv(out / "corrupt_files.csv", index=False)
        lines.append("see corrupt_files.csv")
    df = df[~df.index.isin(bad.index)].copy()
    df["y"] = (df["label"] == "spoof").astype(int)

    cls = df.groupby(["dataset", "partition", "label"]).size().unstack(fill_value=0)
    cls.to_csv(out / "class_distribution.csv")
    lines += ["", "## Class distribution (natural, unbalanced)", "```", cls.to_string(), "```"]
    if "generator_id" in df:
        gen = df[df["generator_id"] != ""].groupby(["dataset", "generator_id", "partition"]).size()
        gen.to_csv(out / "generator_distribution.csv")
    dur = df.groupby(["dataset", "label"])["duration"].describe()
    dur.to_csv(out / "duration_stats.csv")
    lines += ["", "## Duration (s)", "```", dur.round(2).to_string(), "```"]
    sr = df.groupby(["dataset", "sample_rate"]).size()
    sr.to_csv(out / "sample_rate_counts.csv")
    lines += ["", "## Sample rates", "```", sr.to_string(), "```"]

    miss = {c: int((df[c] == "").sum()) for c in ("speaker_id", "source_id", "generator_id", "language")}
    lines += ["", "## Missing metadata (empty values)", *(f"- {k}: {v}" for k, v in miss.items())]

    leak = check_leakage(df, group_cols=group_cols, strict=False)
    lines += ["", "## Cross-partition overlap of group keys", f"- result: {leak}"]
    if (df["dataset"] == "WaveFake").any():
        lines.append("- NOTE: WaveFake uses a single speaker per language, so speaker-disjoint "
                     "splits are impossible; only source-utterance disjointness can be enforced.")

    if do_hash:
        df["md5"] = [file_hash(p) for p in df["audio_path"]]
        dups = df[df["md5"].duplicated(keep=False)].sort_values("md5")
        dups[["audio_path", "md5", "partition", "label"]].to_csv(out / "duplicate_files.csv", index=False)
        cross = dups.groupby("md5")["partition"].nunique()
        lines += ["", f"## Exact duplicates: {len(dups)} files in {dups['md5'].nunique()} groups; "
                      f"{int((cross > 1).sum())} groups span several partitions"]

    sp = shortcut_probe(df, sample)
    if len(sp):
        sp.to_csv(out / "shortcut_probe.csv", index=False)
        lines += ["", "## Shortcut probe (AUC of a single trivial feature vs spoof label; 0.5 = no cue)",
                  "```", sp.round(3).to_string(index=False), "```"]
    plot_examples(df, out)
    lines += ["", "Example waveform / log-Mel plots: examples_<dataset>.png"]
    report = "\n".join(lines)
    (out / "audit_report.md").write_text(report)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="reports/audit")
    ap.add_argument("--hash", action="store_true", help="md5 every file to find exact duplicates")
    ap.add_argument("--sample", type=int, default=2000, help="files per corpus for the shortcut probe")
    a = ap.parse_args()
    print(audit(load_manifest(a.manifest), a.out, a.hash, a.sample))


if __name__ == "__main__":
    main()
