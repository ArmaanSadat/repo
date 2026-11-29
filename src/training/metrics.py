"""Metrics. Convention: spoof = positive class (y=1); higher score = more likely spoof.

EER is symmetric in the class roles, so it is directly comparable with ASVspoof-style numbers.
t-DCF is NOT implemented here: it needs ASV scores and the official evaluation package
(framework sec. 6). Use the organisers' scoring tools when reporting ASVspoof benchmark t-DCF.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def _both_classes(y) -> bool:
    return len(np.unique(y)) == 2


def compute_eer(y, scores) -> tuple[float, float]:
    """Return (EER, threshold at EER). NaN when only one class is present."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if not _both_classes(y):
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def bootstrap_eer_ci(y, scores, n_boot: int = 200, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI for the EER, resampling bona fide and spoof files separately.

    Files from the same speaker / source are not independent, so treat this as an optimistic
    lower bound on uncertainty and still prefer multi-seed spreads for model comparisons."""
    y, scores = np.asarray(y).astype(int), np.asarray(scores, dtype=float)
    if not _both_classes(y) or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    eers = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        eers.append(compute_eer(y[idx], scores[idx])[0])
    lo, hi = np.nanpercentile(eers, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def fit_platt(y, logits) -> dict | None:
    """Platt scaling on DEV logits -> probabilities. Returns None if not fittable."""
    y, logits = np.asarray(y), np.asarray(logits, dtype=float).reshape(-1, 1)
    if not _both_classes(y):
        return None
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logits, y)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])}


def expected_calibration_error(y, probs, bins: int = 10) -> float:
    y, probs = np.asarray(y), np.asarray(probs, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs > lo) & (probs <= hi) if lo > 0 else (probs >= lo) & (probs <= hi)
        if m.any():
            ece += m.mean() * abs(y[m].mean() - probs[m].mean())
    return float(ece)


def full_metrics(y, scores, threshold: float, calibration: dict | None = None) -> dict:
    """Class-sensitive metrics at a FIXED threshold (chosen on dev data, never on this set)."""
    y, scores = np.asarray(y).astype(int), np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int)
    eer, eer_thr = compute_eer(y, scores)
    out = {
        "n": int(len(y)), "n_bonafide": int((y == 0).sum()), "n_spoof": int((y == 1).sum()),
        "spoof_fraction": float(y.mean()) if len(y) else float("nan"),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if _both_classes(y) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)) if _both_classes(y) else float("nan"),
        "eer": eer, "eer_threshold_on_this_set": eer_thr,
    }
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    if calibration:
        probs = sigmoid(calibration["a"] * scores + calibration["b"])
        out["ece"] = expected_calibration_error(y, probs)
    return out


def error_table(df: pd.DataFrame, threshold: float, by: list[str]) -> pd.DataFrame:
    """Per-group error analysis (framework sec. 6): group by generator, language, dataset, ..."""
    d = df.copy()
    d["pred"] = (d["score"] >= threshold).astype(int)
    d["err"] = (d["pred"] != d["y"]).astype(int)
    rows = []
    for key, g in d.groupby(by, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        pos, neg = g[g["y"] == 1], g[g["y"] == 0]
        rows.append({**dict(zip(by, key)), "n": len(g), "n_spoof": len(pos), "n_bonafide": len(neg),
                     "error_rate": g["err"].mean(),
                     "miss_rate_spoof": (pos["pred"] == 0).mean() if len(pos) else np.nan,
                     "false_alarm_bonafide": (neg["pred"] == 1).mean() if len(neg) else np.nan})
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False)
