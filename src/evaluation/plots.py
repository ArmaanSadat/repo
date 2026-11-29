"""Matplotlib figures (headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402


def plot_roc(y, scores, path, title=""):
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, scores)
        ax.plot(fpr, tpr, lw=2)
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate (bona fide flagged)", ylabel="True positive rate (spoof caught)", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(m: dict, path, title=""):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["bona fide", "spoof"], yticklabels=["bona fide", "spoof"],
           xlabel="predicted", ylabel="actual", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_score_hist(y, scores, threshold, path, title=""):
    y, scores = np.asarray(y), np.asarray(scores)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for cls, name in ((0, "bona fide"), (1, "spoof")):
        if (y == cls).any():
            ax.hist(scores[y == cls], bins=30, alpha=0.6, label=name)
    ax.axvline(threshold, color="k", ls="--", lw=1, label="threshold (from dev)")
    ax.set(xlabel="logit score", ylabel="files", title=title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
