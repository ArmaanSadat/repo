"""Aggregate finished experiments into report-ready Markdown tables.

  python -m src.evaluation.report --root experiments --out reports/results_summary.md

Scans ``<root>/**/results.json`` (written by ``src.training.train``) and ``ablation_summary.csv``
(written by ``src.evaluation.ablation``). Numbers are copied, never recomputed or rounded away, so
the report cannot drift from the run artefacts. Runs trained on the synthetic stand-in corpus are
labelled and must not be quoted as research results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _fmt(v, d=4) -> str:
    return "—" if v is None or (isinstance(v, float) and v != v) else f"{v:.{d}f}"


def collect(root: str | Path) -> pd.DataFrame:
    rows = []
    for p in sorted(Path(root).rglob("results.json")):
        r = json.loads(p.read_text())
        synthetic = str(r.get("experiment", "")).startswith("smoke") or "synthetic" in str(r.get("experiment", ""))
        for name, m in r.get("tests", {}).items():
            if "eer" not in m:
                continue
            ci = m.get("eer_ci95")
            rows.append({
                "run": str(p.parent.relative_to(root)), "experiment": r.get("experiment"), "model": r.get("model"),
                "seed": r.get("seed"), "test_set": name, "n": m["n"], "spoof_frac": m["spoof_fraction"],
                "EER": m["eer"], "EER_95CI": f"[{_fmt(ci[0], 3)}, {_fmt(ci[1], 3)}]" if ci else "—",
                "AUC": m["roc_auc"], "bal_acc": m["balanced_accuracy"], "F1": m["f1"],
                "recall(spoof)": m["recall"], "precision": m["precision"], "ECE": m.get("ece"),
                "SYNTHETIC": synthetic,
            })
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, root: str | Path) -> str:
    out = ["# Results summary (auto-generated)", "",
           "Thresholds are the dev-chosen values frozen in each checkpoint. EER CIs are bootstrap over files and "
           "are optimistic (files from one speaker/source are correlated).", ""]
    if df.empty:
        return "\n".join(out + ["_No results.json files found._"])
    if df["SYNTHETIC"].any():
        out += ["> **Rows marked SYNTHETIC come from the stand-in corpus and verify plumbing only - never cite them "
                "as detection performance.**", ""]
    cols = ["run", "test_set", "model", "seed", "n", "EER", "EER_95CI", "AUC", "bal_acc", "F1", "recall(spoof)", "ECE", "SYNTHETIC"]
    t = df[cols].copy()
    for c in ("EER", "AUC", "bal_acc", "F1", "recall(spoof)", "ECE"):
        t[c] = t[c].map(_fmt)
    out.append(t.to_markdown(index=False))
    for ab in sorted(Path(root).rglob("ablation_summary.csv")):
        out += ["", f"## Ablation: {ab.parent.relative_to(root)}", "",
                pd.read_csv(ab).round(4).to_markdown(index=False),
                "", "A hybrid model counts as better only if its mean EER beats the CNN baseline by more than the seed std."]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--out", default="reports/results_summary.md")
    a = ap.parse_args()
    md = to_markdown(collect(a.root), a.root)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
