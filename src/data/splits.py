"""Leakage-safe split construction and verification (framework section 3).

Rules enforced here:
  * splits are made on *groups* (source utterances), never on individual rows, so a real
    clip and the fakes generated from it cannot straddle train and test;
  * splitting is deterministic: groups are sorted, then permuted by a seeded RNG, so the
    same seed gives the same split regardless of row order;
  * held-out generators never appear in train / dev.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .manifest import load_manifest, save_manifest


def assign_group_partitions(
    df: pd.DataFrame,
    group_col: str = "source_id",
    fractions: tuple[float, ...] = (0.7, 0.15, 0.15),
    names: tuple[str, ...] = ("train", "dev", "test"),
    seed: int = 1337,
) -> pd.DataFrame:
    """Assign whole groups to partitions. Returns a copy with ``partition`` overwritten."""
    if len(fractions) != len(names) or abs(sum(fractions) - 1) > 1e-6:
        raise ValueError("fractions must sum to 1 and match names")
    groups = np.array(sorted(df[group_col].unique()))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(groups))
    groups = groups[perm]
    bounds = np.round(np.cumsum(fractions) * len(groups)).astype(int)
    mapping: dict[str, str] = {}
    start = 0
    for name, end in zip(names, bounds):
        for g in groups[start:end]:
            mapping[g] = name
        start = end
    out = df.copy()
    out["partition"] = out[group_col].map(mapping)
    return out


def generator_holdout_split(
    df: pd.DataFrame,
    holdout_generators: list[str],
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 1337,
    group_col: str = "source_id",
) -> pd.DataFrame:
    """Experiment C split: reserve generator(s) entirely for testing.

    1. Groups are split train / dev / test.
    2. Test groups are halved: half -> ``test_seen`` (bona fide + spoof from generators the
       model trained on), half -> ``test_unseen`` (bona fide + spoof from held-out generators).
    3. Held-out-generator clips are dropped from train / dev; seen-generator clips from
       ``test_unseen`` groups and held-out clips from ``test_seen`` groups are dropped so no
       source utterance is shared between train and either test set.
    """
    hold = set(holdout_generators)
    unknown = hold - set(df["generator_id"].unique())
    if unknown:
        raise ValueError(f"held-out generators not present in manifest: {sorted(unknown)}")
    out = assign_group_partitions(df, group_col, fractions, ("train", "dev", "test"), seed)

    test_groups = np.array(sorted(out.loc[out["partition"] == "test", group_col].unique()))
    rng = np.random.default_rng(seed + 1)
    perm = rng.permutation(len(test_groups))
    half = len(test_groups) // 2
    unseen_groups = set(test_groups[perm[:half]])

    is_hold = out["generator_id"].isin(hold)
    in_test = out["partition"] == "test"
    in_unseen_group = out[group_col].isin(unseen_groups)

    keep = pd.Series(True, index=out.index)
    keep &= ~(is_hold & out["partition"].isin(["train", "dev"]))
    keep &= ~(in_test & is_hold & ~in_unseen_group)             # held-out fakes only in unseen groups
    keep &= ~(in_test & in_unseen_group & (out["label"] == "spoof") & ~is_hold)
    out = out[keep].copy()
    out.loc[out["partition"] == "test", "partition"] = np.where(
        out.loc[out["partition"] == "test", group_col].isin(unseen_groups), "test_unseen", "test_seen"
    )
    return out.reset_index(drop=True)


def check_leakage(
    df: pd.DataFrame,
    group_cols: tuple[str, ...] = ("source_id",),
    partitions: tuple[str, ...] | None = None,
    holdout_generators: list[str] | None = None,
    strict: bool = True,
) -> dict:
    """Verify groups are disjoint across partitions (and held-out generators are absent from
    training partitions). Raises AssertionError when ``strict``."""
    parts = partitions or tuple(sorted(df["partition"].unique()))
    report: dict = {"overlaps": {}, "holdout_in_training": 0}
    for col in group_cols:
        sets = {
            p: set(df.loc[df["partition"] == p, col]) - {""} for p in parts
        }
        for i, a in enumerate(parts):
            for b in parts[i + 1:]:
                n = len(sets[a] & sets[b])
                if n:
                    report["overlaps"][f"{col}:{a}&{b}"] = n
    if holdout_generators:
        bad = df[df["generator_id"].isin(holdout_generators) & df["partition"].isin(["train", "dev"])]
        report["holdout_in_training"] = len(bad)
    ok = not report["overlaps"] and report["holdout_in_training"] == 0
    report["ok"] = ok
    if strict and not ok:
        raise AssertionError(f"leakage detected: {report}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Create a generator-held-out split manifest")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", default="WaveFake", help="dataset to split (others are kept as-is)")
    ap.add_argument("--holdout", required=True, help="comma-separated generator_id values")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load_manifest(a.manifest)
    sub = df[df["dataset"] == a.dataset]
    rest = df[df["dataset"] != a.dataset]
    hold = [g for g in a.holdout.split(",") if g]
    split = generator_holdout_split(sub, hold, seed=a.seed)
    check_leakage(split, holdout_generators=hold)
    out = pd.concat([rest, split], ignore_index=True)
    save_manifest(out, a.out)
    print(split.groupby(["partition", "label"]).size())
    print("leakage check passed ->", a.out)


if __name__ == "__main__":
    main()
