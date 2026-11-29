"""Exp C without WaveFake: held-out attacks inside ASVspoof 2019 LA.
Train/dev attacks are A01-A06; eval adds A07-A19 (A16 = A04 and A19 = A06 re-appear). We split the official eval
partition into test_seen (A16, A19) and test_unseen (A07-A15, A17, A18). Bona fide eval clips are shared by both
test sets (evaluation only - no leakage into train/dev) so EER is defined for each.
Usage: python scripts/make_attack_split.py --manifest data/manifest.csv --out data/manifest_attacks.csv
"""
import argparse, pandas as pd
SEEN = {"A16", "A19"}
ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); df = pd.read_csv(a.manifest, dtype=str, keep_default_na=False)
la_eval = (df.dataset == "ASVspoof2019_LA") & (df.partition == "eval")
ev = df[la_eval]; rest = df[~la_eval]
bona = ev[ev.label == "bonafide"]; spoof = ev[ev.label == "spoof"]
seen = pd.concat([bona, spoof[spoof.generator_id.isin(SEEN)]]).assign(partition="test_seen")
unseen = pd.concat([bona, spoof[~spoof.generator_id.isin(SEEN)]]).assign(partition="test_unseen")
out = pd.concat([rest, seen, unseen], ignore_index=True); out.to_csv(a.out, index=False)
print(out.groupby(["partition", "label"]).size())
