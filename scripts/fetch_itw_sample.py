"""Download a stratified random SAMPLE of In-the-Wild straight from the 8 GB zip on Hugging Face (HTTP range reads),
for low-resource runs. Produces <out>/release_in_the_wild/{meta.csv, *.wav} that adapters.in_the_wild() reads.
Usage: python scripts/fetch_itw_sample.py --out ~/ds/ITW --per-class 300 [--resume]
Third-party-hosted copy of the Fraunhofer dataset (licence discrepancy: see docs/DATASETS.md). Evaluation only."""
import argparse, io, random, zipfile, pandas as pd, time
from pathlib import Path
from huggingface_hub import HfFileSystem
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--per-class", type=int, default=300)
ap.add_argument("--seed", type=int, default=1337); ap.add_argument("--budget-s", type=int, default=150)
a = ap.parse_args(); t0 = time.time()
out = Path(a.out).expanduser() / "release_in_the_wild"; out.mkdir(parents=True, exist_ok=True)
z = zipfile.ZipFile(HfFileSystem().open("datasets/mueller91/In-The-Wild/release_in_the_wild.zip", "rb"))
names = {Path(n).name: n for n in z.namelist() if n.endswith(".wav")}
meta = pd.read_csv(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith("meta.csv")))))
meta.columns = [c.strip().lower() for c in meta.columns]
meta["lab"] = meta["label"].str.strip().str.lower().str.replace("-", "")
samp = pd.concat([g.sample(min(a.per_class, len(g)), random_state=a.seed) for _, g in meta.groupby("lab")]).sample(frac=1, random_state=a.seed)
done = 0; keep = []
for _, r in samp.iterrows():
    p = out / r["file"]
    if not p.exists():
        if time.time() - t0 > a.budget_s: break
        p.write_bytes(z.read(names[r["file"]]))
    keep.append(r[["file", "speaker", "label"]]); done += 1
pd.DataFrame(keep).to_csv(out / "meta.csv", index=False)
print(f"{done}/{len(samp)} files ready", flush=True)
