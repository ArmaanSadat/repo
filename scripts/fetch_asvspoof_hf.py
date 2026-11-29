"""Rebuild the official ASVspoof 2019 LA folder layout from the Hugging Face mirror Bisher/ASVspoof_2019_LA.

Use this when you cannot register for / download the official release (or WaveFake). The mirror keeps the
official partitions (train 25,380 / validation=dev 24,844 / test=eval 71,237) and attack ids (system_id A01..A19).
It is a THIRD-PARTY copy: record its URL, download date and licence (ODC-By per the official DataShare record)
in the report, and prefer the official release if you obtain it.

Usage:  python scripts/fetch_asvspoof_hf.py --out ~/datasets/ASVspoof2019 [--limit-per-split N]
Result: <out>/LA/ASVspoof2019_LA_{train,dev,eval}/flac/*.flac and ASVspoof2019_LA_cm_protocols/*.txt,
        so  python -m src.data.build_manifest --asvspoof <out>/LA ...  works unchanged.
Requires: pip install huggingface_hub pyarrow soundfile   (about 7.5 GB download)
"""
import argparse, io
from pathlib import Path
import pyarrow.parquet as pq, soundfile as sf

REPO = "Bisher/ASVspoof_2019_LA"
SPLITS = {"train": ("train", "ASVspoof2019.LA.cm.train.trn.txt", "ASVspoof2019_LA_train"),
          "validation": ("dev", "ASVspoof2019.LA.cm.dev.trl.txt", "ASVspoof2019_LA_dev"),
          "test": ("eval", "ASVspoof2019.LA.cm.eval.trl.txt", "ASVspoof2019_LA_eval")}

def export_remote(split, part, proto_name, audio_dir, root, stride, repo=REPO):
    """Read only every `stride`-th parquet row group over HTTP (row groups are 100 rows, attacks are mixed)."""
    from huggingface_hub import HfFileSystem
    pf = pq.ParquetFile(HfFileSystem().open(f"datasets/{repo}/data/{split}-00000-of-00001.parquet", "rb"))
    (root / audio_dir / "flac").mkdir(parents=True, exist_ok=True)
    proto_dir = root / "ASVspoof2019_LA_cm_protocols"; proto_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(proto_dir / proto_name, "w") as proto:
        for g in range(0, pf.num_row_groups, stride):
            for r in pf.read_row_group(g).to_pylist():
                utt = r["audio_file_name"]; sysid = r["system_id"] or "-"
                key = "bonafide" if r["key"] in (0, "bonafide") else "spoof"
                data, sr = sf.read(io.BytesIO(r["audio"]["bytes"]))
                sf.write(root / audio_dir / "flac" / f"{utt}.flac", data, sr, format="FLAC")
                proto.write(f"{r['speaker_id']} {utt} - {sysid} {key}\n"); n += 1
    return n

def export(parquet_path, part, proto_name, audio_dir, root, limit=0, keep=1.0, seed=1337):
    import random; rng = random.Random(seed)
    (root / audio_dir / "flac").mkdir(parents=True, exist_ok=True)
    proto_dir = root / "ASVspoof2019_LA_cm_protocols"; proto_dir.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(parquet_path); n = 0
    with open(proto_dir / proto_name, "w") as proto:
        for batch in pf.iter_batches(batch_size=64):
            for r in batch.to_pylist():
                if keep < 1.0 and rng.random() > keep: continue
                utt = r["audio_file_name"]; sysid = r["system_id"] or "-"
                key = "bonafide" if r["key"] in (0, "bonafide") else "spoof"
                a = r["audio"]
                data, sr = sf.read(io.BytesIO(a["bytes"]))
                sf.write(root / audio_dir / "flac" / f"{utt}.flac", data, sr, format="FLAC")
                proto.write(f"{r['speaker_id']} {utt} - {sysid} {key}\n"); n += 1
                if limit and n >= limit: return n
    return n

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--limit-per-split", type=int, default=0); ap.add_argument("--keep-frac", type=float, default=1.0, help="random fraction of rows to export (for low-resource runs)"); ap.add_argument("--remote-stride", type=int, default=0, help="read every Nth row group over HTTP instead of downloading the file"); ap.add_argument("--splits", default="train,validation,test"); ap.add_argument("--delete-parquet", action="store_true"); ap.add_argument("--repo", default=REPO)
    ap.add_argument("--local-parquet-dir", help="use already-downloaded data/<split>-*.parquet files (testing)")
    a = ap.parse_args(); root = Path(a.out).expanduser() / "LA"
    from glob import glob
    for split, (part, proto, adir) in SPLITS.items():
        if split not in a.splits.split(','): continue
        if a.remote_stride:
            print(part, export_remote(split, part, proto, adir, root, a.remote_stride, a.repo), "utterances", flush=True); continue
        if a.local_parquet_dir: files = sorted(glob(f"{a.local_parquet_dir}/{split}-*.parquet"))
        else:
            from huggingface_hub import snapshot_download
            d = snapshot_download(a.repo, repo_type="dataset", allow_patterns=[f"data/{split}-*"])
            files = sorted(glob(f"{d}/data/{split}-*.parquet"))
        n = 0
        for f in files:
            n += export(f, part, proto, adir, root, a.limit_per_split, a.keep_frac)  # one file per split in this mirror
        print(part, n, "utterances", flush=True)
        if a.delete_parquet and not a.local_parquet_dir:
            import os
            for f in files: os.remove(os.path.realpath(f))
