"""Build the unified manifest from locally downloaded corpora.

Example:
  python -m src.data.build_manifest \
      --asvspoof /data/ASVspoof2019/LA \
      --wavefake /data/WaveFake/generated_audio --ljspeech /data/LJSpeech-1.1/wavs \
      --wavefake-split 0.7,0.15,0.15 \
      --itw /data/release_in_the_wild \
      --out data/manifest.csv --audio-info

In-the-Wild is always written with partition=external. WaveFake partitions are assigned
by *source utterance group* with a fixed seed (reproducible). For the generator-held-out
experiment, run ``python -m src.data.splits`` afterwards.
"""
from __future__ import annotations

import argparse

import pandas as pd

from . import adapters
from .manifest import add_audio_info, save_manifest, validate_manifest
from .splits import assign_group_partitions, check_leakage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--asvspoof", help="extracted ASVspoof 2019 LA folder")
    ap.add_argument("--wavefake", help="WaveFake generated_audio folder")
    ap.add_argument("--ljspeech", help="LJSpeech wavs folder (real counterparts)")
    ap.add_argument("--jsut", help="JSUT wavs folder (real counterparts)")
    ap.add_argument("--wavefake-split", default="0.7,0.15,0.15", help="train,dev,test fractions")
    ap.add_argument("--itw", help="In-the-Wild release folder (meta.csv)")
    ap.add_argument("--mlaad-fake", help="MLAAD fake root (optional extension)")
    ap.add_argument("--mlaad-real", help="MLAAD real root (optional)")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--audio-info", action="store_true", help="read sample rate/channels/duration (slow on big corpora)")
    ap.add_argument("--out", default="data/manifest.csv")
    a = ap.parse_args()

    parts: list[pd.DataFrame] = []
    if a.asvspoof:
        parts.append(adapters.asvspoof2019_la(a.asvspoof))
    if a.wavefake:
        wf = pd.concat(
            [adapters.wavefake_generated(a.wavefake), adapters.wavefake_real(a.ljspeech, a.jsut)],
            ignore_index=True,
        )
        fr = tuple(float(x) for x in a.wavefake_split.split(","))
        wf = assign_group_partitions(wf, "source_id", fr, ("train", "dev", "test"), a.seed)
        check_leakage(wf, ("source_id",))
        parts.append(wf)
    if a.itw:
        parts.append(adapters.in_the_wild(a.itw))
    if a.mlaad_fake:
        parts.append(adapters.mlaad(a.mlaad_fake, a.mlaad_real))
    if not parts:
        ap.error("give at least one corpus")

    df = pd.concat(parts, ignore_index=True)
    if a.audio_info:
        df = add_audio_info(df)
    problems = validate_manifest(df, check_files=True)
    save_manifest(df, a.out)
    print(df.groupby(["dataset", "partition", "label"]).size().to_string())
    print("\nmanifest written to", a.out)
    if problems:
        print("\nWARNINGS:")
        for p in problems:
            print(" -", p)


if __name__ == "__main__":
    main()
