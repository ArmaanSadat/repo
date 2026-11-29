"""Dataset adapters: one function per corpus, each returning rows in the manifest schema.

LAYOUT STATUS (updated 9 Nov 2026):
  * ASVspoof 2019 LA protocol/folder names are based on the official protocol files; the registered
    archive has not yet been obtained or inspected.
  * WaveFake - the Zenodo record (5642694) and GitHub repo were confirmed; the per-generator folder
    names and the "_gen.wav" suffix were NOT confirmed (the README does not document them).
    The adapter takes generator_id from the folder name, whatever it is.
  * In-the-Wild - verified in the downloaded release_in_the_wild.zip: meta.csv columns are
    file/speaker/label; labels are "spoof" and "bona-fide"; 31,779 WAV rows match the metadata.
    Hugging Face archive metadata lists CC-BY-SA-4.0 while Fraunhofer's page lists Apache-2.0.
  * MLAAD - folder layout NOT confirmed (dataset is gated on Hugging Face).
Run ``python -m src.data.audit`` after building a manifest and compare counts against the papers.

IMPORTANT: the directory layouts below follow the public documentation of each corpus as
of writing. Corpora differ in label definitions, formats and metadata (framework sec. 2),
so every adapter raises a clear error when the expected layout is missing instead of
guessing. Run ``python -m src.data.audit`` after building a manifest and check the counts
against the dataset papers before trusting any result.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .manifest import make_frame

# License strings reflect the records used by this project. Verify terms for every archive
# received directly from an organizer before redistributing any data.
LICENSES = {
    "ASVspoof2019_LA": "record terms from registered Edinburgh DataShare package",
    "WaveFake": "CC-BY-SA-4.0 (Zenodo record 5642694)",
    "InTheWild": "CC-BY-SA-4.0 per Hugging Face archive; Fraunhofer page lists Apache-2.0",
    "MLAAD": "CC-BY-NC-4.0 (non-commercial research only)",
}


# --------------------------------------------------------------------------- ASVspoof 2019 LA
_ASV_PROTOCOLS = {
    "train": "ASVspoof2019.LA.cm.train.trn.txt",
    "dev": "ASVspoof2019.LA.cm.dev.trl.txt",
    "eval": "ASVspoof2019.LA.cm.eval.trl.txt",
}
_ASV_AUDIO_DIR = {
    "train": "ASVspoof2019_LA_train",
    "dev": "ASVspoof2019_LA_dev",
    "eval": "ASVspoof2019_LA_eval",
}


def asvspoof2019_la(root: str | Path, partitions=("train", "dev", "eval")) -> pd.DataFrame:
    """ASVspoof 2019 Logical Access (TTS / voice conversion), official partitions.

    ``root`` is the extracted ``LA`` folder (or its parent). Protocol lines have the form
    ``SPEAKER UTTERANCE - ATTACK KEY`` where KEY is ``bonafide`` or ``spoof`` and ATTACK
    is A01..A19 (or ``-`` for bona fide). Official partitions are kept untouched.
    """
    root = Path(root)
    if (root / "LA").is_dir():
        root = root / "LA"
    proto_dir = root / "ASVspoof2019_LA_cm_protocols"
    rows = []
    for part in partitions:
        proto = proto_dir / _ASV_PROTOCOLS[part]
        if not proto.is_file():
            raise FileNotFoundError(
                f"ASVspoof protocol file not found: {proto}. Expected the extracted LA "
                f"archive containing ASVspoof2019_LA_cm_protocols/."
            )
        for line in proto.read_text().splitlines():
            tok = line.split()
            if len(tok) < 5:
                continue
            speaker, utt, _, attack, key = tok[:5]
            rows.append(
                dict(
                    audio_path=str(root / _ASV_AUDIO_DIR[part] / "flac" / f"{utt}.flac"),
                    dataset="ASVspoof2019_LA",
                    label="bonafide" if key == "bonafide" else "spoof",
                    original_label=key,
                    speaker_id=speaker,
                    source_id=utt,
                    generator_id="" if attack == "-" else attack,
                    language="en",
                    partition=part,
                    license=LICENSES["ASVspoof2019_LA"],
                    provenance="ASVspoof 2019 LA official protocol: " + proto.name,
                )
            )
    return make_frame(rows)


# --------------------------------------------------------------------------- WaveFake
def _wavefake_corpus(generator_dir_name: str) -> str:
    """Source corpus implied by a generator folder name.

    WaveFake also ships a folder of text-to-speech from *Common Voice prompts* (name starts with
    ``common_voices``). Those utterances are NOT LJSpeech sentences, so they must not share
    ``ljspeech:<stem>`` group keys with real LJSpeech clips (UNVERIFIED folder name - check the
    downloaded archive).
    """
    n = generator_dir_name.lower()
    if n.startswith("jsut"):
        return "jsut"
    if n.startswith("common_voice"):
        return "commonvoice"
    return "ljspeech"


def wavefake_generated(root: str | Path) -> pd.DataFrame:
    """WaveFake generated audio: ``<root>/<generator_dir>/*.wav`` (e.g. ljspeech_melgan).

    ``source_id`` = ``<corpus>:<utterance>`` so a fake and the real clip it was generated
    from share a group key. Partitions are *not* official; assign them with
    ``splits.assign_group_partitions`` or ``splits.generator_holdout_split``.
    """
    root = Path(root)
    if (root / "generated_audio").is_dir():
        root = root / "generated_audio"
    gdirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    if not gdirs:
        raise FileNotFoundError(f"no generator sub-directories found under {root}")
    rows = []
    for gdir in gdirs:
        corpus = _wavefake_corpus(gdir.name)
        for wav in sorted(gdir.rglob("*.wav")):
            stem = wav.stem[:-4] if wav.stem.endswith("_gen") else wav.stem
            rows.append(
                dict(
                    audio_path=str(wav),
                    dataset="WaveFake",
                    label="spoof",
                    original_label="generated",
                    speaker_id=corpus,  # single speaker per language -> no speaker-disjoint split possible
                    source_id=f"{corpus}:{stem}",
                    generator_id=gdir.name,
                    language="ja" if corpus == "jsut" else "en",
                    partition="unassigned",
                    license=LICENSES["WaveFake"],
                    provenance=f"WaveFake generated_audio/{gdir.name}",
                )
            )
    return make_frame(rows)


def wavefake_real(ljspeech_dir: str | Path | None = None, jsut_dir: str | Path | None = None) -> pd.DataFrame:
    """Real counterparts (LJSpeech / JSUT) that WaveFake's fakes were generated from."""
    rows = []
    for corpus, d, lang in (("ljspeech", ljspeech_dir, "en"), ("jsut", jsut_dir, "ja")):
        if not d:
            continue
        d = Path(d)
        if not d.is_dir():
            raise FileNotFoundError(f"{corpus} directory not found: {d}")
        for wav in sorted(d.rglob("*.wav")):
            rows.append(
                dict(
                    audio_path=str(wav),
                    dataset="WaveFake",
                    label="bonafide",
                    original_label="real",
                    speaker_id=corpus,
                    source_id=f"{corpus}:{wav.stem}",
                    generator_id="",
                    language=lang,
                    partition="unassigned",
                    license=LICENSES["WaveFake"],
                    provenance=f"real {corpus} audio",
                )
            )
    return make_frame(rows)


# --------------------------------------------------------------------------- In-the-Wild
def in_the_wild(root: str | Path) -> pd.DataFrame:
    """In-the-Wild release folder containing ``meta.csv`` (file, speaker, label).

    Partition is always ``external``: this corpus is an external generalisation test and
    must not be used for training or hyper-parameter tuning.
    """
    root = Path(root)
    metas = [root / "meta.csv", root / "release_in_the_wild" / "meta.csv"]
    meta = next((m for m in metas if m.is_file()), None)
    if meta is None:
        raise FileNotFoundError(f"meta.csv not found under {root}")
    base = meta.parent
    df = pd.read_csv(meta)
    df.columns = [c.strip().lower() for c in df.columns]
    fcol = next((c for c in ("file", "filename", "path") if c in df.columns), None)
    if fcol is None or "label" not in df.columns:
        raise ValueError(f"unexpected meta.csv columns: {list(df.columns)}")
    rows = []
    for _, r in df.iterrows():
        raw = str(r["label"]).strip().lower().replace("-", "").replace(" ", "")
        if raw not in ("bonafide", "spoof"):
            raise ValueError(f"unknown In-the-Wild label {r['label']!r}")
        rows.append(
            dict(
                audio_path=str(base / str(r[fcol])),
                dataset="InTheWild",
                label=raw,
                original_label=str(r["label"]),
                speaker_id=str(r.get("speaker", "")),
                source_id=f"itw:{Path(str(r[fcol])).stem}",
                generator_id="",
                language="en",
                partition="external",
                license=LICENSES["InTheWild"],
                provenance="In-the-Wild meta.csv",
            )
        )
    return make_frame(rows)


# --------------------------------------------------------------------------- MLAAD (optional)
def mlaad(fake_root: str | Path, real_root: str | Path | None = None) -> pd.DataFrame:
    """MLAAD: ``<fake_root>/<language>/<tts_model>/*.wav`` plus optional real speech.

    Layout is the least certain of the four; check the dataset card for the current
    structure. Licence is non-commercial (CC-BY-NC-4.0).
    """
    fake_root = Path(fake_root)
    rows = []
    for wav in sorted(fake_root.rglob("*.wav")):
        rel = wav.relative_to(fake_root).parts
        lang = rel[0] if len(rel) > 2 else ""
        model = rel[1] if len(rel) > 2 else (rel[0] if len(rel) > 1 else "")
        rows.append(
            dict(
                audio_path=str(wav), dataset="MLAAD", label="spoof", original_label="fake",
                speaker_id="", source_id=f"mlaad:{'/'.join(rel)}", generator_id=model,
                language=lang, partition="unassigned", license=LICENSES["MLAAD"],
                provenance="MLAAD fake",
            )
        )
    if real_root:
        for wav in sorted(Path(real_root).rglob("*.wav")):
            rows.append(
                dict(
                    audio_path=str(wav), dataset="MLAAD", label="bonafide", original_label="real",
                    speaker_id="", source_id=f"mlaad-real:{wav.stem}", generator_id="",
                    language="", partition="unassigned", license=LICENSES["MLAAD"],
                    provenance="MLAAD real counterpart",
                )
            )
    if not rows:
        raise FileNotFoundError(f"no .wav files found under {fake_root}")
    return make_frame(rows)
