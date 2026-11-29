from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import adapters
from src.data.manifest import COLUMNS, load_manifest, save_manifest, select, validate_manifest
from src.data.manifest import make_frame
from src.data.splits import assign_group_partitions, check_leakage, generator_holdout_split


def raw_manifest(n_sources=40):
    """Unsplit metadata-only manifest: per source one bona fide + one fake per generator (WaveFake-like)."""
    rows = []
    for i in range(n_sources):
        base = dict(dataset="Synthetic", source_id=f"s:{i}", speaker_id="spk", partition="unassigned", language="en")
        rows.append({**base, "audio_path": f"/x/{i}_real.wav", "label": "bonafide", "generator_id": ""})
        for g in ("gen_a", "gen_b", "gen_c"):
            rows.append({**base, "audio_path": f"/x/{i}_{g}.wav", "label": "spoof", "generator_id": g})
    return make_frame(rows)


def test_manifest_schema_roundtrip_and_validation(corpus, tmp_path):
    assert all(c in corpus.columns for c in COLUMNS)
    assert validate_manifest(corpus, check_files=True) == []
    save_manifest(corpus, tmp_path / "m.csv")
    again = load_manifest(tmp_path / "m.csv")
    assert len(again) == len(corpus) and (again["y"] == corpus["y"]).all()
    bad = corpus.copy()
    bad.loc[0, "label"] = "fake"
    assert any("invalid label" in p for p in validate_manifest(bad))
    dup = pd.concat([corpus, corpus.iloc[:1]])
    assert any("duplicated" in p for p in validate_manifest(dup))


def test_select_filters(corpus):
    sub = select(corpus, {"partition": ["train"], "label": "spoof"})
    assert set(sub["partition"]) == {"train"} and set(sub["label"]) == {"spoof"}
    with pytest.raises(KeyError):
        select(corpus, {"nope": 1})


def test_group_split_is_deterministic_and_disjoint():
    base = raw_manifest()
    a = assign_group_partitions(base, seed=5)
    b = assign_group_partitions(base.sample(frac=1, random_state=0), seed=5).sort_index()
    assert (a["partition"] == b["partition"]).all(), "same seed must give same split regardless of row order"
    assert not (a["partition"] == assign_group_partitions(base, seed=6)["partition"]).all()
    assert check_leakage(a, ("source_id",))["ok"]


def test_generator_holdout_has_no_leakage():
    base = raw_manifest()
    out = generator_holdout_split(base, ["gen_c"], seed=3)
    rep = check_leakage(out, ("source_id",), holdout_generators=["gen_c"])
    assert rep["ok"]
    assert not out[(out["generator_id"] == "gen_c") & out["partition"].isin(["train", "dev"])].shape[0]
    unseen = out[out["partition"] == "test_unseen"]
    assert set(unseen.loc[unseen["label"] == "spoof", "generator_id"]) <= {"gen_c"}
    seen = out[out["partition"] == "test_seen"]
    assert "gen_c" not in set(seen["generator_id"])
    for part in ("test_seen", "test_unseen"):
        assert set(out.loc[out["partition"] == part, "label"]) == {"bonafide", "spoof"}
    with pytest.raises(ValueError):
        generator_holdout_split(base, ["nonexistent"])


def test_leakage_detector_catches_overlap():
    a = assign_group_partitions(raw_manifest(), seed=1)
    row = a[a["partition"] == "train"].iloc[0].copy()
    row["partition"] = "test"
    row["audio_path"] += ".copy"
    leaked = pd.concat([a, row.to_frame().T], ignore_index=True)
    with pytest.raises(AssertionError):
        check_leakage(leaked, ("source_id",))


def test_asvspoof_adapter(tmp_path):
    proto = tmp_path / "LA" / "ASVspoof2019_LA_cm_protocols"
    proto.mkdir(parents=True)
    (proto / "ASVspoof2019.LA.cm.train.trn.txt").write_text(
        "LA_0079 LA_T_1138215 - - bonafide\nLA_0079 LA_T_1271820 - A01 spoof\n")
    (proto / "ASVspoof2019.LA.cm.dev.trl.txt").write_text("LA_0069 LA_D_1047731 - - bonafide\n")
    (proto / "ASVspoof2019.LA.cm.eval.trl.txt").write_text("LA_0039 LA_E_2834763 - A11 spoof\n")
    df = adapters.asvspoof2019_la(tmp_path)  # accepts parent of LA/
    assert len(df) == 4 and set(df["partition"]) == {"train", "dev", "eval"}
    spoof = df[df["source_id"] == "LA_T_1271820"].iloc[0]
    assert spoof["label"] == "spoof" and spoof["generator_id"] == "A01"
    assert df[df["source_id"] == "LA_T_1138215"].iloc[0]["generator_id"] == ""
    assert Path(df[df["partition"] == "eval"].iloc[0]["audio_path"]).as_posix().endswith(
        "ASVspoof2019_LA_eval/flac/LA_E_2834763.flac"
    )
    assert validate_manifest(df) == []
    with pytest.raises(FileNotFoundError):
        adapters.asvspoof2019_la(tmp_path / "empty")


def test_wavefake_adapter(tmp_path):
    for g in ("ljspeech_melgan", "jsut_parallel_wavegan"):
        d = tmp_path / "generated_audio" / g
        d.mkdir(parents=True)
        (d / ("LJ001-0001_gen.wav" if g.startswith("lj") else "BASIC5000_0001_gen.wav")).write_bytes(b"x")
    real = tmp_path / "ljs"
    real.mkdir()
    (real / "LJ001-0001.wav").write_bytes(b"x")
    fake = adapters.wavefake_generated(tmp_path)
    rl = adapters.wavefake_real(ljspeech_dir=real)
    df = pd.concat([fake, rl], ignore_index=True)
    assert set(fake["language"]) == {"en", "ja"}
    # a fake and the real clip it came from share the group key -> cannot be split apart
    lj = df[df["source_id"] == "ljspeech:LJ001-0001"]
    assert set(lj["label"]) == {"spoof", "bonafide"}
    assert check_leakage(assign_group_partitions(df, seed=0), ("source_id",))["ok"]


def test_in_the_wild_adapter(tmp_path):
    (tmp_path / "meta.csv").write_text("file,speaker,label\n0.wav,Alice,spoof\n1.wav,Bob,bona-fide\n")
    df = adapters.in_the_wild(tmp_path)
    assert set(df["label"]) == {"spoof", "bonafide"} and set(df["partition"]) == {"external"}
    (tmp_path / "meta.csv").write_text("file,speaker,label\n0.wav,Alice,maybe\n")
    with pytest.raises(ValueError):
        adapters.in_the_wild(tmp_path)
