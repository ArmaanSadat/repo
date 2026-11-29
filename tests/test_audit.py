from src.data.audit import audit, clip_features, shortcut_probe
from src.evaluation.robustness import stratified_subset


def test_audit_report_sections_and_files(corpus, tmp_path):
    report = audit(corpus, tmp_path, do_hash=True, sample=40)
    for section in ("Class distribution", "Duration", "Sample rates", "Cross-partition overlap",
                    "Exact duplicates", "Shortcut probe"):
        assert section in report, section
    for f in ("class_distribution.csv", "shortcut_probe.csv", "audit_report.md", "examples_Synthetic.png"):
        assert (tmp_path / f).exists(), f


def test_shortcut_probe_flags_a_planted_cue(corpus, tmp_path):
    # make duration perfectly predictive of the label and check the probe notices
    import numpy as np, soundfile as sf
    df = corpus.head(60).copy()
    paths = []
    for i, r in enumerate(df.itertuples()):
        n = 16000 * (3 if r.label == "spoof" else 1)
        p = tmp_path / f"{i}.wav"
        sf.write(str(p), np.random.default_rng(i).standard_normal(n).astype("float32") * 0.1, 16000)
        paths.append(str(p))
    df["audio_path"] = paths
    probe = shortcut_probe(df, sample=60).set_index("feature")
    assert probe.loc["duration_s", "auc_vs_spoof"] > 0.95 and probe.loc["duration_s", "flag"] == "SHORTCUT RISK"


def test_clip_features_leading_silence(tmp_path):
    import numpy as np, soundfile as sf
    x = np.concatenate([np.zeros(16000), np.random.default_rng(0).standard_normal(32000) * 0.2]).astype("float32")
    sf.write(str(tmp_path / "s.wav"), x, 16000)
    assert 0.9 < clip_features(str(tmp_path / "s.wav"))["leading_silence_s"] < 1.1


def test_stratified_subset_keeps_both_classes(corpus):
    sub = stratified_subset(corpus, 20)
    assert len(sub) <= 20 and set(sub["label"]) == {"bonafide", "spoof"}
    assert len(stratified_subset(corpus, 0)) == len(corpus)
