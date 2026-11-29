import numpy as np
import pandas as pd

from src.training.metrics import (compute_eer, error_table, expected_calibration_error, fit_platt,
                                  full_metrics, sigmoid)


def test_eer_perfect_and_inverted():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert compute_eer(y, [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])[0] == 0.0
    assert compute_eer(y, [0.9, 0.8, 0.7, 0.3, 0.2, 0.1])[0] == 1.0


def test_eer_random_is_about_half():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    assert abs(compute_eer(y, rng.standard_normal(5000))[0] - 0.5) < 0.04


def test_eer_known_value():
    # 1 of 4 spoofs scores below the best-separating threshold and 1 of 4 bona fide above it
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])
    assert abs(compute_eer(y, s)[0] - 0.25) < 1e-9


def test_single_class_gives_nan():
    assert np.isnan(compute_eer([1, 1, 1], [0.1, 0.2, 0.3])[0])
    m = full_metrics([1, 1, 1], [0.1, 0.2, 0.3], 0.0)
    assert np.isnan(m["roc_auc"])


def test_full_metrics_counts_and_threshold():
    y = [0, 0, 1, 1]
    m = full_metrics(y, [0.1, 0.6, 0.4, 0.9], threshold=0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["n_spoof"] == 2 and m["spoof_fraction"] == 0.5


def test_platt_and_ece():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    logits = (y * 2 - 1) * 1.5 + rng.standard_normal(2000)
    cal = fit_platt(y, logits)
    probs = sigmoid(cal["a"] * logits + cal["b"])
    assert expected_calibration_error(y, probs) < 0.05
    assert fit_platt([1, 1], [0.1, 0.2]) is None


def test_error_table_groups():
    df = pd.DataFrame({"score": [1, 1, -1, -1], "y": [1, 1, 1, 0], "g": ["a", "a", "b", "b"]})
    t = error_table(df, 0.0, ["g"]).set_index("g")
    assert t.loc["a", "error_rate"] == 0 and t.loc["b", "miss_rate_spoof"] == 1
