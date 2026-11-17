"""Unit tests for eviora.eval.stats (synthetic data, no dataset needed).

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 tests/test_stats.py
"""
import numpy as np

from eviora.eval.stats import bootstrap_auc, bootstrap_auc_diff, compare_folds, holm, p_above


def _data(n_subj=60, per=10, signal=1.0, seed=0):
    rng = np.random.default_rng(seed)
    subj = np.repeat(np.arange(n_subj), per)
    y = (subj % 2).astype(int)                       # label constant per subject (like cohort)
    s_eff = rng.normal(0, 1, n_subj)[subj]           # subject effect -> correlated segments
    p = signal * y + s_eff + rng.normal(0, 0.5, len(y))
    return y, p, subj


def test_ci_contains_point_and_strong_signal_is_significant():
    y, p, g = _data(signal=2.0)
    r = bootstrap_auc(y, p, g, B=500)
    assert r["lo"] <= r["auc"] <= r["hi"]
    assert p_above(r["auc"], r["boot"]) < 1e-3


def test_no_signal_is_not_significant():
    y, p, g = _data(signal=0.0, seed=1)
    r = bootstrap_auc(y, p, g, B=500)
    assert r["lo"] < 0.5 < r["hi"] and p_above(r["auc"], r["boot"]) > 0.05


def test_subject_bootstrap_is_wider_than_segment_bootstrap():
    y, p, g = _data(signal=0.5, seed=2)
    by_subject = bootstrap_auc(y, p, g, B=500)
    by_segment = bootstrap_auc(y, p, np.arange(len(y)), B=500)  # every segment its own cluster
    assert (by_subject["hi"] - by_subject["lo"]) > (by_segment["hi"] - by_segment["lo"])


def test_paired_diff():
    y, p, g = _data(signal=2.0, seed=3)
    noise = np.random.default_rng(9).normal(0, 3, len(y))
    r = bootstrap_auc_diff(y, p, p + noise, g, B=500)
    assert r["diff"] > 0 and r["lo"] > 0 and r["p_two_sided"] < 0.05


def test_compare_folds_min_p():
    r = compare_folds([5, 6, 7, 8, 9], [0, 1, 2, 3, 4])
    assert r["test"] == "mann_whitney_u" and np.isclose(r["p"], 1 / 252)
    r = compare_folds([5, 6, 7, 8, 9], [0, 1, 2, 3, 4], paired=True)
    assert np.isclose(r["p"], 1 / 32)


def test_holm():
    adj = holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
