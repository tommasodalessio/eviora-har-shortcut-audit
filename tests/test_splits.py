"""Leakage tests. Run on the real data with:  cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 tests/test_splits.py
(works with pytest too, if installed)."""
from pathlib import Path

import pandas as pd

from eviora.io import load_metadata
from eviora.eval.splits import attach, subject_folds

SPLIT = Path("splits/subject_5fold_seed0.csv")


def _meta_and_fold():
    meta = load_metadata("trimmed")
    folds = pd.read_csv(SPLIT) if SPLIT.exists() else subject_folds(meta)
    return meta, folds, attach(meta, folds)


def test_no_subject_in_train_and_test():
    meta, _, fold = _meta_and_fold()
    for f in sorted(fold.unique()):
        assert not set(meta.loc[fold == f, "subject_id"]) & set(meta.loc[fold != f, "subject_id"]), f"fold {f} leaks"


def test_every_subject_tested_once():
    meta, folds, _ = _meta_and_fold()
    assert folds["subject_id"].is_unique
    assert set(folds["subject_id"]) == set(meta["subject_id"])


def test_each_fold_has_both_cohorts_and_falls():
    meta, _, fold = _meta_and_fold()
    for f in sorted(fold.unique()):
        te = meta[fold == f]
        assert te["young"].any() and (~te["young"]).any(), f"fold {f} misses a cohort"
        assert te["is_fall"].any(), f"fold {f} has no falls"


def test_split_is_deterministic():
    meta = load_metadata("trimmed")
    assert subject_folds(meta, seed=0).equals(subject_folds(meta, seed=0))


def test_saved_split_matches_code():
    if SPLIT.exists():
        meta = load_metadata("trimmed")
        assert pd.read_csv(SPLIT).equals(subject_folds(meta, seed=0)), "split file is stale; rerun make_splits.py"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all leakage tests passed")
