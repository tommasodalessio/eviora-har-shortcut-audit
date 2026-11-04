"""Cross-validation splits.

subject_folds   : the split used in this project. Every subject is in exactly one test fold,
                  and each fold keeps the young/older ratio of the full dataset.
recording_folds : a re-creation of a recording-grouped split like the paper's usability CV,
                  used only to measure how much leakage inflates scores.
"""
import numpy as np
import pandas as pd


def subject_folds(meta: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Assign each subject a fold 0..k-1, stratified by cohort. Returns columns subject_id, cohort, fold."""
    rng = np.random.default_rng(seed)
    subj = meta[["subject_id", "cohort"]].drop_duplicates().sort_values("subject_id")
    if subj["subject_id"].duplicated().any():
        raise ValueError("a subject has more than one cohort")
    rows = []
    offset = 0
    for cohort, g in subj.groupby("cohort", sort=True):
        ids = rng.permutation(g["subject_id"].to_numpy())
        for i, s in enumerate(ids):
            rows.append((s, cohort, (i + offset) % k))
        offset += len(ids)  # continue round-robin so fold sizes stay balanced across cohorts
    return pd.DataFrame(rows, columns=["subject_id", "cohort", "fold"]).sort_values("subject_id").reset_index(drop=True)


def recording_folds(meta: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.Series:
    """Fold per row, grouped by recording (subject+activity+trial). Same subject can be in train and test."""
    rng = np.random.default_rng(seed)
    recs = rng.permutation(np.sort(meta["recording"].unique()))
    fold_of = {r: i % k for i, r in enumerate(recs)}
    return meta["recording"].map(fold_of).rename("fold")


def attach(meta: pd.DataFrame, folds: pd.DataFrame) -> pd.Series:
    """Fold per metadata row from a subject_folds table."""
    f = meta["subject_id"].map(folds.set_index("subject_id")["fold"])
    if f.isna().any():
        raise ValueError("rows with a subject not in the split file")
    return f.astype(int).rename("fold")


def leakage_report(meta: pd.DataFrame, fold: pd.Series) -> pd.DataFrame:
    """Per fold: test size, falls, young share, and how many test subjects also appear in training."""
    rows = []
    for f in sorted(fold.unique()):
        te, tr = meta[fold == f], meta[fold != f]
        shared = set(te["subject_id"]) & set(tr["subject_id"])
        rows.append({"fold": f, "test_rows": len(te), "test_subjects": te["subject_id"].nunique(),
                     "test_falls": int(te["is_fall"].sum()), "test_young_share": round(te["young"].mean(), 3),
                     "subjects_also_in_train": len(shared)})
    return pd.DataFrame(rows).set_index("fold")
