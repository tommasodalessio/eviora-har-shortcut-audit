"""Subject-level CV for the shortcut probes, shared by the pose probes (same protocol as scripts/probe_imu.py).

Missing feature values are imputed with the TRAINING-fold median inside the pipeline, so NaN itself
never reaches the classifier (the random forest could otherwise split on 'is missing').
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 0


def make_model(name: str, seed: int = SEED):
    imp = SimpleImputer(strategy="median")
    if name == "logreg":
        return make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if name == "rf":
        return make_pipeline(imp, RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                                         n_jobs=-1, random_state=seed))
    raise ValueError(name)


def cv_predict(X, y, fold, model_name):
    """Out-of-fold probability of class 1, folds = subject folds."""
    p = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        p[te] = make_model(model_name).fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    return p


def scores(y, p, groups) -> dict:
    out = {"auc": roc_auc_score(y, p), "bal_acc": balanced_accuracy_score(y, p >= 0.5)}
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    if d.groupby("g")["y"].nunique().max() == 1:  # target constant per subject (cohort) -> one score per subject
        g = d.groupby("g").mean()
        out["subject_auc"] = roc_auc_score(g["y"], g["p"])
    else:
        out["subject_auc"] = np.nan
    return out


def subject_permutation(X, y, fold, subj, model_name, n_perm, seed=SEED):
    """Chance level: shuffle a per-subject label across subjects, keep folds. Returns (mean AUC, 95th pct)."""
    rng = np.random.default_rng(seed)
    lab = pd.Series(y, index=subj).groupby(level=0).first()
    aucs = []
    for _ in range(n_perm):
        sh = dict(zip(lab.index, rng.permutation(lab.to_numpy())))
        ys = np.array([sh[s] for s in subj])
        aucs.append(roc_auc_score(ys, cv_predict(X, ys, fold, model_name)))
    return float(np.mean(aucs)), float(np.quantile(aucs, 0.95))
