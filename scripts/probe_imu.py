"""IMU shortcut probes, subject-level 5-fold CV (splits/subject_5fold_seed0.csv).

P1  bridge class: predict COHORT (young vs older) from `lay` segments only. Same activity in both
    cohorts, so any skill above chance = a cohort fingerprint the fall detector can exploit.
    Caveat: young `lay` = lying on a mattress after a fall, older `lay` = lying in bed at home;
    posture/context differ too. We report it as "cohort + context", not "body" alone.
SAT saturation-only: predict FALL vs non-fall from 3 clipping features only.
REF same classifier, full features, fall vs non-fall: the ceiling the shortcuts are compared with.

Chance level for P1 is estimated by shuffling cohort labels at the SUBJECT level (N_PERM times).

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/probe_imu.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eviora.eval.splits import attach
from eviora.io import load_metadata
from eviora.probes.cv import OOF
from eviora.probes.features import segment_features

N_PERM, SEED = int(os.environ.get("EVIORA_N_PERM", 20)), 0  # EVIORA_N_PERM=0 skips the null
OUT = Path("results/probes")
OUT.mkdir(parents=True, exist_ok=True)

meta = load_metadata("trimmed")
meta = meta[meta["IMU"]].reset_index(drop=True)
folds = pd.read_csv("splits/subject_5fold_seed0.csv")
meta["fold"] = attach(meta, folds).to_numpy()

cache = OUT / "imu_segment_features.npz"
if cache.exists():
    z = np.load(cache)
    X_stats, X_sat = z["stats"], z["sat"]
else:
    print("computing features for", len(meta), "segments ...")
    X_stats, X_sat = segment_features(meta)
    np.savez(cache, stats=X_stats, sat=X_sat)
ok = np.isfinite(X_stats).all(1) & np.isfinite(X_sat).all(1)
print("segments:", len(meta), "| dropped (non-finite):", int((~ok).sum()))


def models():
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                         n_jobs=-1, random_state=SEED)}


def cv(X, y, fold, model_name):
    """Out-of-fold scores with subject-level folds."""
    p = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        m = models()[model_name].fit(X[~te], y[~te])
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def scores(y, p, groups):
    seg = {"auc": roc_auc_score(y, p), "bal_acc": balanced_accuracy_score(y, p >= 0.5)}
    d = pd.DataFrame({"y": y, "p": p, "g": groups})
    if d.groupby("g")["y"].nunique().max() == 1:  # target constant per subject (cohort) -> one score per subject
        g = d.groupby("g").mean()
        seg["subject_auc"] = roc_auc_score(g["y"], g["p"])
    else:
        seg["subject_auc"] = np.nan
    return seg


rows = []
oof = OOF("imu")


def run(name, mask, X, target, model_names=("logreg", "rf"), perm=False):
    m = mask & ok
    Xm, y = X[m], meta.loc[m, target].to_numpy().astype(int)
    fold, subj = meta.loc[m, "fold"].to_numpy(), meta.loc[m, "subject_id"].to_numpy()
    for mn in model_names:
        p = cv(Xm, y, fold, mn)
        oof.add(name, mn, np.flatnonzero(m), subj, y, p)
        r = {"probe": name, "model": mn, "n_segments": int(m.sum()), "n_subjects": len(set(subj)),
             "pos_rate": round(y.mean(), 3), **scores(y, p, subj)}
        if perm and N_PERM:  # chance level: shuffle the label across SUBJECTS, keep folds
            rng = np.random.default_rng(SEED)
            lab = pd.Series(y, index=subj).groupby(level=0).first()
            aucs = []
            for _ in range(N_PERM):
                sh = dict(zip(lab.index, rng.permutation(lab.to_numpy())))
                ys = np.array([sh[s] for s in subj])
                aucs.append(roc_auc_score(ys, cv(Xm, ys, fold, mn)))
            r["perm_auc_mean"], r["perm_auc_95"] = float(np.mean(aucs)), float(np.quantile(aucs, 0.95))
        rows.append(r)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


is_lay = (meta["label"] == "lay").to_numpy()
everything = np.ones(len(meta), bool)
print("\n--- P1: cohort from `lay` only (stats features) ---")
run("P1_lay_cohort", is_lay, X_stats, "young", perm=True)
print("\n--- P1b: cohort from `lay` only, saturation features (sanity: should be ~chance, lay does not clip) ---")
run("P1b_lay_cohort_sat", is_lay, X_sat, "young", model_names=("logreg",))
print("\n--- SAT: fall vs non-fall from saturation features only ---")
run("SAT_fall_from_clipping", everything, X_sat, "is_fall")
print("\n--- REF: fall vs non-fall from full stats features ---")
run("REF_fall_full", everything, np.hstack([X_stats, X_sat]), "is_fall")

# ---------------- ablations (reviewer checks) ----------------
# imu_stats layout: 6 blocks x 30 channels = [mean, std, min, max, absmax, mean|diff|]; channels 0-14 acc, 15-29 gyro.
def cols(blocks, chans):
    return [b * 30 + c for b in blocks for c in chans]

ACC, GYR = range(0, 15), range(15, 30)
MEAN, STD, MIN, MAX, ABSMAX, DIFF = range(6)
no_orient = cols([STD, DIFF], range(30))                      # drop gravity/orientation-dependent stats
gyro_only = cols([MEAN, STD, MIN, MAX, ABSMAX, DIFF], GYR)  # gyro is orientation-free
motion = X_stats[:, cols([STD], range(30))].mean(1)
still = np.zeros(len(meta), bool)
for c in meta["young"].unique():  # stillest half of `lay` segments within EACH cohort
    m = is_lay & (meta["young"] == c).to_numpy()
    still |= m & (motion <= np.median(motion[m]))

print("\n--- P1 ablations: is the cohort fingerprint just posture/orientation or movement amount? ---")
run("P1_lay_no_orientation", is_lay, X_stats[:, no_orient], "young", perm=True)
run("P1_lay_gyro_only", is_lay, X_stats[:, gyro_only], "young", perm=True)
run("P1_lay_still_half_no_orientation", still, X_stats[:, no_orient], "young", perm=True)
print("\n--- SAT split: clipping artefact vs impact magnitude ---")
run("SAT_clip_only", everything, X_sat[:, [0, 1]], "is_fall")
run("SAT_max_acc_only", everything, X_sat[:, [2]], "is_fall")

res = pd.DataFrame(rows)
res.to_csv(OUT / "probe_imu.csv", index=False)
oof.save()
print("\n", res.round(3).to_string(index=False))
print("\nsaved", OUT / "probe_imu.csv")
