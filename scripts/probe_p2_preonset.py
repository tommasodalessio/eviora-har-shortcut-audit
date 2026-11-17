"""P2 pre-onset probe: can we tell a FALL recording from an ADL recording using only the first
second of the untrimmed IMU recording, before the movement starts?

Subset: recordings that start with the person standing (A01 walk, A02 stand-to-sit = ADL;
A06-A08 falls). Within this subset fall == young cohort, so the target is both.
If the first second is really pre-movement, any skill above chance is a pure shortcut
(who/where/session), not fall dynamics.

Checks printed first: motion in the first second vs the rest, per group, to confirm it is quiet.
Variants: all features / no orientation / gyro only; plus the same on the quietest half.
Chance: labels shuffled across subjects (N_PERM times), same folds.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/probe_p2_preonset.py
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
from eviora.io import load_imu, load_metadata
from eviora.probes.cv import OOF
from eviora.probes.features import imu_stats

WIN = 60  # 1 s at 60 Hz
N_PERM, SEED = int(os.environ.get("EVIORA_N_PERM", 20)), 0  # EVIORA_N_PERM=0 skips the null
OUT = Path("results/probes")
OUT.mkdir(parents=True, exist_ok=True)

meta = load_metadata("untrimmed")
meta = meta[meta["IMU"] & meta["source_activity_id"].isin(["A01", "A02", "A06", "A07", "A08"])].reset_index(drop=True)
meta["fold"] = attach(meta, pd.read_csv("splits/subject_5fold_seed0.csv")).to_numpy()

cache = OUT / "p2_preonset_features.npz"
if cache.exists():
    z = np.load(cache)
    X, motion_first, motion_rest, keep = z["X"], z["mf"], z["mr"], z["keep"]
else:
    print("reading", len(meta), "untrimmed IMU recordings ...")
    X, motion_first, motion_rest, keep = [], [], [], []
    for _, r in meta.iterrows():
        x = load_imu(r)
        ok = len(x) >= 2 * WIN
        w = x[:WIN] if ok else np.zeros((WIN, 30), np.float32)
        X.append(imu_stats(w))
        motion_first.append(w[:, :15].std(0).mean())  # acc std in the first second
        motion_rest.append(x[WIN:, :15].std(0).mean() if ok else np.nan)
        keep.append(ok)
    X, motion_first, motion_rest, keep = map(np.asarray, (X, motion_first, motion_rest, keep))
    np.savez(cache, X=X, mf=motion_first, mr=motion_rest, keep=keep)
keep = keep.astype(bool) & np.isfinite(X).all(1)
y_all = meta["is_fall"].to_numpy().astype(int)
print("recordings:", len(meta), "| usable:", int(keep.sum()), "| falls:", int(y_all[keep].sum()))

chk = pd.DataFrame({"activity": meta["source_activity_id"], "acc_std_first_1s": motion_first,
                    "acc_std_rest": motion_rest})[keep]
print("\n--- is the first second quiet? (mean acc std, g) ---")
print(chk.groupby("activity").median().round(4).to_string())


def models():
    return {"logreg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
            "rf": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                         n_jobs=-1, random_state=SEED)}


def cv(Xm, y, fold, mn):
    p = np.full(len(y), np.nan)
    for f in np.unique(fold):
        te = fold == f
        if len(np.unique(y[~te])) < 2:  # can happen under label permutation on small subsets
            p[te] = y[~te].mean()
            continue
        p[te] = models()[mn].fit(Xm[~te], y[~te]).predict_proba(Xm[te])[:, 1]
    return p


def cols(blocks, chans):
    return [b * 30 + c for b in blocks for c in chans]


ALL = list(range(180))
NO_ORIENT = cols([1, 5], range(30))           # std, mean|diff|
GYRO = cols(range(6), range(15, 30))

quiet = np.zeros(len(meta), bool)
for v in (0, 1):  # quietest half within each group
    m = keep & (y_all == v)
    quiet |= m & (motion_first <= np.median(motion_first[m]))

# motion-matched control: ADL recordings move more in the first second than falls (protocol artefact).
# Keep only recordings of both classes at or below the 25th percentile of ADL first-second motion.
X = np.column_stack([X, motion_first])
MOTION = [180]  # motion_first as a single feature
thr = float(np.quantile(motion_first[keep & (y_all == 0)], 0.25))
matched = keep & (motion_first <= thr)
print(f"\nmotion-matched subset: thr = {thr:.4f} g | ADL n = {int((matched & (y_all == 0)).sum())}"
      f" | falls n = {int((matched & (y_all == 1)).sum())}")

def guard(name, mask):
    y, subj, fold = y_all[mask], meta.loc[mask, "subject_id"].to_numpy(), meta.loc[mask, "fold"].to_numpy()
    small = [(c, int((y == c).sum()), len(set(subj[y == c]))) for c in (0, 1)
             if (y == c).sum() < 20 or len(set(subj[y == c])) < 5]
    if small:
        print(f"skip {name}: too few recordings/subjects (class, n_rec, n_subj) = {small}")
        return False
    if len(np.unique(fold)) < 2 or any(len(np.unique(y[fold != f])) < 2 for f in np.unique(fold)):
        print(f"skip {name}: a training fold has a single class")
        return False
    return True


oof = OOF("p2_preonset")


def probe(name, mask, feat, mn, n_perm=N_PERM, seed=0):
    Xm, y = X[mask][:, feat], y_all[mask]
    fold, subj = meta.loc[mask, "fold"].to_numpy(), meta.loc[mask, "subject_id"].to_numpy()
    lab = pd.Series(y, index=subj).groupby(level=0).first()
    p = cv(Xm, y, fold, mn)
    oof.add(name, mn, np.flatnonzero(mask), subj, y, p, seed=seed)
    g = pd.DataFrame({"y": y, "p": p, "s": subj}).groupby("s").mean()
    rng = np.random.default_rng(SEED)
    perm = []
    for _ in range(n_perm):
        sh = dict(zip(lab.index, rng.permutation(lab.to_numpy())))
        ys = np.array([sh[s] for s in subj])
        perm.append(roc_auc_score(ys, cv(Xm, ys, fold, mn)))
    return {"probe": name, "model": mn, "n_recordings": int(mask.sum()), "n_subjects": len(lab),
            "pos_rate": round(y.mean(), 3), "auc": roc_auc_score(y, p),
            "bal_acc": balanced_accuracy_score(y, p >= 0.5), "subject_auc": roc_auc_score(g["y"], g["p"]),
            "perm_auc_mean": float(np.mean(perm)) if perm else np.nan,
            "perm_auc_95": float(np.quantile(perm, 0.95)) if perm else np.nan}


def show(r):
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})


rows = []
for name, mask, feat in [("P2_all", keep, ALL), ("P2_no_orientation", keep, NO_ORIENT), ("P2_gyro_only", keep, GYRO),
                         ("P2_quiet_half_no_orientation", quiet, NO_ORIENT), ("P2_motion_only", keep, MOTION),
                         ("P2_motion_matched_no_orientation", matched, NO_ORIENT),
                         ("P2_motion_matched_motion_only", matched, MOTION)]:
    if not guard(name, mask):
        continue
    for mn in ("logreg", "rf"):
        r = probe(name, mask, feat, mn)
        rows.append(r)
        show(r)

# bin-matched control: 10 quantile bins of motion_first on the overlap range of the two classes,
# equal ADL and falls per bin (larger class subsampled), repeated over N_SEEDS subsampling seeds.
# Permutation null on seed 0 only.
N_SEEDS, N_BINS = 10, 10
mf0, mf1 = motion_first[keep & (y_all == 0)], motion_first[keep & (y_all == 1)]
lo, hi = max(mf0.min(), mf1.min()), min(mf0.max(), mf1.max())
inr = keep & (motion_first >= lo) & (motion_first <= hi)
edges = np.quantile(motion_first[inr], np.linspace(0, 1, N_BINS + 1))
bin_id = np.clip(np.searchsorted(edges, motion_first, side="right") - 1, 0, N_BINS - 1)
print(f"\nbin-matched: overlap [{lo:.4f}, {hi:.4f}] g | in range ADL n = {int((inr & (y_all == 0)).sum())}"
      f" | falls n = {int((inr & (y_all == 1)).sum())}")
bin_rows = {}
for seed in range(N_SEEDS):
    rng = np.random.default_rng(1000 + seed)
    bm = np.zeros(len(meta), bool)
    for b in range(N_BINS):
        idx = [np.flatnonzero(inr & (bin_id == b) & (y_all == c)) for c in (0, 1)]
        k = min(len(idx[0]), len(idx[1]))
        for ix in idx:
            bm[rng.choice(ix, k, replace=False)] = True
    for name, feat in [("P2_binmatched_no_orientation", NO_ORIENT), ("P2_binmatched_motion_only", MOTION)]:
        if not guard(f"{name} seed {seed}", bm):
            continue
        for mn in ("logreg", "rf"):
            bin_rows.setdefault((name, mn), []).append(probe(name, bm, feat, mn, N_PERM if seed == 0 else 0, seed=seed))
for (name, mn), rs in bin_rows.items():
    d = pd.DataFrame(rs)
    r = {"probe": name, "model": mn, "n_recordings": float(d["n_recordings"].mean()),
         "n_subjects": float(d["n_subjects"].mean()), "pos_rate": float(d["pos_rate"].mean()),
         "auc": float(d["auc"].mean()), "bal_acc": float(d["bal_acc"].mean()),
         "subject_auc": float(d["subject_auc"].mean()), "perm_auc_mean": float(d["perm_auc_mean"].iloc[0]),
         "perm_auc_95": float(d["perm_auc_95"].iloc[0]), "auc_sd": float(d["auc"].std(ddof=1)) if len(d) > 1 else 0.0,
         "n_seeds": len(d)}
    print(f"{name} {mn}: AUC {r['auc']:.3f} ± {r['auc_sd']:.3f} over {len(d)} seeds | "
          f"mean n per class {r['n_recordings'] / 2:.0f} | subjects {r['n_subjects']:.0f} | "
          f"null95 (seed 0) {r['perm_auc_95']:.3f}")
    rows.append(r)

res = pd.DataFrame(rows)
res.to_csv(OUT / "probe_p2_preonset.csv", index=False)
oof.save()
chk.groupby("activity").median().to_csv(OUT / "p2_quietness_check.csv")
print("\n", res.round(3).to_string(index=False))

print("\n--- bin-matched success criterion ---")
for mn in ("logreg", "rf"):
    m_ = res[(res["probe"] == "P2_binmatched_motion_only") & (res["model"] == mn)]
    n_ = res[(res["probe"] == "P2_binmatched_no_orientation") & (res["model"] == mn)]
    if m_.empty or n_.empty:
        print(mn, ": bin-matched variants skipped, criterion not evaluated")
        continue
    m_, n_ = m_.iloc[0], n_.iloc[0]
    ok_match = m_["auc"] <= m_["perm_auc_95"]
    ok_short = n_["auc"] - 2 * n_["auc_sd"] > n_["perm_auc_95"]
    print(f"{mn}: motion_only {m_['auc']:.3f} vs null95 {m_['perm_auc_95']:.3f} -> matching "
          f"{'WORKED' if ok_match else 'FAILED'} | no_orientation {n_['auc']:.3f} ± {n_['auc_sd']:.3f} vs null95 "
          f"{n_['perm_auc_95']:.3f} -> {'clearly above' if ok_short else 'NOT clearly above'} | "
          f"shortcut shown: {'YES' if ok_match and ok_short else 'NO'}")
print("\nsaved", OUT / "probe_p2_preonset.csv")
