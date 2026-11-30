"""External test: fall detector trained on EVIORA (waist node only) and tested on SisFall.

Why: inside EVIORA, fall = young lab subject and non-fall = older subject at home, so a detector can score
well by recognising the cohort. SisFall has young AND older subjects doing the same ADL, so we can ask:
  1. does the EVIORA detector still find falls (AUC, sensitivity)?
  2. are its false alarms on ADL different for young and older SisFall subjects?  A cohort shortcut
     predicts MORE false alarms on young ADL (young movement looked like "fall" in EVIORA).
  3. compared with a ceiling: the same features and model trained inside SisFall (subject 5-fold CV).

Setup (identical for both datasets): EVIORA node 2 = waist (scripts/identify_imu_nodes.py), SisFall
ADXL345 + ITG3200 at the waist, 200 -> 60 Hz, acc clipped per axis at +-2.14 g like EVIORA, 1 s windows
(stride 0.5 s), 17 orientation-invariant features (norms and angles only, axes never matched).
Recording / segment score = max window probability.
Ceiling labels: in a SisFall fall recording only the windows within 1 s of the peak |acc| are "fall"
(the rest of that recording is not used for training); all ADL windows are "non-fall".

    cd ~/eviora-har/eviora-shortcuts
    PYTHONPATH=src python3 -u scripts/external_sisfall.py --sisfall ~/eviora-har/data/sisfall > results/external_sisfall.log 2>&1 &
Outputs: results/external/{sisfall_recordings.csv, eviora_segments.csv, summary.csv, report.md}
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from eviora.eval.splits import attach
from eviora.eval.stats import bootstrap_auc
from eviora.external import sisfall as sf
from eviora.io import data_root, load_metadata

ap = argparse.ArgumentParser()
ap.add_argument("--sisfall", default="~/eviora-har/data/sisfall", help="folder that contains SA01 ... SE15")
ap.add_argument("--node", type=int, default=2, help="EVIORA IMU node at the waist")
ap.add_argument("--no-clip", action="store_true", help="do not clip SisFall to the EVIORA range (sensitivity check)")
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--jobs", type=int, default=32)
ap.add_argument("--limit", type=int, default=0, help="debug: only N files per dataset")
args = ap.parse_args()
OUT = Path("results/external")
OUT.mkdir(parents=True, exist_ok=True)
tag = "_noclip" if args.no_clip else ""
MODELS = {
    "rf": lambda: RandomForestClassifier(400, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=0),
    "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
}


# ----------------------------------------------------------------------------- EVIORA windows (waist node)
def eviora_one(path, node):
    df = pd.read_csv(path)
    cols = {c.strip().lower(): c for c in df.columns}
    pick = lambda s: df[[cols[f"{s}{ax}{node}"] for ax in "xyz"]].apply(pd.to_numeric, errors="coerce") \
        .interpolate(limit_direction="both").fillna(0.0).to_numpy(float)
    F, _ = sf.windows(pick("a"), pick("g"))
    return F


cache = OUT / f"eviora_node{args.node}_windows{'_lim%d' % args.limit if args.limit else ''}.npz"
meta = load_metadata("trimmed")
meta = meta[meta["IMU"]].reset_index(drop=True)
meta["fold"] = attach(meta, pd.read_csv("splits/subject_5fold_seed0.csv")).to_numpy()
if args.limit:
    meta = meta.groupby("is_fall", group_keys=False).head(args.limit).reset_index(drop=True)
if cache.exists():
    z = np.load(cache)
    Xe, seg_e = z["X"], z["seg"]
else:
    root = data_root()
    print(f"EVIORA: windowing {len(meta)} segments, node {args.node} ...", flush=True)
    feats = Parallel(n_jobs=args.jobs, batch_size=16)(delayed(eviora_one)(root / p, args.node) for p in meta["IMU_file_path"])
    Xe = np.vstack(feats)
    seg_e = np.concatenate([np.full(len(f), i) for i, f in enumerate(feats)])
    np.savez(cache, X=Xe, seg=seg_e)
ye = meta["is_fall"].to_numpy().astype(int)[seg_e]
print(f"EVIORA windows: {len(Xe)} from {len(meta)} segments; fall windows {ye.sum()}", flush=True)


def seg_max(p, seg, n):
    s = np.full(n, np.nan)
    np.fmax.at(s, seg, p)
    return s


# in-domain reference: EVIORA subject 5-fold CV, segment score = max window prob
ev_rows = meta[["subject_id", "young", "label", "is_fall", "fold"]].copy()
for mn, mk in MODELS.items():
    p = np.zeros(len(Xe))
    for f in sorted(meta["fold"].unique()):
        te = meta["fold"].to_numpy()[seg_e] == f
        p[te] = mk().fit(Xe[~te], ye[~te]).predict_proba(Xe[te])[:, 1]
    ev_rows[f"score_{mn}"] = seg_max(p, seg_e, len(meta))
ev_rows.to_csv(OUT / f"eviora_segments{tag}.csv", index=False)

# ----------------------------------------------------------------------------- SisFall windows
idx = sf.index(args.sisfall)
if args.limit:
    idx = idx.groupby(["is_fall", "older"], group_keys=False).head(args.limit).reset_index(drop=True)
print(f"SisFall: {len(idx)} recordings, {idx['subject_id'].nunique()} subjects "
      f"({idx.loc[~idx['older'], 'subject_id'].nunique()} young / {idx.loc[idx['older'], 'subject_id'].nunique()} older)", flush=True)
print(idx.groupby(["older", "is_fall"]).size().rename("recordings").to_string(), flush=True)


def sis_one(path):
    acc, gyr = sf.load(path, clip=not args.no_clip)
    F, c = sf.windows(acc, gyr)
    raw_acc, _ = sf.load(path, clip=False)  # peak located on the unclipped signal
    peak = int(np.argmax(np.linalg.norm(raw_acc, axis=1)))
    return F, np.abs(c - peak) <= sf.FS_EVIORA  # windows centred within 1 s of the peak


res = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(sis_one)(p) for p in idx["path"])
Xs = np.vstack([r[0] for r in res])
near_peak = np.concatenate([r[1] for r in res])
rec = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(res)])
rec_fall = idx["is_fall"].to_numpy()[rec]

# external: train on ALL of EVIORA, score every SisFall window
for mn, mk in MODELS.items():
    m = mk().fit(Xe, ye)
    idx[f"ext_{mn}"] = seg_max(m.predict_proba(Xs)[:, 1], rec, len(idx))
    if mn == "rf":
        imp = pd.Series(m.feature_importances_, sf.FEATURE_NAMES).sort_values(ascending=False)
        print("RF importances (EVIORA):", imp.round(3).head(8).to_dict(), flush=True)

# ceiling: inside SisFall, subject 5-fold CV stratified by age group
train_ok = ~rec_fall | near_peak
ys = (rec_fall & near_peak).astype(int)
subj = idx["subject_id"].to_numpy()[rec]
strat = (idx["older"].astype(int) * 2 + idx["is_fall"].astype(int)).to_numpy()[rec]
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
for mn, mk in MODELS.items():
    p = np.zeros(len(Xs))
    for tr, te in cv.split(Xs, strat, subj):
        tr = tr[train_ok[tr]]
        p[te] = mk().fit(Xs[tr], ys[tr]).predict_proba(Xs[te])[:, 1]
    idx[f"ceil_{mn}"] = seg_max(p, rec, len(idx))
idx.drop(columns="path").to_csv(OUT / f"sisfall_recordings{tag}.csv", index=False)


# ----------------------------------------------------------------------------- summary
def thr_at_sens(scores, is_fall, sens=0.95):
    """Highest threshold that still flags >= sens of the falls."""
    return float(np.quantile(scores[is_fall], 1 - sens))


def fa_diff(adl, col, thr, B, seed=0):
    """False-alarm rate young - older on ADL, subject bootstrap within each age group."""
    rng = np.random.default_rng(seed)
    g = {o: [d[col].to_numpy() >= thr for _, d in adl[adl["older"] == o].groupby("subject_id")] for o in (False, True)}
    rate = lambda lst: np.concatenate(lst).mean()
    point = rate(g[False]) - rate(g[True])
    boot = [rate([g[False][i] for i in rng.integers(0, len(g[False]), len(g[False]))])
            - rate([g[True][i] for i in rng.integers(0, len(g[True]), len(g[True]))]) for _ in range(B)]
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return point, lo, hi


acts_old = set(idx.loc[idx["older"] & ~idx["is_fall"], "activity"])
acts_young = set(idx.loc[~idx["older"] & ~idx["is_fall"], "activity"])
common = sorted(acts_old & acts_young)
adl = idx[~idx["is_fall"] & idx["activity"].isin(common)]
print("ADL done by both age groups:", common, flush=True)
rows = []
for mn in MODELS:
    ev = ev_rows.dropna(subset=[f"score_{mn}"])
    thr_ev = thr_at_sens(ev[f"score_{mn}"].to_numpy(), ev["is_fall"].to_numpy())
    a_ev = bootstrap_auc(ev["is_fall"], ev[f"score_{mn}"], ev["subject_id"], B=args.B)
    rows.append({"model": mn, "setting": "EVIORA subject-CV (in-domain)", "auc": a_ev["auc"], "lo": a_ev["lo"], "hi": a_ev["hi"],
                 "threshold": thr_ev})
    for kind in ("ext", "ceil"):
        col = f"{kind}_{mn}"
        a = bootstrap_auc(idx["is_fall"], idx[col], idx["subject_id"], B=args.B)
        a_y = bootstrap_auc(idx.loc[~idx["older"], "is_fall"], idx.loc[~idx["older"], col],
                            idx.loc[~idx["older"], "subject_id"], B=args.B)
        # threshold: EVIORA 95%-sensitivity threshold for the external model; for the ceiling, 95% sensitivity on its own OOF
        thr = thr_ev if kind == "ext" else thr_at_sens(idx[col].to_numpy(), idx["is_fall"].to_numpy())
        falls = idx[idx["is_fall"]]
        d, lo, hi = fa_diff(adl, col, thr, args.B)
        rows.append({"model": mn, "setting": "EVIORA -> SisFall (external)" if kind == "ext" else "SisFall subject-CV (ceiling)",
                     "auc": a["auc"], "lo": a["lo"], "hi": a["hi"], "auc_young_only": a_y["auc"],
                     "threshold": thr, "sens_young": (falls.loc[~falls["older"], col] >= thr).mean(),
                     "sens_older": (falls.loc[falls["older"], col] >= thr).mean() if falls["older"].any() else np.nan,
                     "fa_young": (adl.loc[~adl["older"], col] >= thr).mean(), "fa_older": (adl.loc[adl["older"], col] >= thr).mean(),
                     "fa_diff": d, "fa_diff_lo": lo, "fa_diff_hi": hi,
                     "mean_adl_score_young": adl.loc[~adl["older"], col].mean(), "mean_adl_score_older": adl.loc[adl["older"], col].mean()})
S = pd.DataFrame(rows)
S.to_csv(OUT / f"summary{tag}.csv", index=False)

thr_of = {(r["model"], "ext" if r["setting"].startswith("EVIORA ->") else "ceil"): r["threshold"]
          for _, r in S.iterrows() if not r["setting"].startswith("EVIORA subject")}
per_act = pd.DataFrame({f"{c} {age}": adl[adl["older"] == (age == "older")].groupby("activity")[f"{c}_rf"]
                        .apply(lambda v, c=c: (v >= thr_of[("rf", c)]).mean())
                        for c in ("ext", "ceil") for age in ("young", "older")}).round(2)


def md_table(df):
    head = "| activity | " + " | ".join(df.columns) + " |"
    return "\n".join([head, "|---" * (len(df.columns) + 1) + "|"]
                     + [f"| {i} | " + " | ".join(f2(v) for v in r) + " |" for i, r in df.iterrows()])


f2 = lambda v: "-" if pd.isna(v) else f"{v:.2f}"
L = [f"# External test: EVIORA (waist node {args.node}) -> SisFall{' (no clipping)' if args.no_clip else ''}", "",
     f"SisFall: {len(idx)} recordings, {idx['subject_id'].nunique()} subjects. ADL compared on the activities both age groups did: {', '.join(common)}.",
     "Threshold: 95% sensitivity on EVIORA (external) or on SisFall OOF (ceiling). FA = share of ADL recordings flagged as falls.", "",
     "| Model | Setting | AUC [95% CI] | AUC young only | Sens young / older | FA young / older | FA diff young-older [95% CI] |",
     "|---|---|---|---|---|---|---|"]
for _, r in S.iterrows():
    L.append(f"| {r['model']} | {r['setting']} | {r['auc']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | {f2(r.get('auc_young_only'))} "
             f"| {f2(r.get('sens_young'))} / {f2(r.get('sens_older'))} | {f2(r.get('fa_young'))} / {f2(r.get('fa_older'))} "
             f"| " + ("-" if pd.isna(r.get("fa_diff")) else f"{r['fa_diff']:+.2f} [{r['fa_diff_lo']:+.2f}, {r['fa_diff_hi']:+.2f}]") + " |")
L += ["", "False alarms per ADL activity (RF):", "", md_table(per_act), ""]
(OUT / f"report{tag}.md").write_text("\n".join(L))
print("\n".join(L))
print("\nsaved", OUT)
