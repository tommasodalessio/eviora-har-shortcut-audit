"""Statistics for all results tables: 95% CIs by subject bootstrap, p-values with Holm correction.

Inputs (produced by the probe scripts, which now also save out-of-fold predictions):
    results/probes/oof/{imu,p2_preonset,pose}.csv.gz   + results/probes/probe_*.csv (permutation null)
    results/table9/{SEG,SUBJ}_{CNN,LSTM}_cv.csv / _test.json
Outputs:
    results/stats/probe_ci.csv      one row per probe x model (x view): AUC [CI], subject AUC [CI], p, p_holm
    results/stats/table9_tests.csv  SEG vs SUBJ per model x metric
    results/stats/report.md         the same as Markdown tables, ready for the report

Families for Holm: (1) all probe tests against chance, (2) the SEG vs SUBJ tests.
Probe p-value = one-sided Wald p for AUC > 0.5 with the subject-bootstrap standard error. We also flag whether the CI lower bound is
above the 95th percentile of the permutation null (the empirical chance level, ~0.55).
For the P2 bin-matched probes (10 subsampling seeds) the CI is computed on seed 0.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/stats_report.py [--B 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eviora.eval.stats import bootstrap_auc, bootstrap_auc_diff, compare_folds, holm, p_above

ap = argparse.ArgumentParser()
ap.add_argument("--B", type=int, default=2000, help="bootstrap resamples")
ap.add_argument("--results", default="results")
args = ap.parse_args()
R = Path(args.results)
OUT = R / "stats"
OUT.mkdir(parents=True, exist_ok=True)
pfmt = lambda p: "<1e-16" if p < 1e-16 else f"{p:.2g}"
fmt = lambda a, lo, hi: f"{a:.3f} [{lo:.3f}, {hi:.3f}]" if np.isfinite(a) else "-"

# ---------------------------------------------------------------- probes
NULL_FILES = {"imu": "probe_imu.csv", "p2_preonset": "probe_p2_preonset.csv", "pose": "probe_pose.csv",
              "mitigation": None}
rows = []
for src, null_file in NULL_FILES.items():
    f = R / "probes" / "oof" / f"{src}.csv.gz"
    if not f.exists():
        print("missing", f, "-> rerun the probe script to save out-of-fold predictions")
        continue
    oof = pd.read_csv(f, keep_default_na=False, na_values=[""])
    oof["view"] = oof["view"].fillna("").astype(str)
    if src == "mitigation":  # several training seeds: average the probe score of each row over seeds
        oof = oof.groupby(["view", "probe", "model", "row", "subject_id", "y"], as_index=False, sort=False)["p"].mean()
    else:
        oof = oof[oof["seed"] == 0]
    null = pd.read_csv(R / "probes" / null_file) if null_file and (R / "probes" / null_file).exists() else pd.DataFrame()
    for c in ("view", "probe", "model"):
        if c not in null.columns:
            null[c] = ""
    null["view"] = null["view"].fillna("").astype(str)
    for (view, probe, model), d in oof.groupby(["view", "probe", "model"], sort=False):
        seg = bootstrap_auc(d["y"], d["p"], d["subject_id"], B=args.B)
        per_subject = d.groupby("subject_id")["y"].nunique().max() == 1
        sub = bootstrap_auc(d["y"], d["p"], d["subject_id"], B=args.B, level="subject") if per_subject else None
        n = null[(null["view"] == view) & (null["probe"] == probe) & (null["model"] == model)]
        p95 = float(n["perm_auc_95"].iloc[0]) if len(n) and "perm_auc_95" in n and pd.notna(n["perm_auc_95"].iloc[0]) else np.nan
        rows.append({"source": src, "view": view, "probe": probe, "model": model, "n": len(d),
                     "n_subjects": d["subject_id"].nunique(), "target_per_subject": per_subject,
                     "auc": seg["auc"], "auc_lo": seg["lo"], "auc_hi": seg["hi"],
                     "subject_auc": sub["auc"] if sub else np.nan, "subject_auc_lo": sub["lo"] if sub else np.nan,
                     "subject_auc_hi": sub["hi"] if sub else np.nan, "null_95": p95,
                     "lo_above_null95": bool(seg["lo"] > p95) if np.isfinite(p95) else np.nan,
                     "auc_se": float(np.std(seg["boot"], ddof=1)), "p": p_above(seg["auc"], seg["boot"], 0.5)})
        print(f"{src:12s} {view:4s} {probe:40s} {model:6s} AUC {fmt(seg['auc'], seg['lo'], seg['hi'])}", flush=True)

pr = pd.DataFrame(rows)
if len(pr):
    pr["p_holm"] = holm(pr["p"])
    pr.to_csv(OUT / "probe_ci.csv", index=False)

# ---------------------------------------------------------------- Table 9: SEG vs SUBJ
t9 = []
for model in ("CNN", "LSTM"):
    fs, fu = R / "table9" / f"SEG_{model}_cv.csv", R / "table9" / f"SUBJ_{model}_cv.csv"
    if not (fs.exists() and fu.exists()):
        continue
    seg, sub = pd.read_csv(fs), pd.read_csv(fu)
    for metric in ("window_accuracy", "window_macro_f1"):
        r = compare_folds(seg[metric], sub[metric], paired=False, alternative="greater")
        ext = {}
        for proto in ("SEG", "SUBJ"):
            j = R / "table9" / f"{proto}_{model}_test.json"
            ext[f"external_{proto}"] = json.load(open(j)).get(metric, np.nan) if j.exists() else np.nan
        t9.append({"model": model, "metric": metric, **r, **ext, "n_folds_seg": len(seg), "n_folds_subj": len(sub)})
t9 = pd.DataFrame(t9)
if len(t9):
    t9["p_holm"] = holm(t9["p"])
    t9.to_csv(OUT / "table9_tests.csv", index=False)

# ---------------------------------------------------------------- Markdown
lines = ["# Statistics", "",
         f"Subject-level bootstrap, B = {args.B}, 95% percentile intervals. p = one-sided Wald p for AUC > 0.5 (subject-bootstrap SE),",
         "Holm-corrected within each family. 'CI > null' = lower bound above the 95th percentile of the subject",
         "permutation null.", ""]
if len(t9):
    lines += ["## Leakage: SEG vs SUBJ (5-fold CV, exact one-sided Mann-Whitney; folds are different partitions)", "",
              "| Model | Metric | SEG mean ± sd | SUBJ mean ± sd | Diff | p | p Holm | External SEG / SUBJ |",
              "|---|---|---|---|---|---|---|---|"]
    for _, r in t9.iterrows():
        lines.append(f"| {r['model']} | {r['metric']} | {r['mean_a']:.4f} ± {r['sd_a']:.4f} | {r['mean_b']:.4f} ± {r['sd_b']:.4f} "
                     f"| {r['diff']:+.4f} | {r['p']:.4f} | {r['p_holm']:.4f} | {r['external_SEG']:.4f} / {r['external_SUBJ']:.4f} |")
    lines.append("")
if len(pr):
    for src, d in pr.groupby("source", sort=False):
        lines += [f"## Probes: {src}", "", "| View | Probe | Model | n (subj) | AUC [95% CI] | Subject AUC [95% CI] | null 95th | CI > null | p Holm |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for _, r in d.iterrows():
            ok = {True: "yes", False: "no"}.get(r["lo_above_null95"], "-")
            nul = f"{r['null_95']:.3f}" if np.isfinite(r["null_95"]) else "-"
            lines.append(f"| {r['view'] or '-'} | {r['probe']} | {r['model']} | {r['n']} ({r['n_subjects']}) "
                         f"| {fmt(r['auc'], r['auc_lo'], r['auc_hi'])} | {fmt(r['subject_auc'], r['subject_auc_lo'], r['subject_auc_hi'])} "
                         f"| {nul} | {ok} | {pfmt(r['p_holm'])} |")
        lines.append("")
# ---------------------------------------------------------------- mitigation: before (lambda 0) vs after
mf = R / "probes" / "oof" / "mitigation.csv.gz"
if mf.exists():
    mo = pd.read_csv(mf, keep_default_na=False, na_values=[""])
    mo = mo.groupby(["probe", "row", "subject_id", "y"], as_index=False)["p"].mean()
    mo["kind"] = mo["probe"].str.replace(r"_lambda[0-9.e-]+$", "", regex=True)
    mo["lam"] = mo["probe"].str.extract(r"_lambda([0-9.e-]+)$")[0].astype(float)
    diffs = []
    for kind, d in mo.groupby("kind"):
        base = d[d["lam"] == 0].set_index("row")
        for lam in sorted(d["lam"].unique()):
            if lam == 0 or base.empty:
                continue
            cur = d[d["lam"] == lam].set_index("row")
            common = base.index.intersection(cur.index)
            r = bootstrap_auc_diff(base.loc[common, "y"], cur.loc[common, "p"], base.loc[common, "p"],
                                   base.loc[common, "subject_id"], B=args.B)
            diffs.append({"probe": kind, "lambda": lam, "n": len(common), "diff_auc_vs_lambda0": r["diff"],
                          "lo": r["lo"], "hi": r["hi"], "p": r["p_two_sided"]})
    diffs = pd.DataFrame(diffs)
    if len(diffs):
        diffs["p_holm"] = holm(diffs["p"])
        diffs.to_csv(OUT / "mitigation_paired.csv", index=False)
    lines += ["## Mitigation (gradient reversal on lay): change in probe AUC vs lambda = 0", "",
              "Paired subject bootstrap on the same segments/recordings; probe scores averaged over training seeds.", "",
              "| Probe | lambda | n | Delta AUC [95% CI] | p Holm |", "|---|---|---|---|---|"]
    for _, r in diffs.iterrows():
        lines.append(f"| {r['probe']} | {r['lambda']:g} | {r['n']} | {r['diff_auc_vs_lambda0']:+.3f} "
                     f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | {pfmt(r['p_holm'])} |")
    lines.append("")
    ff = R / "mitigation" / "folds.csv"
    if ff.exists():
        fo = pd.read_csv(ff)
        cols = ["win_acc", "win_macro_f1", "seg_acc", "seg_fall_auc", "adv_train_acc_lay"]
        g = fo.groupby("lambda")[cols].agg(["mean", "std"])
        lines += ["Task metrics (mean ± sd over folds x seeds):", "",
                  "| lambda | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for lam, r in g.iterrows():
            lines.append(f"| {lam:g} | " + " | ".join(f"{r[(c, 'mean')]:.4f} ± {r[(c, 'std')]:.4f}" for c in cols) + " |")
        lines.append("")
(OUT / "report.md").write_text("\n".join(lines))
print("\n".join(lines[:40]))
print("\nsaved", OUT)
