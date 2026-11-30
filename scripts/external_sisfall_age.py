"""Age comparison on SisFall ADL, matched by activity (reads the outputs of external_sisfall.py).

Most older SisFall subjects skipped some ADL (only SE06 did all of them), so the raw young-vs-older
false-alarm rates mix age with activity. Here: keep the activities done by >= --min-older older subjects,
compute the false-alarm rate per activity and age group, and average the young - older difference over
activities with equal weight. Subject bootstrap (young and older resampled separately; the same draws are
used for every model so that 'external - ceiling' is paired).

    PYTHONPATH=src python3 scripts/external_sisfall_age.py [--min-older 5]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/external")
ap.add_argument("--min-older", type=int, default=5)
ap.add_argument("--B", type=int, default=2000)
ap.add_argument("--tag", default="")
args = ap.parse_args()
D = Path(args.dir)
rec = pd.read_csv(D / f"sisfall_recordings{args.tag}.csv")
S = pd.read_csv(D / f"summary{args.tag}.csv")
thr = {}
for _, r in S.iterrows():
    if r["setting"].startswith("EVIORA ->"):
        thr[f"ext_{r['model']}"] = r["threshold"]
    elif r["setting"].startswith("SisFall"):
        thr[f"ceil_{r['model']}"] = r["threshold"]

adl = rec[~rec["is_fall"]].copy()
n_old = adl[adl["older"]].groupby("activity")["subject_id"].nunique()
n_young = adl[~adl["older"]].groupby("activity")["subject_id"].nunique()
acts = sorted(a for a in n_old.index if n_old[a] >= args.min_older and n_young.get(a, 0) >= args.min_older)
print("older subjects per ADL:", n_old.to_dict())
print(f"activities kept (>= {args.min_older} subjects per group):", acts)
adl = adl[adl["activity"].isin(acts)]
cols = list(thr)
for c in cols:
    adl[c + "_fa"] = (adl[c] >= thr[c]).astype(float)

# per subject x activity mean FA, then per activity mean over subjects
sa = adl.groupby(["older", "subject_id", "activity"])[[c + "_fa" for c in cols] + cols].mean()


def stat(young_ids, old_ids):
    y = sa.loc[False].loc[young_ids].groupby("activity").mean()
    o = sa.loc[True].loc[old_ids].groupby("activity").mean()
    common = y.index.intersection(o.index)
    return (y.loc[common] - o.loc[common]).mean()  # equal weight per activity


ys, os_ = sa.loc[False].index.get_level_values(0).unique().to_numpy(), sa.loc[True].index.get_level_values(0).unique().to_numpy()
point = stat(ys, os_)
rng = np.random.default_rng(0)
boot = pd.DataFrame([stat(rng.choice(ys, len(ys)), rng.choice(os_, len(os_))) for _ in range(args.B)])
rows = []
for c in cols:
    for kind, k in (("false-alarm rate", c + "_fa"), ("mean ADL score", c)):
        lo, hi = boot[k].quantile([0.025, 0.975])
        rows.append({"model": c.split("_")[1], "setting": "external" if c.startswith("ext") else "ceiling",
                     "measure": kind, "young_minus_older": point[k], "lo": lo, "hi": hi})
for m in ("rf", "logreg"):
    for kind, suf in (("false-alarm rate", "_fa"), ("mean ADL score", "")):
        d = boot[f"ext_{m}{suf}"] - boot[f"ceil_{m}{suf}"]
        rows.append({"model": m, "setting": "external - ceiling", "measure": kind,
                     "young_minus_older": point[f"ext_{m}{suf}"] - point[f"ceil_{m}{suf}"],
                     "lo": d.quantile(0.025), "hi": d.quantile(0.975)})
R = pd.DataFrame(rows)
R.to_csv(D / f"age_matched{args.tag}.csv", index=False)
per = adl.groupby(["activity", "older"])[[c + "_fa" for c in cols]].mean().unstack("older").round(2)
per.columns = [f"{a.replace('_fa', '')} {'older' if o else 'young'}" for a, o in per.columns]
per["n_young"], per["n_older"] = n_young.reindex(per.index), n_old.reindex(per.index)
L = [f"# SisFall ADL, young vs older, matched by activity ({len(acts)} activities with >= {args.min_older} subjects per group)", "",
     "| Model | Setting | Measure | Young - older [95% CI] |", "|---|---|---|---|"]
for _, r in R.iterrows():
    L.append(f"| {r['model']} | {r['setting']} | {r['measure']} | {r['young_minus_older']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] |")
L += ["", "False-alarm rate per activity:", "", per.to_string(), ""]
(D / f"age_matched{args.tag}.md").write_text("\n".join(L))
print("\n".join(L))
