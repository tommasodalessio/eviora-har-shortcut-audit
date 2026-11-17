"""Pose shortcut probes, subject-level 5-fold CV (splits/subject_5fold_seed0.csv), views FV and PTZ.

P1-pose  bridge class: predict COHORT from `lay` segments only, using YOLO keypoints.
         body      = shape + motion with position/scale removed       (the person)
         shape / motion separately                                     (posture vs movement)
         body_complete = body computed only on frames with ALL keypoints present (missingness control)
         context   = position and size of the person in the image, px  (camera set-up: lab vs home)
         Same caveat as the IMU P1: young `lay` = on a mattress after a fall, older `lay` = in bed.
M        missingness only: features are ONLY the mask of missing keypoints (no coordinates).
         M_mask (per-keypoint missing fraction, runs ...) and, YOLO only, M_coverage (rows / expected frames).
         Targets: cohort on `lay` (clean bridge test), cohort on all segments, fall vs non-fall on all.
         Tools: MediaPipe (NaN, where the audit saw the cohort gap) and YOLO.
Q_conf   YOLO detector confidence only (quality, not missingness), cohort on `lay` and on all.

Chance level: cohort labels shuffled across SUBJECTS (--n-perm times), same folds.

    cd ~/eviora-har/eviora-shortcuts
    PYTHONPATH=src python3 scripts/probe_pose.py --inspect          # 5 s: print the detected CSV layout
    PYTHONPATH=src nohup python3 -u scripts/probe_pose.py > results/probe_pose.log 2>&1 &

Features are cached in results/probes/pose_<view>_<tool>.npz (git-ignored); delete them to recompute.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from eviora.eval.splits import attach
from eviora.io import load_metadata, pose_path
from eviora.probes.cv import OOF, cv_predict, scores, subject_permutation
from eviora.probes.pose import (body_features, confidence_features, missingness_features, parse_keypoints)

FPS = 60  # videos are recorded at 60 fps (audit)
OUT = Path("results/probes")

ap = argparse.ArgumentParser()
ap.add_argument("--views", nargs="+", default=["FV", "PTZ"])
ap.add_argument("--n-perm", type=int, default=20)
ap.add_argument("--jobs", type=int, default=32, help="parallel workers for reading the CSVs")
ap.add_argument("--limit", type=int, default=0, help="debug: only the first N segments per view")
ap.add_argument("--inspect", action="store_true", help="print the detected layout of one file per tool and exit")
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)

meta_all = load_metadata("trimmed")
meta_all["fold"] = attach(meta_all, pd.read_csv("splits/subject_5fold_seed0.csv")).to_numpy()

if args.inspect:
    for view in args.views:
        r = meta_all[meta_all[view]].iloc[0]
        for tool in ("Yolo", "Mediapipe"):
            p = pose_path(r, view, tool)
            if not p.exists():
                print(view, tool, "NOT FOUND:", p)
                continue
            df = pd.read_csv(p)
            kp = parse_keypoints(df)
            print(f"\n{view} {tool}: {p}\n  {df.shape[0]} rows x {df.shape[1]} cols; first cols: {list(df.columns)[:8]}")
            print("  detected:", kp["schema"], "| keypoints:", kp["names"][:6], "...")
            print("  expected frames:", round(r[f"{view}_duration_s"] * FPS), "| missing share:",
                  round(float(missingness_features(kp)["mask"][-5]), 3))
    raise SystemExit


def one(row, view):
    out = {}
    exp = row[f"{view}_duration_s"] * FPS
    for tool in ("Yolo", "Mediapipe"):
        p = pose_path(row, view, tool)
        if not p.exists():
            out[tool] = None
            continue
        kp = parse_keypoints(pd.read_csv(p))
        res = {**missingness_features(kp, exp if tool == "Yolo" else None), "schema": kp["schema"]}
        if tool == "Yolo":
            comp = body_features(kp, FPS, complete_only=True)
            res.update(body_features(kp, FPS), complete=comp["shape"], complete_motion=comp["motion"],
                       conf=confidence_features(kp))
        out[tool] = res
    return out


def stack(items, tool, key):
    """List of per-segment dicts -> (n, d) array, NaN rows where the file or the block is missing."""
    vals = [it[tool][key] if it[tool] is not None and it[tool].get(key) is not None else None for it in items]
    d = next((len(v) for v in vals if v is not None), 0)
    return np.vstack([v if v is not None else np.full(d, np.nan) for v in vals]) if d else np.empty((len(items), 0))


BLOCKS = {"Yolo": ["mask", "coverage", "shape", "motion", "context", "complete", "complete_motion", "conf"],
          "Mediapipe": ["mask"]}


def features(view):
    meta = meta_all[meta_all[view]].reset_index(drop=True)
    if args.limit:
        meta = meta.iloc[:args.limit].reset_index(drop=True)
    cache = OUT / f"pose_{view}{'_lim%d' % args.limit if args.limit else ''}.npz"
    if cache.exists():
        z = np.load(cache)
        if len(z["Yolo_mask"]) == len(meta):
            return meta, {k: z[k] for k in z.files}
    print(f"[{view}] reading keypoints of {len(meta)} segments with {args.jobs} workers ...", flush=True)
    items = Parallel(n_jobs=args.jobs, batch_size=8)(delayed(one)(r, view) for _, r in meta.iterrows())
    F = {f"{t}_{b}": stack(items, t, b) for t, bl in BLOCKS.items() for b in bl}
    for t in BLOCKS:
        found = sum(it[t] is not None for it in items)
        schemas = pd.Series([it[t]["schema"] for it in items if it[t] is not None]).value_counts()
        print(f"[{view}] {t}: {found}/{len(items)} files found; layouts: {dict(schemas)}")
    np.savez(cache, **F)
    return meta, F


rows = []
oof = OOF("pose")


def run(view, name, meta, X, mask, target, models=("logreg", "rf"), perm=False):
    m = mask & np.isfinite(X).any(1) if X.shape[1] else np.zeros(len(meta), bool)
    if m.sum() < 20 or meta.loc[m, target].nunique() < 2:
        print(f"  skip {name}: usable segments young/older = "
              f"{int((m & meta['young']).sum())}/{int((m & ~meta['young']).sum())}")
        return
    Xm, y = X[m], meta.loc[m, target].to_numpy().astype(int)
    fold, subj = meta.loc[m, "fold"].to_numpy(), meta.loc[m, "subject_id"].to_numpy()
    print(f"  {name}: {target}=1 / 0 segments = {int(y.sum())} / {int((y == 0).sum())}", flush=True)
    for mn in models:
        p = cv_predict(Xm, y, fold, mn)
        oof.add(name, mn, np.flatnonzero(m), subj, y, p, view=view)
        r = {"view": view, "probe": name, "model": mn, "n_features": Xm.shape[1], "n_segments": int(m.sum()),
             "n_subjects": len(set(subj)), "pos_rate": round(y.mean(), 3), **scores(y, p, subj)}
        if perm:
            r["perm_auc_mean"], r["perm_auc_95"] = subject_permutation(Xm, y, fold, subj, mn, args.n_perm)
        rows.append(r)
        print("  ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "view"}, flush=True)


for view in args.views:
    meta, F = features(view)
    lay = (meta["label"] == "lay").to_numpy()
    allseg = np.ones(len(meta), bool)
    print(f"\n===== {view}: {len(meta)} segments, lay young/older = "
          f"{int((lay & meta['young']).sum())}/{int((lay & ~meta['young']).sum())} =====")
    # missingness descriptive table (per cohort, lay and all): what the M probes are reading
    for tool, col in (("Mediapipe", -5), ("Yolo", -5)):
        mk = F[f"{tool}_mask"]
        if mk.shape[1]:
            d = pd.DataFrame({"young": meta["young"], "lay": lay, "missing_share": mk[:, col],
                              "frames_any_missing": mk[:, col + 1], "frames_no_person": mk[:, col + 2]})
            print(f"  {tool} missingness (mean):\n", d.groupby(["lay", "young"]).mean().round(3).to_string())
    if F["Yolo_coverage"].shape[1]:
        print("  YOLO coverage (rows / expected frames) by young:",
              pd.Series(F["Yolo_coverage"][:, 0]).groupby(meta["young"]).mean().round(3).to_dict())

    body = np.hstack([F["Yolo_shape"], F["Yolo_motion"]])
    body_c = np.hstack([F["Yolo_complete"], F["Yolo_complete_motion"]])
    print(f"\n--- [{view}] P1-pose: cohort from `lay` only, YOLO keypoints ---")
    run(view, "P1_lay_body", meta, body, lay, "young", perm=True)
    run(view, "P1_lay_shape", meta, F["Yolo_shape"], lay, "young")
    run(view, "P1_lay_motion", meta, F["Yolo_motion"], lay, "young")
    run(view, "P1_lay_body_complete_frames", meta, body_c, lay, "young", perm=True)
    run(view, "P1_lay_context", meta, F["Yolo_context"], lay, "young", perm=True)

    print(f"\n--- [{view}] M: missingness mask only ---")
    for tool in ("Mediapipe", "Yolo"):
        Xm = F[f"{tool}_mask"]
        run(view, f"M_{tool}_mask_lay_cohort", meta, Xm, lay, "young", perm=True)
        run(view, f"M_{tool}_mask_all_cohort", meta, Xm, allseg, "young", perm=True)
        run(view, f"M_{tool}_mask_all_fall", meta, Xm, allseg, "is_fall")
    run(view, "M_Yolo_coverage_lay_cohort", meta, F["Yolo_coverage"], lay, "young", models=("logreg",))
    run(view, "M_Yolo_coverage_all_fall", meta, F["Yolo_coverage"], allseg, "is_fall", models=("logreg",))

    print(f"\n--- [{view}] Q: YOLO confidence only ---")
    run(view, "Q_Yolo_conf_lay_cohort", meta, F["Yolo_conf"], lay, "young", perm=True)
    run(view, "Q_Yolo_conf_all_fall", meta, F["Yolo_conf"], allseg, "is_fall")

    pd.DataFrame(rows).to_csv(OUT / "probe_pose.csv", index=False)  # save after each view

res = pd.DataFrame(rows)
res.to_csv(OUT / "probe_pose.csv", index=False)
oof.save()
print("\n", res.round(3).to_string(index=False))
print("\nsaved", OUT / "probe_pose.csv")
