# # EVIORA-HAR audit
#
# Checks the released data against the paper (Wibowo et al., Data in Brief 69, 2026, 113285)
# before any modelling. Run from the repo root:
#
# EVIORA_ROOT=~/eviora-har/data/extracted python3 notebooks/initial_audit.py
#
# Every table is also saved as CSV in results/audit/.
#
# The script is organized in numbered steps. Each step prints a table and writes the
# matching CSV; the name in brackets is the file produced in results/audit/.
#   0. Setup: paths, helpers, metadata loading
#   1. Cohort vs subject-id prefix             [cohort_vs_SA_prefix]
#   2. Demographics, paper Table 6             [table6_demographics]
#   3. Untrimmed recording counts, Table 2     [table2_check]
#   4. Trimmed segment counts, Table 3         [table3_check]
#   5. Modality overlap, Table 5               [table5_check]
#   6. Activity x cohort confound map          [confound_map_IMU, confound_map_FV]
#   7. PTZ vs FV segment-boundary mismatch     [boundary_mismatch_ptz_vs_fv]
#   8. Files listed in the metadata vs on disk [files_exist]
#   9. IMU units, missing values, saturation   [imu_missing_and_saturation, imu_per_file]
#  10. Pose extraction quality (sampled)       [pose_quality]
#
# "paper" always means the numbers printed in the Data in Brief article describing the
# dataset; "ours" means what we recompute from the released CSVs.

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# 0. Setup: paths, helpers, metadata loading
# --------------------------------------------------------------------------------------

# ROOT is the data folder: taken from the EVIORA_ROOT environment variable, or the
# default location if the variable is not set.
ROOT = Path(os.environ.get("EVIORA_ROOT", "~/eviora-har/data/extracted")).expanduser()
OUT = Path("results/audit")  # every table of this script is written here
OUT.mkdir(parents=True, exist_ok=True)
# wider terminal output, so the concatenated ours/paper/diff tables stay on one line
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

MODS = ["FV", "OV", "PTZ", "IMU"]  # paper order; FV = CAM 1, OV = CAM 2


def save(df, name):
    """Write a table to results/audit/<name>.csv and print it, so the run is self-documenting."""
    df.to_csv(OUT / f"{name}.csv")
    print(f"\n=== {name} ===")
    print(df.to_string())


# In the metadata the columns FV, OV, PTZ, IMU tell us whether that modality is present
# for that recording/segment. In the CSV the flag can arrive as "1", "true", "TRUE",
# "True", "yes", etc., so we normalize everything to a real boolean (True if present).
def as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


# The activity names in the metadata are spelled differently from the paper tables,
# so we build one canonical identifier per activity and compare on that.
def norm_label(x):
    """'Stand-to-sit', 'stand-sit', 'falling_forward', 'Fall Forward' -> 'standsit', 'fallforward'."""
    x = str(x).lower().replace("falling", "fall")
    x = re.sub(r"[^a-z]", "", x)       # drop digits, spaces, dashes and underscores
    return x.replace("to", "")         # 'standtosit' -> 'standsit'


# Check straight away that ROOT really points at the extracted dataset: failing here
# is much easier to debug than a strange error further down.
print("ROOT =", ROOT)
assert (ROOT / "Participant-data.csv").exists(), "EVIORA_ROOT must point to the 'extracted' folder"


part = pd.read_csv(ROOT / "Participant-data.csv")  # one row per participant (age, height, cohort, ...)
meta_u = pd.read_csv(ROOT / "8_Metadata-EVIORA-HAR_Untrimmed.csv")  # one row per untrimmed recording
meta_t = pd.read_csv(ROOT / "8_Metadata-EVIORA-HAR_Trimmed.csv")  # one row per trimmed segment cut from an untrimmed recording
for m in (meta_u, meta_t):  # turn the modality columns into booleans in both tables
    for c in MODS:
        m[c] = as_bool(m[c])

print("participants:", len(part), "| untrimmed rows:", len(meta_u), "| trimmed rows:", len(meta_t))
print("exclusion_status untrimmed:", meta_u["exclusion_status"].value_counts().to_dict())
print("exclusion_status trimmed:  ", meta_t["exclusion_status"].value_counts().to_dict())
# Keep only the rows marked "included", as the dataset README prescribes: everything
# from here on (and every count compared with the paper) uses these filtered tables.
meta_u = meta_u[meta_u["exclusion_status"] == "included"].copy()
meta_t = meta_t[meta_t["exclusion_status"] == "included"].copy()
print("fine-grained activity labels:", sorted(meta_t["activity"].unique()))


# --------------------------------------------------------------------------------------
# 1. Cohort vs subject-id prefix  ->  cohort_vs_SA_prefix.csv
# --------------------------------------------------------------------------------------
# The falls were recorded only by the young cohort, and those subject ids start with
# "SA". This crosstab checks that the prefix and the cohort column agree, i.e. that the
# id alone tells us which cohort a recording comes from.
part["prefix_SA"] = part["subject_id"].str.startswith("SA")
save(pd.crosstab(part["cohort"], part["prefix_SA"]), "cohort_vs_SA_prefix")


# --------------------------------------------------------------------------------------
# 2. Demographics, paper Table 6  ->  table6_demographics.csv
# --------------------------------------------------------------------------------------
# Recompute the per-cohort demographics from Participant-data.csv and compare them with
# the values reported in the paper (see the comment on the save() call below).
demo = part.groupby("cohort").agg(
    n=("subject_id", "size"),
    age_mean=("age_years", "mean"), age_sd=("age_years", "std"),
    age_min=("age_years", "min"), age_max=("age_years", "max"),
    height_mean=("height_cm", "mean"), weight_mean=("weight_kg", "mean"),
    n_female=("gender", lambda g: (g == "Female").sum()),
)
save(demo.round(2), "table6_demographics")  # paper: 71 older (69.10 +/- 7.25), 33 young (21.03 +/- 1.31)

# Lookup subject_id -> cohort, taken from Participant-data (not parsed from the file
# name) and reused in step 6. The loop warns about subjects that appear in the metadata
# but have no demographic row, because they would get a NaN cohort later on.
cohort_of = part.set_index("subject_id")["cohort"]
for m in (meta_u, meta_t):
    missing = set(m["subject_id"]) - set(cohort_of.index)
    print("subjects in metadata but not in Participant-data:", sorted(missing) or "none")


# --------------------------------------------------------------------------------------
# 3. Untrimmed recording counts, paper Table 2  ->  table2_check.csv
# --------------------------------------------------------------------------------------
# paper_t2: per activity (A01..A08) how many untrimmed recordings the paper claims for
# each modality. ours_t2 is the same count recomputed from the metadata, diff_t2 the
# gap: a non-zero diff means the released files and the article disagree.
paper_t2 = pd.DataFrame(
    {"FV": [339, 323, 314, 331, 320, 170, 150, 162], "OV": [339, 323, 314, 331, 320, 170, 150, 162],
     "PTZ": [314, 311, 311, 313, 307, 132, 131, 132], "IMU": [316, 313, 310, 313, 307, 132, 131, 132]},
    index=[f"A0{i}" for i in range(1, 9)])
ours_t2 = meta_u.groupby("source_activity_id")[MODS].sum().reindex(paper_t2.index).fillna(0).astype(int)
diff_t2 = ours_t2 - paper_t2
save(pd.concat({"ours": ours_t2, "paper": paper_t2, "diff": diff_t2}, axis=1), "table2_check")
# Second check on the same recordings: total recorded time per modality, in minutes.
dur_u = pd.Series({c: meta_u[f"{c}_duration_s"].sum() / 60 for c in MODS})
print("total minutes (paper: FV 433.34, OV 430.97, PTZ 401.73, IMU 402.66):", dur_u.round(2).to_dict())


# --------------------------------------------------------------------------------------
# 4. Trimmed segment counts, paper Table 3  ->  table3_check.csv
# --------------------------------------------------------------------------------------
# Same comparison as step 3, but on the trimmed segments and per fine-grained activity
# instead of per source recording. The segment labels are normalized with norm_label()
# so they can be matched to the paper's row names; labels we cannot match are printed.
paper_t3 = pd.DataFrame(
    {"FV": [340, 323, 314, 330, 321, 347, 823, 657, 170, 150, 160],
     "OV": [340, 323, 314, 330, 321, 347, 823, 657, 170, 150, 160],
     "PTZ": [405, 311, 312, 316, 312, 332, 716, 624, 132, 131, 132],
     "IMU": [405, 311, 311, 312, 308, 331, 712, 620, 132, 131, 132]},
    index=["walk", "standsit", "sitstand", "sitlay", "laysit", "stand", "lay", "sit",
           "fallforward", "fallsideward", "fallbackward"])
meta_t["label"] = meta_t["activity"].map(norm_label)
unknown = sorted(set(meta_t["label"]) - set(paper_t3.index))
print("labels not matched to paper Table 3:", unknown or "none")
ours_t3 = meta_t.groupby("label")[MODS].sum().reindex(paper_t3.index).fillna(0).astype(int)
save(pd.concat({"ours": ours_t3, "paper": paper_t3, "diff": ours_t3 - paper_t3}, axis=1), "table3_check")


# --------------------------------------------------------------------------------------
# 5. Modality overlap, paper Table 5  ->  table5_check.csv
# --------------------------------------------------------------------------------------
# How many rows carry more than one modality at the same time, which is what we can
# actually use for multimodal (or sensor-vs-vision) experiments.
def pairs(m):
    """Rows with IMU+PTZ, rows with FV+OV, rows with all four modalities."""
    return [int((m["IMU"] & m["PTZ"]).sum()), int((m["FV"] & m["OV"]).sum()), int(m[MODS].all(axis=1).sum())]


# Our overlap counts, at both levels, next to the ones reported in the paper.
t5 = pd.DataFrame({"untrimmed ours": pairs(meta_u), "untrimmed paper": [1950, 2109, 1887],
                   "trimmed ours": pairs(meta_t), "trimmed paper": [3705, 3935, 3489]},
                  index=["IMU&PTZ", "FV&OV", "all four"])
save(t5, "table5_check")


# --------------------------------------------------------------------------------------
# 6. Activity x cohort confound map  ->  confound_map_IMU.csv, confound_map_FV.csv
# --------------------------------------------------------------------------------------
# The most important check for our project: which activities each cohort performed.
# Where an activity exists in one cohort only, a model can separate the classes by
# recognizing the subject (cohort) instead of the movement: that is the shortcut we are
# looking for. One table per modality we plan to use (IMU and the frontal view).
meta_t["cohort"] = meta_t["subject_id"].map(cohort_of)
for mod in ["IMU", "FV"]:
    save(pd.crosstab(meta_t.loc[meta_t[mod], "label"], meta_t.loc[meta_t[mod], "cohort"]), f"confound_map_{mod}")

# "lay" and "stand" also appear inside the fall recordings (A06-A08, young cohort only),
# so they are the postures we have from both cohorts: the natural candidates for a
# cross-cohort test set. Here we count how many such segments exist per modality.
lay_from_falls = meta_t[(meta_t["label"] == "lay") & meta_t["source_activity_id"].isin(["A06", "A07", "A08"])]
print("lay segments from fall recordings (IMU / FV):", int(lay_from_falls["IMU"].sum()), "/", int(lay_from_falls["FV"].sum()))
stand_from_falls = meta_t[(meta_t["label"] == "stand") & meta_t["source_activity_id"].isin(["A06", "A07", "A08"])]
print("stand segments from fall recordings (IMU / FV):", int(stand_from_falls["IMU"].sum()), "/", int(stand_from_falls["FV"].sum()))


# --------------------------------------------------------------------------------------
# 7. PTZ vs FV segment-boundary mismatch  ->  boundary_mismatch_ptz_vs_fv.csv
# --------------------------------------------------------------------------------------
# The paper says the cameras are not perfectly aligned; here we measure how large the
# misalignment is. For every segment available in both PTZ and FV we take the absolute
# difference of the two durations: if the same segment is cut differently in the two
# views, the frames do not describe the same instant and fusing them is unsafe.
# The table reports the distribution per activity plus the share of segments off by >1 s.
both = meta_t[meta_t["PTZ"] & meta_t["FV"]].copy()
both["abs_diff_s"] = (both["PTZ_duration_s"] - both["FV_duration_s"]).abs()
summary = both.groupby("label")["abs_diff_s"].describe(percentiles=[0.5, 0.9])
summary["share_over_1s"] = both.groupby("label")["abs_diff_s"].apply(lambda d: (d > 1).mean())
save(summary.round(2), "boundary_mismatch_ptz_vs_fv")
print("overall share of paired segments whose durations differ by > 1 s:", round((both["abs_diff_s"] > 1).mean(), 3))


# --------------------------------------------------------------------------------------
# 8. Files listed in the metadata vs on disk  ->  files_exist.csv
# --------------------------------------------------------------------------------------
# For every level (untrimmed/trimmed) and modality, take the paths listed in the
# metadata and check that the file is really on disk. "listed" is how many rows claim
# the modality, "missing_on_disk" how many of those paths do not resolve, plus one
# example to make the naming problem visible.
rows = []
for name, m in [("untrimmed", meta_u), ("trimmed", meta_t)]:
    for c in MODS:
        paths = m.loc[m[c], f"{c}_file_path"].dropna()
        exists = paths.map(lambda p: (ROOT / p).exists())
        rows.append({"level": name, "modality": c, "listed": len(paths), "missing_on_disk": int((~exists).sum()),
                     "example_missing": paths[~exists].head(1).tolist()})
save(pd.DataFrame(rows).set_index(["level", "modality"]), "files_exist")


# --------------------------------------------------------------------------------------
# 9. IMU units, missing values, saturation
#    ->  imu_missing_and_saturation.csv (per activity), imu_per_file.csv (per file)
# --------------------------------------------------------------------------------------
# SATURATION = the accelerometer hits its full-scale limit and the signal is clipped flat
# at the max value (the peak above the limit is lost).
# Findings:
#   - acc |max| over all files ~2.14 g  -> sensor likely set to +/-2 g, NOT +/-4 g as the paper says
#   - gyro |max| 508 deg/s              -> above the +/-250 deg/s stated in the paper
#   - saturated files: A06 56/132, A07 9/131, A08 21/132 (falls) vs 1 ADL file (A04)
# Why it matters:
#   - SHORTCUT: "signal touches +/-2.14 g" ~= "fall"; a model can learn the sensor artefact
#     instead of the fall dynamics.
#   - Does not transfer: sensors at +/-16 g (other datasets, smartwatches) never clip.
#   - Partly legit (real falls have strong impacts), but here impacts are young adults on a mattress,
#     and clipping removes the peak amplitude, the most informative part.
# Follow-up: saturation-only probe (does "% clipped samples" alone detect falls?)
#            + re-evaluate models with saturated windows masked.
# Read the first IMU file only to discover the schema: which columns hold the
# accelerometer (ax/ay/az) and the gyroscope (gx/gy/gz), and whether there is a
# "type" column telling us what the rows contain.
imu_paths = meta_u.loc[meta_u["IMU"], ["subject_id", "source_activity_id", "IMU_file_path"]]
first = pd.read_csv(ROOT / imu_paths["IMU_file_path"].iloc[0])
print("IMU columns:", list(first.columns))
type_col = next((c for c in first.columns if "type" in c.lower()), None)
if type_col:
    print("values of", type_col, ":", first[type_col].unique()[:10])
acc_cols = [c for c in first.columns if re.match(r"^\s*a[xyz]", c, re.I)]
gyr_cols = [c for c in first.columns if re.match(r"^\s*g[xyz]", c, re.I)]
print("acc columns:", acc_cols, "\ngyro columns:", gyr_cols)

# Now read every IMU file once and keep one row per file: length, share of missing
# accelerometer samples, the extreme values (to infer the full-scale range) and the raw
# accelerometer matrix, needed below to compute saturation.
recs = []
for _, r in imu_paths.iterrows():
    df = pd.read_csv(ROOT / r["IMU_file_path"])
    acc = df[acc_cols].apply(pd.to_numeric, errors="coerce")
    gyr = df[gyr_cols].apply(pd.to_numeric, errors="coerce")
    recs.append({
        "subject_id": r["subject_id"], "activity": r["source_activity_id"], "rows": len(df),
        "na_share": float(acc.isna().mean().mean()),
        "acc_absmax": float(np.nanmax(np.abs(acc.values))), "gyr_absmax": float(np.nanmax(np.abs(gyr.values))),
        "acc_median": float(np.nanmedian(acc.values)),
        "acc_values": acc.values,
    })
imu = pd.DataFrame(recs)

# Pool all accelerometer samples of the dataset to read off the units and the real
# full-scale range of the sensor (amax is also the reference for the threshold below).
all_acc = np.concatenate([v.ravel() for v in imu["acc_values"]])
all_acc = all_acc[~np.isnan(all_acc)]
amax = np.abs(all_acc).max()
print(f"acc range: {all_acc.min():.3f} .. {all_acc.max():.3f}  (about 4 -> units are g; about 39 -> m/s^2)")
print("gyro max |value| over all files:", round(imu["gyr_absmax"].max(), 2), "(paper range +/-250 deg/s)")

# Saturation per file: share of accelerometer samples within 1% of the largest |value|
# observed in the whole dataset, i.e. samples sitting on the clipping limit.
thr = 0.99 * amax
imu["sat_share"] = imu["acc_values"].map(lambda v: float(np.nanmean(np.abs(v) >= thr)))
imu["is_fall"] = imu["activity"].isin(["A06", "A07", "A08"])
# Aggregate per activity: how many files clip at all and how much of each file clips,
# which is what exposes the fall/ADL asymmetry described above.
sat = imu.groupby("activity").agg(files=("rows", "size"), na_share=("na_share", "mean"),
                                  files_with_saturation=("sat_share", lambda s: int((s > 0).sum())),
                                  mean_sat_share=("sat_share", "mean"), acc_absmax=("acc_absmax", "max"))
save(sat.round(5), "imu_missing_and_saturation")
# Per-file detail as well (without the raw matrix), to look up single recordings later.
imu.drop(columns="acc_values").to_csv(OUT / "imu_per_file.csv", index=False)


# --------------------------------------------------------------------------------------
# 10. Pose extraction quality (sampled)  ->  pose_quality.csv
# --------------------------------------------------------------------------------------
# For the vision modalities the dataset ships precomputed keypoints. We check two
# things: MediaPipe landmarks that are missing (NaN, the person was not detected) and
# YOLO frame coverage (rows in the keypoint file vs frames expected from the duration).
# Reading every file would be too slow, so we sample 150 segments per view with a fixed
# seed, and report the averages per view and cohort: a quality gap between the cohorts
# would be another shortcut the model could exploit.
rng = np.random.default_rng(0)
rows = []
for view, mod in [("CAM 1", "FV"), ("CAM 2", "OV"), ("PTZ", "PTZ")]:
    sub = meta_t[meta_t[mod]]
    sub = sub.iloc[rng.choice(len(sub), size=min(150, len(sub)), replace=False)]
    for _, r in sub.iterrows():
        video = Path(r[f"{mod}_file_path"])
        rel = Path(*video.parts[2:]).with_suffix(".csv")  # Video/<view>/<class>/<file>.mp4 -> <view>/<class>/<file>.csv
        mp = ROOT / "EVIORA_Trimmed" / "KP_Mediapipe" / rel
        yo = ROOT / "EVIORA_Trimmed" / "KP_Yolo" / rel
        expected_frames = r[f"{mod}_duration_s"] * 60  # videos are recorded at 60 fps
        rec = {"view": mod, "label": r["label"], "cohort": r["cohort"], "mp_found": mp.exists(), "yolo_found": yo.exists()}
        if mp.exists():
            d = pd.read_csv(mp)
            # share of missing landmark coordinates, ignoring the first column (frame index)
            rec["mp_na_share"] = float(d.drop(columns=d.columns[0]).isna().mean().mean())
        if yo.exists():
            # 1.0 = one detection row per expected frame, lower = frames without a person
            rec["yolo_frame_coverage"] = len(pd.read_csv(yo)) / expected_frames
        rows.append(rec)
pose = pd.DataFrame(rows)
print("pose files found (MediaPipe / YOLO):", pose["mp_found"].mean().round(3), "/", pose["yolo_found"].mean().round(3))
if not pose["mp_found"].all():
    print("example pose path not found -> check naming:", ROOT / "EVIORA_Trimmed" / "KP_Mediapipe")
save(pose.groupby(["view", "cohort"])[["mp_na_share", "yolo_frame_coverage"]].mean().round(3), "pose_quality")


print("\nDone. Tables saved in", OUT.resolve())
