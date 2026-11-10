"""Rebuild the Table 9 TRIMMED_IMU inputs (60-sample windows, stride 30) in the folder layout the
authors' 1_EVIORA_Unimodal_v1_1.py expects, in two variants that differ ONLY in file names:

  DATASET_SEG/TRIMMED_IMU   files S01_A01_T01_seg01_w000.csv -> their CV groups by segment (paper protocol)
  DATASET_SUBJ/TRIMMED_IMU  files S01_seg00_A01T01s01_w000.csv -> their CV groups by subject

Their parser takes the group key = tokens up to and including the first 'segNN' token, so moving a
constant 'seg00' right after the subject id turns the group into the subject. Their code is unchanged.

Both variants use the same partition: test = subjects of fold TEST_FOLD in splits/subject_5fold_seed0.csv,
train = everyone else. Table 9 reports the 5-fold CV inside train, which is what we compare.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/build_table9_windows.py
"""
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd

from eviora.io import data_root, imu_columns, load_metadata

WIN, STRIDE, TEST_FOLD = 60, 30, 4
OUT = Path("runs/table9")

root = data_root()
meta = load_metadata("trimmed")
meta = meta[meta["IMU"]].reset_index(drop=True)
folds = pd.read_csv("splits/subject_5fold_seed0.csv").set_index("subject_id")["fold"]
meta["partition"] = (meta["subject_id"].map(folds) == TEST_FOLD).map({True: "test", False: "train"})

for v in ("DATASET_SEG", "DATASET_SUBJ"):
    shutil.rmtree(OUT / v, ignore_errors=True)

n_win, short, allnan = Counter(), Counter(), 0
for _, r in meta.iterrows():
    src = root / r["IMU_file_path"]
    cls = src.parent.name.replace("-", "_")  # sit-lay -> sit_lay, as in their TRIMMED_CLASS_ORDER
    df = pd.read_csv(src)
    acc, gyr = imu_columns(df)
    x = df[acc + gyr].apply(pd.to_numeric, errors="coerce")
    if x.isna().all().all():
        allnan += 1
        continue
    x = x.interpolate(limit_direction="both")
    if len(x) < WIN:
        short[cls] += 1
        continue
    sid, act, trial, seg = r["subject_id"], r["source_activity_id"], int(r["trial_number"]), int(r["segment_number"])
    for w, start in enumerate(range(0, len(x) - WIN + 1, STRIDE)):
        win = x.iloc[start:start + WIN]
        names = {"DATASET_SEG": f"{sid}_{act}_T{trial:02d}_seg{seg:02d}_w{w:03d}.csv",
                 "DATASET_SUBJ": f"{sid}_seg00_{act}T{trial:02d}s{seg:02d}_w{w:03d}.csv"}
        for v, name in names.items():
            d = OUT / v / "TRIMMED_IMU" / r["partition"] / cls
            d.mkdir(parents=True, exist_ok=True)
            win.to_csv(d / name, index=False)
        n_win[(r["partition"], cls)] += 1

print(pd.Series(n_win).unstack(0).fillna(0).astype(int).to_string())
print("segments shorter than", WIN, "samples (skipped):", dict(short) or "none")
print("all-NaN segments (skipped):", allnan)
print("train subjects:", meta.loc[meta.partition == "train", "subject_id"].nunique(),
      "| test subjects:", meta.loc[meta.partition == "test", "subject_id"].nunique())
