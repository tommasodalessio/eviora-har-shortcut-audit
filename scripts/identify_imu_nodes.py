"""Which IMU node (1..5) is where? The dataset page lists chest, waist, right hand, right thigh, left ankle
but not the order. We need the WAIST node for the SisFall external test (SisFall has one waist sensor).

Signatures used (ADL cohort, trimmed segments, per node):
  tilt_vs_lay   angle (deg) between mean gravity direction in upright classes and in `lay`
                -> trunk nodes (chest, waist) and thigh rotate ~90 deg, hand/ankle less predictable
  tilt_sit      angle between gravity in sitting classes and in walking/standing classes
                -> thigh ~90 deg (horizontal when seated), chest/waist small, ankle small
  walk_acc_sd   std of |acc| while walking -> ankle largest, then thigh; trunk smallest
  gyro_rms      RMS |gyro| over all ADL -> hand largest
  walk_period   dominant period of |acc| while walking (s): ankle/thigh ~1 stride, trunk ~1 step (half)
Also greps README/doc files in EVIORA_ROOT for a written mapping.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/identify_imu_nodes.py
"""
import re

import numpy as np
import pandas as pd

from eviora.io import data_root, load_metadata

FPS = 60
root = data_root()
print("== text files in EVIORA_ROOT mentioning body locations ==")
for f in list(root.glob("*")) + list(root.glob("*/*")):
    if f.is_file() and f.suffix.lower() in {".txt", ".md", ".csv", ".json", ".yaml", ".yml"} and f.stat().st_size < 2e6:
        try:
            txt = f.read_text(errors="ignore")
        except Exception:
            continue
        hits = [l.strip() for l in txt.splitlines() if re.search(r"chest|waist|thigh|ankle|wrist|hand|node", l, re.I)]
        if hits and "Metadata" not in f.name:
            print(f, *hits[:15], sep="\n   ")

m = load_metadata("trimmed")
m = m[m["IMU"]]
print("\nlabels (IMU):", m.groupby(["label", "young"]).size().unstack(fill_value=0).to_string(), sep="\n")
adl = m[~m["young"]]
sample = adl.groupby("label", group_keys=False).apply(lambda d: d.sample(min(len(d), 60), random_state=0))

per = []  # per segment: label, mean gravity unit vector per node, acc/gyro stats
for _, r in sample.iterrows():
    df = pd.read_csv(root / r["IMU_file_path"]).apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both")
    cols = {c.strip().lower(): c for c in df.columns}
    acc = np.stack([df[[cols[f"a{ax}{k}"] for ax in "xyz"]].to_numpy(float) for k in range(1, 6)], -1)
    gyr = np.stack([df[[cols[f"g{ax}{k}"] for ax in "xyz"]].to_numpy(float) for k in range(1, 6)], -1)
    for k in range(5):
        a, g = acc[:, :, k], gyr[:, :, k]
        mag = np.linalg.norm(a, axis=1)
        grav = a.mean(0); grav = grav / (np.linalg.norm(grav) + 1e-9)
        spec = np.abs(np.fft.rfft(mag - mag.mean())); fr = np.fft.rfftfreq(len(mag), 1 / FPS)
        ok = (fr > 0.4) & (fr < 4)
        per.append({"label": r["label"], "node": k + 1, "gx": grav[0], "gy": grav[1], "gz": grav[2],
                    "acc_sd": mag.std(), "acc_mean": mag.mean(), "gyro_rms": np.sqrt((g ** 2).sum(1).mean()),
                    "period_s": 1 / fr[ok][spec[ok].argmax()] if ok.any() and len(mag) > 2 * FPS else np.nan})
P = pd.DataFrame(per)
print("\ncolumn order check: first IMU file columns:")
print(list(pd.read_csv(root / sample.iloc[0]["IMU_file_path"], nrows=1).columns))


def gdir(labels):
    d = P[P["label"].isin(labels)].groupby("node")[["gx", "gy", "gz"]].mean()
    return d.div(np.linalg.norm(d, axis=1), axis=0)


def ang(a, b):
    return np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))).round(0)


labs = set(P["label"])
up = [l for l in labs if re.search(r"walk|stand", l) and "sit" not in l and "lay" not in l]
sit = [l for l in labs if re.fullmatch(r"sit\w*", l) and "stand" not in l]
walk = [l for l in labs if "walk" in l]
print("\nupright classes:", up, "| sitting:", sit, "| walking:", walk)
out = pd.DataFrame({"tilt_vs_lay": ang(gdir(up), gdir(["lay"])) if up else np.nan,
                    "tilt_sit": ang(gdir(up), gdir(sit)) if up and sit else np.nan,
                    "walk_acc_sd": P[P["label"].isin(walk)].groupby("node")["acc_sd"].mean().round(3),
                    "walk_period_s": P[P["label"].isin(walk)].groupby("node")["period_s"].median().round(2),
                    "gyro_rms_all": P.groupby("node")["gyro_rms"].mean().round(1),
                    "acc_mean_g": P.groupby("node")["acc_mean"].mean().round(3)})
print("\n== per-node signatures (ADL cohort) ==\n", out.to_string())
print("\nper-label gyro RMS by node:\n", P.groupby(["label", "node"])["gyro_rms"].mean().unstack().round(1).to_string())
print("\nExpected: hand = highest gyro; ankle = highest walk_acc_sd, ~1 stride period, small tilt_sit;"
      "\n          thigh = tilt_sit ~70-90; chest/waist = tilt_sit small, tilt_vs_lay ~90, lowest walk_acc_sd.")
