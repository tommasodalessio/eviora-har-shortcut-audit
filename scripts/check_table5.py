"""Why do our trimmed Table 5 counts differ from the paper (IMU&PTZ 3701 vs 3705; all four 3400 vs 3489)?
Tests several ways of counting and prints which one reproduces the paper.

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/check_table5.py
"""
import pandas as pd

from eviora.io import load_metadata

m = load_metadata("trimmed")
print("trimmed rows:", len(m), "| per modality:", m[["IMU", "PTZ", "FV", "OV"]].sum().to_dict())
print("paper text: IMU 3705, PTZ 3723, FV 3935, OV 3935 segments\n")

# --- IMU & PTZ (paper 3705 = total IMU segments) ---
imu_ptz = m["IMU"] & m["PTZ"]
print("IMU&PTZ same row:", int(imu_ptz.sum()), "(paper 3705)")
odd = m[m["IMU"] & ~m["PTZ"]]
print("IMU segments without PTZ on the same row:", len(odd))
print(odd[["subject_id", "source_activity_id", "trial_number", "segment_number", "activity",
           "IMU_duration_s", "PTZ_file_path"]].to_string(index=False), "\n")

# --- complete four-modality sets (paper 3489) ---
g1 = m[imu_ptz]                      # IMU+PTZ group
g2 = m[m["FV"] & m["OV"]]            # FV+OV group
key_rec = ["subject_id", "source_activity_id", "trial_number"]
h = {}
h["H1 same metadata row has all four"] = int(m[["IMU", "PTZ", "FV", "OV"]].all(axis=1).sum())

recs2 = set(map(tuple, g2[key_rec].values))
h["H2 IMU&PTZ segment whose recording has any FV&OV segment"] = int(g1[key_rec].apply(tuple, axis=1).isin(recs2).sum())

k1 = g1.sort_values("segment_number").assign(k=lambda d: d.groupby(key_rec + ["label"]).cumcount())
k2 = g2.sort_values("segment_number").assign(k=lambda d: d.groupby(key_rec + ["label"]).cumcount())
h["H3 match by recording + label + n-th occurrence"] = len(k1.merge(k2, on=key_rec + ["label", "k"]))

n1 = g1.groupby(key_rec).size()
n2 = g2.groupby(key_rec).size()
both = n1.to_frame("a").join(n2.to_frame("b"), how="inner")
h["H4 per recording min(#IMU&PTZ segs, #FV&OV segs)"] = int(both.min(axis=1).sum())

l1 = g1.groupby(key_rec + ["label"]).size()
l2 = g2.groupby(key_rec + ["label"]).size()
bl = l1.to_frame("a").join(l2.to_frame("b"), how="inner")
h["H5 per recording+label min(counts)"] = int(bl.min(axis=1).sum())

h["H6 IMU-only rows (no PTZ needed) with FV&OV"] = int((m["IMU"] & m["FV"] & m["OV"]).sum())
h["H7 PTZ rows with FV&OV"] = int((m["PTZ"] & m["FV"] & m["OV"]).sum())

for k, v in h.items():
    print(f"{v:5d}  {'<-- matches paper' if v == 3489 else f'(diff {v - 3489:+d})'}  {k}")
