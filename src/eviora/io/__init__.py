"""Data loading for EVIORA-HAR.

All paths are relative to EVIORA_ROOT (the 'extracted' folder). The metadata CSV,
filtered to exclusion_status == "included", is the canonical index (see notes/audit_week1.md).
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

MODS = ["FV", "OV", "PTZ", "IMU"]  # FV = CAM 1, OV = CAM 2
FALL_ACTIVITIES = {"A06", "A07", "A08"}
VIEW_DIR = {"FV": "CAM 1", "OV": "CAM 2", "PTZ": "PTZ"}
YOUNG = "Healthy adult fall cohort"
OLDER = "Older adult ADL cohort"


def data_root(root=None) -> Path:
    root = Path(root or os.environ.get("EVIORA_ROOT", "~/eviora-har/data/extracted")).expanduser()
    if not (root / "Participant-data.csv").exists():
        raise FileNotFoundError(f"{root} has no Participant-data.csv; set EVIORA_ROOT to the 'extracted' folder")
    return root


def norm_label(x) -> str:
    """'Stand-sit', 'falling_forward' -> 'standsit', 'fallforward' (same rule as the audit)."""
    x = str(x).lower().replace("falling", "fall")
    return re.sub(r"[^a-z]", "", x).replace("to", "")


def _as_bool(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])


def load_participants(root=None) -> pd.DataFrame:
    return pd.read_csv(data_root(root) / "Participant-data.csv")


def load_metadata(level="trimmed", root=None) -> pd.DataFrame:
    """One row per segment (trimmed) or recording (untrimmed), included rows only.

    Added columns:
      cohort      from Participant-data (not from the file name)
      young       True for the fall cohort
      label       normalised fine-grained class (trimmed only)
      is_fall     binary target: trimmed -> label starts with 'fall'; untrimmed -> activity A06-A08
      recording   subject_activity_trial, the unit the paper's CV grouped by
    """
    root = data_root(root)
    name = {"trimmed": "8_Metadata-EVIORA-HAR_Trimmed.csv", "untrimmed": "8_Metadata-EVIORA-HAR_Untrimmed.csv"}[level]
    m = pd.read_csv(root / name)
    for c in MODS:
        m[c] = _as_bool(m[c])
    m = m[m["exclusion_status"] == "included"].reset_index(drop=True)
    cohort_of = load_participants(root).set_index("subject_id")["cohort"]
    unknown = set(m["subject_id"]) - set(cohort_of.index)
    if unknown:
        raise ValueError(f"subjects missing from Participant-data: {sorted(unknown)}")
    m["cohort"] = m["subject_id"].map(cohort_of)
    m["young"] = m["cohort"] == YOUNG
    m["recording"] = m["subject_id"] + "_" + m["source_activity_id"] + "_T" + m["trial_number"].astype(int).map("{:02d}".format)
    if level == "trimmed":
        m["label"] = m["activity"].map(norm_label)
        m["is_fall"] = m["label"].str.startswith("fall")
    else:
        m["is_fall"] = m["source_activity_id"].isin(FALL_ACTIVITIES)
    return m


def imu_columns(df):
    acc = [c for c in df.columns if re.match(r"^\s*a[xyz]\d", c, re.I)]
    gyr = [c for c in df.columns if re.match(r"^\s*g[xyz]\d", c, re.I)]
    return acc, gyr


def load_imu(row, root=None, fill="linear") -> np.ndarray:
    """IMU segment as float32 array (T, 30): Ax1..Az5 then Gx1..Gz5, raw units (acc in g, gyro deg/s).

    NA (0.5-1% of samples) is interpolated in time; set fill=None to keep NaN.
    """
    df = pd.read_csv(data_root(root) / row["IMU_file_path"])
    acc, gyr = imu_columns(df)
    x = df[acc + gyr].apply(pd.to_numeric, errors="coerce")
    if fill == "linear":
        x = x.interpolate(limit_direction="both").fillna(0.0)
    return x.to_numpy(np.float32)


def pose_path(row, mod, tool="Yolo", root=None) -> Path:
    """Trimmed keypoint CSV for a segment: EVIORA_Trimmed/KP_<tool>/<view>/<class>/<file>.csv."""
    video = Path(row[f"{mod}_file_path"])  # EVIORA_Trimmed/Video/<view>/<class>/<file>.mp4
    rel = Path(*video.parts[2:]).with_suffix(".csv")
    return data_root(root) / "EVIORA_Trimmed" / f"KP_{tool}" / rel


def load_pose(row, mod, tool="Yolo", root=None) -> pd.DataFrame:
    """Keypoints as a DataFrame (one row per frame). YOLO is preferred: MediaPipe misses more frames in the young cohort."""
    return pd.read_csv(pose_path(row, mod, tool, root))
