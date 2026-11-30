"""SisFall (Sucerquia et al., Sensors 2017) loader and the waist-only, orientation-invariant window features
shared by the EVIORA -> SisFall external test.

SisFall layout (official zip, UdeA repository): <root>/SA01/D01_SA01_R01.txt, ..., <root>/SE15/...
  SA01-SA23 young adults (ADL D01-D19 and falls F01-F15), SE01-SE15 older adults (ADL; SE06 also did falls).
  One waist device, 200 Hz, 9 integer columns per line, lines end with ';':
    ADXL345 acc x,y,z (13 bit, +-16 g) | ITG3200 gyro x,y,z (16 bit, +-2000 deg/s) | MMA8451Q acc x,y,z (14 bit, +-8 g)
  Conversion from the dataset readme: value = (2 * range / 2**bits) * AD.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

FS_SISFALL, FS_EVIORA = 200, 60
ACC_CLIP = 2.14  # EVIORA accelerometer clips here (notes, Section 5); applied per axis to SisFall too
GYR_CLIP = 508.0  # largest |gyro| seen in EVIORA
WIN, STRIDE = 60, 30  # 1 s windows, 0.5 s stride at 60 Hz (same as the authors' Table 9 windows)
NAME = re.compile(r"^([DF]\d\d)_(S[AE]\d\d)_R(\d\d)\.txt$", re.I)


def index(root) -> pd.DataFrame:
    """One row per SisFall recording: path, activity, subject, trial, is_fall, older."""
    rows = []
    for p in sorted(Path(root).expanduser().rglob("*.txt")):
        m = NAME.match(p.name)
        if m:
            act, subj, rep = m.group(1).upper(), m.group(2).upper(), int(m.group(3))
            rows.append({"path": str(p), "activity": act, "subject_id": subj, "trial": rep,
                         "is_fall": act.startswith("F"), "older": subj.startswith("SE")})
    if not rows:
        raise FileNotFoundError(f"no SisFall files like D01_SA01_R01.txt under {root}")
    return pd.DataFrame(rows)


def read_raw(path) -> np.ndarray:
    """(T, 9) integer counts. Tolerates trailing ';', blank lines and extra spaces."""
    vals = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        nums = re.findall(r"-?\d+", line)
        if len(nums) >= 9:
            vals.append([int(v) for v in nums[:9]])
    return np.asarray(vals, float).reshape(-1, 9)


def load(path, fs_out=FS_EVIORA, clip=True):
    """acc (g) and gyro (deg/s) from ADXL345 + ITG3200, resampled to 60 Hz, clipped like EVIORA if clip."""
    raw = read_raw(path)
    acc = raw[:, 0:3] * (2 * 16 / 2 ** 13)
    gyr = raw[:, 3:6] * (2 * 2000 / 2 ** 16)
    if fs_out != FS_SISFALL:
        g = np.gcd(fs_out, FS_SISFALL)
        acc = resample_poly(acc, fs_out // g, FS_SISFALL // g, axis=0)
        gyr = resample_poly(gyr, fs_out // g, FS_SISFALL // g, axis=0)
    if clip:
        acc, gyr = np.clip(acc, -ACC_CLIP, ACC_CLIP), np.clip(gyr, -GYR_CLIP, GYR_CLIP)
    return acc, gyr


# ----------------------------------------------------------------------------- features
FEATURE_NAMES = ([f"acc_{s}" for s in ("mean", "std", "min", "max", "p05", "p95", "jerk")]
                 + [f"gyr_{s}" for s in ("mean", "std", "min", "max", "p05", "p95", "jerk")]
                 + ["tilt_change", "tilt_max", "acc_vertical_range"])


def window_features(acc, gyr) -> np.ndarray:
    """Orientation-invariant features of one window (acc (T,3) g, gyr (T,3) deg/s).

    Only norms and angles, so the axis conventions of the two sensors do not matter:
    |acc| and |gyro| statistics, tilt change = angle between the mean acc direction of the first and last
    quarter, tilt_max = largest angle from the first-quarter direction, and the range of the acc component
    along the first-quarter direction.
    """
    am, gm = np.linalg.norm(acc, axis=1), np.linalg.norm(gyr, axis=1)

    def st(v):
        return [v.mean(), v.std(), v.min(), v.max(), np.quantile(v, 0.05), np.quantile(v, 0.95),
                np.abs(np.diff(v)).mean() if len(v) > 1 else 0.0]
    q = max(1, len(acc) // 4)
    u0, u1 = acc[:q].mean(0), acc[-q:].mean(0)
    u0, u1 = u0 / (np.linalg.norm(u0) + 1e-9), u1 / (np.linalg.norm(u1) + 1e-9)
    unit = acc / (am[:, None] + 1e-9)
    ang = np.degrees(np.arccos(np.clip(unit @ u0, -1, 1)))
    vert = acc @ u0
    return np.asarray(st(am) + st(gm) + [np.degrees(np.arccos(np.clip(u0 @ u1, -1, 1))), ang.max(),
                                           vert.max() - vert.min()], float)


def windows(acc, gyr, win=WIN, stride=STRIDE):
    """Feature matrix (n_windows, n_features) and window centres (sample index). Short signals -> one window."""
    T = len(acc)
    starts = list(range(0, T - win + 1, stride)) or [0]
    F = np.vstack([window_features(acc[s:s + win], gyr[s:s + win]) for s in starts])
    return F, np.asarray([s + min(win, T) // 2 for s in starts])
