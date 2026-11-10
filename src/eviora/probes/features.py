"""Hand-crafted per-segment IMU features for shortcut probes (no deep model needed)."""
import numpy as np

from eviora.io import load_imu

ACC_CLIP = 2.14  # observed clipping level of the accelerometer (see notes/initial_audit.md, Section 5)


def imu_stats(x: np.ndarray) -> np.ndarray:
    """x: (T, 30) = 15 acc + 15 gyro channels. Per channel: mean, std, min, max, abs-max, mean |diff|."""
    d = np.abs(np.diff(x, axis=0)).mean(axis=0) if len(x) > 1 else np.zeros(x.shape[1])
    return np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0), np.abs(x).max(0), d])


def saturation(x: np.ndarray, clip: float = ACC_CLIP) -> np.ndarray:
    """[fraction of acc samples at the clipping level, any clipping (0/1), max |acc|]."""
    acc = np.abs(x[:, :15])
    frac = float((acc >= 0.99 * clip).mean())
    return np.array([frac, float(frac > 0), float(acc.max())])


def segment_features(meta, root=None):
    """Returns (stats [n, 180], sat [n, 3]) for the IMU segments in meta (rows with IMU)."""
    stats, sat = [], []
    for _, r in meta.iterrows():
        x = load_imu(r, root)
        stats.append(imu_stats(x))
        sat.append(saturation(x))
    return np.vstack(stats), np.vstack(sat)
