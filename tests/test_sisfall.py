import numpy as np

from eviora.external import sisfall as sf


def _write(tmp_path, name, T=400, impact=None):
    rng = np.random.default_rng(0)
    raw = np.zeros((T, 9), int)
    raw[:, 1] = -256  # ~1 g on the ADXL345 y axis (256 counts per g at +-16 g, 13 bit)
    raw[:, :6] += rng.integers(-3, 4, (T, 6))
    if impact is not None:
        raw[impact:impact + 10, 1] = -1200  # ~4.7 g impact
        raw[impact:impact + 10, 3] = 8000  # ~490 deg/s
    d = tmp_path / name.split("_")[1]
    d.mkdir(exist_ok=True)
    lines = [", ".join(f"{v:5d}" for v in r) + ";" for r in raw]
    (d / name).write_text("\n".join(lines) + "\n\n")
    return d / name


def test_index_and_units(tmp_path):
    _write(tmp_path, "D01_SA01_R01.txt")
    _write(tmp_path, "F05_SE06_R02.txt", impact=200)
    (tmp_path / "Readme.txt").write_text("not data")
    idx = sf.index(tmp_path)
    assert set(idx["activity"]) == {"D01", "F05"}
    assert idx.set_index("activity").loc["F05", "older"] and idx.set_index("activity").loc["F05", "is_fall"]
    acc, gyr = sf.load(idx.set_index("activity").loc["D01", "path"], clip=False)
    assert len(acc) == 120  # 400 samples at 200 Hz -> 2 s at 60 Hz
    assert abs(np.median(np.linalg.norm(acc, axis=1)) - 1.0) < 0.05


def test_clipping_and_features(tmp_path):
    p = _write(tmp_path, "F01_SA02_R01.txt", T=600, impact=300)
    acc, gyr = sf.load(p)
    assert np.abs(acc).max() <= sf.ACC_CLIP + 1e-9 and np.abs(gyr).max() <= sf.GYR_CLIP + 1e-9
    F, c = sf.windows(acc, gyr)
    assert F.shape[1] == len(sf.FEATURE_NAMES) and len(F) == len(c)
    k = np.argmax(F[:, sf.FEATURE_NAMES.index("acc_max")])
    assert abs(c[k] - 90) <= 30  # the impact (sample 300 at 200 Hz = 90 at 60 Hz) is the loudest window


def test_features_rotation_invariant():
    rng = np.random.default_rng(1)
    acc, gyr = rng.normal(size=(60, 3)) + [0, 0, 1], rng.normal(size=(60, 3)) * 50
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    np.testing.assert_allclose(sf.window_features(acc, gyr), sf.window_features(acc @ R.T, gyr @ R.T), atol=1e-6)
