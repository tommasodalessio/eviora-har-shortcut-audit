"""Unit tests for the pose feature code (synthetic data, no dataset needed).

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 tests/test_pose_features.py
"""
import numpy as np
import pandas as pd

from eviora.probes.pose import body_features, missing_mask, missingness_features, parse_keypoints


def _yolo_df(T=50, K=17, layout="ax_first", seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(100, 500, (T, K, 2))
    c = rng.uniform(0.3, 1, (T, K))
    cols = {"frame": np.arange(T)}
    for k in range(K):
        if layout == "ax_first":
            cols[f"x_{k}"], cols[f"y_{k}"], cols[f"conf_{k}"] = xy[:, k, 0], xy[:, k, 1], c[:, k]
        elif layout == "named":
            cols[f"kp{k}_x"], cols[f"kp{k}_y"], cols[f"kp{k}_conf"] = xy[:, k, 0], xy[:, k, 1], c[:, k]
        else:  # positional, no informative names
            cols[f"c{3*k}"], cols[f"c{3*k+1}"], cols[f"c{3*k+2}"] = xy[:, k, 0], xy[:, k, 1], c[:, k]
    return pd.DataFrame(cols), xy


def test_layouts_agree():
    for layout in ("ax_first", "named", "positional"):
        df, xy = _yolo_df(layout=layout)
        kp = parse_keypoints(df)
        assert kp["xy"].shape == (50, 17, 2), (layout, kp["schema"])
        assert np.allclose(kp["xy"], xy), layout
        assert kp["conf"] is not None and kp["conf"].shape == (50, 17)


def test_numeric_keypoint_order():
    df, xy = _yolo_df(K=17)
    df = df[["frame"] + sorted(df.columns[1:])]  # lexicographic: x_10 before x_2
    assert np.allclose(parse_keypoints(df)["xy"], xy)


def test_mediapipe_positional_132():
    T = 20
    a = np.random.default_rng(1).uniform(0, 1, (T, 132))
    a[:5, :8] = np.nan
    kp = parse_keypoints(pd.DataFrame(a, columns=[f"v{i}" for i in range(132)]).assign(frame=range(T)))
    assert kp["xy"].shape == (T, 33, 2)
    assert missing_mask(kp["xy"])[:5, :2].all() and not missing_mask(kp["xy"])[5:].any()


def test_missingness_only_sees_the_mask():
    df, _ = _yolo_df()
    kp = parse_keypoints(df)
    kp2 = dict(kp, xy=kp["xy"] * 3 + 7)  # same mask, different coordinates
    assert np.allclose(missingness_features(kp)["mask"], missingness_features(kp2)["mask"])
    kp["xy"][10:20, 3] = 0.0              # YOLO marks undetected keypoints with (0, 0)
    f = missingness_features(kp, expected_frames=100)["mask"]
    assert np.isclose(f[3], 10 / 50) and np.isclose(f[-4], 10 / 50) and np.isclose(f[-2], 10 / 50)
    assert np.isclose(missingness_features(kp, 100)["coverage"][0], 0.5)


def test_body_invariant_to_position_and_scale():
    df, _ = _yolo_df()
    kp = parse_keypoints(df)
    a = body_features(kp)
    kp2 = dict(kp, xy=kp["xy"] * 2.5 + 40)
    b = body_features(kp2)
    assert np.allclose(a["shape"], b["shape"], equal_nan=True)
    assert np.allclose(a["motion"], b["motion"], equal_nan=True)
    assert not np.allclose(a["context"], b["context"])


def test_complete_frames_fixed_budget():
    df, _ = _yolo_df(T=200, seed=3)
    kp = parse_keypoints(df)
    full = body_features(kp, complete_only=True, n_frames=15)
    kp["xy"][::4, 4] = 0.0  # a quarter of the frames lose one keypoint: budget still met
    half = body_features(kp, complete_only=True, n_frames=15)
    assert np.isfinite(full["shape"]).all() and np.isfinite(half["shape"]).all()
    kp["xy"][1::2, 5] = 0.0  # now no two consecutive complete frames are left
    assert np.isnan(body_features(kp, complete_only=True)["shape"]).all()


def test_multi_person_keeps_best_row():
    df, _ = _yolo_df(T=10)
    extra = df.iloc[[3]].copy()
    extra.loc[:, [c for c in df.columns if c.startswith("x_")]] = 0.0
    kp = parse_keypoints(pd.concat([extra, df]))
    assert kp["xy"].shape[0] == 10 and not missing_mask(kp["xy"]).any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
