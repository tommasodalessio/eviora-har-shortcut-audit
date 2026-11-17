"""Pose keypoint features for the shortcut probes (YOLO / MediaPipe CSVs shipped with EVIORA-HAR).

The exact CSV layout is not documented in the paper, so parse_keypoints() detects it from the header:
  - named columns:     x_0, y_0, conf_0 ...   |  nose_x, nose_y, nose_conf ...  |  kp0_x ...
  - positional fallback: numeric columns grouped as (x, y, conf) [YOLO, 17 kps] or (x, y, z, vis) [MediaPipe, 33].
Run scripts/probe_pose.py --inspect to print the detected schema for one file of each tool.

Three feature families, kept apart on purpose so each probe answers one question:
  body     : pose shape + motion after removing position and scale in the image (centred, scaled by the
             person's bounding box). Missing keypoints are NaN, imputed later inside the CV pipeline.
  context  : where the person is in the image and how big (pixels). Camera set-up = lab vs home.
  missing  : ONLY the mask of missing keypoints / frames. No coordinates at all.
"""
import re

import numpy as np
import pandas as pd

AXES = {"x": "x", "y": "y", "z": "z", "conf": "c", "confidence": "c", "score": "c", "visibility": "c",
        "vis": "c", "v": "c", "c": "c", "p": "c", "prob": "c"}
FRAME_NAMES = {"frame", "frame_idx", "frame_id", "frame_index", "frame_number", "frame_no", "frameno", "idx",
               "index", "unnamed_0", "", "t", "time", "timestamp"}
SKIP = re.compile(r"box|bbox|person|track|class|^id$|_id$")
_AX = "|".join(sorted(AXES, key=len, reverse=True))
PAT_AX_FIRST = re.compile(rf"^({_AX})_?(\d+)$")            # x_0, y12, conf_3
PAT_AX_LAST = re.compile(rf"^(.+?)_({_AX})$")               # nose_x, kp_0_conf, 0_y
PAT_AX_LAST_TIGHT = re.compile(r"^([a-z]+\d+)(x|y|z|c|v)$")  # kp0x

# (left/right shoulder, left/right hip) for the torso angle
JOINTS = {17: (5, 6, 11, 12),   # COCO (YOLO)
          33: (11, 12, 23, 24)}  # MediaPipe BlazePose


def _norm(c):
    return re.sub(r"[\s\-\.:]+", "_", str(c).strip().lower())


def _frame_col(cols):
    for c in cols:
        if _norm(c) in FRAME_NAMES:
            return c
    return None


def parse_keypoints(df: pd.DataFrame) -> dict:
    """-> {'frame': (T,) or None, 'xy': (T,K,2) float, 'conf': (T,K) or None, 'names': [K], 'schema': str}.

    If several rows share a frame index (several people detected), keeps the row with most valid keypoints.
    """
    fcol = _frame_col(df.columns)
    kps, order = {}, []
    for c in df.columns:
        if c == fcol or SKIP.search(_norm(c)):
            continue
        n = _norm(c)
        m = PAT_AX_FIRST.match(n)
        kp, ax = (m.group(2), AXES[m.group(1)]) if m else (None, None)
        if kp is None:
            m = PAT_AX_LAST.match(n) or PAT_AX_LAST_TIGHT.match(n)
            if m:
                kp, ax = m.group(1), AXES[m.group(2)]
        if kp is None:
            continue
        if kp not in kps:
            kps[kp] = {}
            order.append(kp)
        kps[kp].setdefault(ax, c)
    named = [k for k in order if "x" in kps[k] and "y" in kps[k]]
    if len(named) >= 5:
        if all(k.isdigit() for k in named):
            named.sort(key=int)
        xcols = [kps[k]["x"] for k in named]
        ycols = [kps[k]["y"] for k in named]
        ccols = [kps[k]["c"] for k in named] if all("c" in kps[k] for k in named) else None
        schema = f"named K={len(named)} conf={'yes' if ccols else 'no'} frame_col={fcol!r}"
    else:  # positional fallback
        num = [c for c in df.columns if c != fcol and not SKIP.search(_norm(c))
               and pd.api.types.is_numeric_dtype(df[c])]
        n = len(num)
        if n == 132:
            step, K = 4, 33          # MediaPipe x, y, z, visibility
        elif n % 3 == 0:
            step, K = 3, n // 3      # x, y, conf
        elif n % 2 == 0:
            step, K = 2, n // 2      # x, y
        else:
            raise ValueError(f"cannot infer keypoint layout from {n} numeric columns: {list(df.columns)[:12]} ...")
        xcols, ycols = num[0::step], num[1::step]
        ccols = num[step - 1::step] if step >= 3 else None
        named = [str(i) for i in range(K)]
        schema = f"positional K={K} step={step} frame_col={fcol!r}"

    d = df
    if fcol is not None and d[fcol].duplicated().any():
        valid = d[xcols].notna().to_numpy() & (d[xcols].to_numpy(float) != 0)
        d = d.assign(_nvalid=valid.sum(1)).sort_values([fcol, "_nvalid"], ascending=[True, False])
        d = d.drop_duplicates(fcol, keep="first")
        schema += " multi-person->best"
    xy = np.stack([d[xcols].apply(pd.to_numeric, errors="coerce").to_numpy(float),
                   d[ycols].apply(pd.to_numeric, errors="coerce").to_numpy(float)], axis=-1)
    conf = d[ccols].apply(pd.to_numeric, errors="coerce").to_numpy(float) if ccols else None
    frame = d[fcol].to_numpy() if fcol is not None else None
    return {"frame": frame, "xy": xy, "conf": conf, "names": named, "schema": schema}


def missing_mask(xy: np.ndarray) -> np.ndarray:
    """(T,K) True where a keypoint is missing: NaN (MediaPipe) or exactly (0, 0) (YOLO convention)."""
    return ~np.isfinite(xy).all(-1) | (xy == 0).all(-1)


def _runs(b: np.ndarray):
    """Longest run of True and number of False<->True switches in a 1-D boolean array."""
    if len(b) == 0:
        return 0, 0
    switches = int(np.count_nonzero(b[1:] != b[:-1]))
    longest, cur = 0, 0
    for v in b:
        cur = cur + 1 if v else 0
        longest = max(longest, cur)
    return longest, switches


def missingness_features(kp: dict, expected_frames: float | None = None) -> dict:
    """Mask-only features. 'mask' block = from the (T,K) mask; 'coverage' = rows / expected frames."""
    miss = missing_mask(kp["xy"])
    T, K = miss.shape
    any_m, all_m = miss.any(1), miss.all(1)
    longest, switches = _runs(any_m)
    mask = np.concatenate([miss.mean(0) if T else np.full(K, np.nan),
                           [miss.mean() if T else np.nan, any_m.mean() if T else np.nan,
                            all_m.mean() if T else np.nan, longest / max(T, 1), switches / max(T, 1)]])
    cov = np.array([T / expected_frames if expected_frames else np.nan])
    return {"mask": mask, "coverage": cov}


N_COMPLETE = 15  # frame budget for the complete-frames control


def body_features(kp: dict, fps: float = 60.0, complete_only: bool = False, n_frames: int = N_COMPLETE) -> dict:
    """Pose shape and motion, invariant to where the person is in the image and how large.

    shape : per keypoint mean/std over time of centred+scaled x, y (4K); bbox aspect ratio mean/std;
            torso verticality |cos| mean/std (if K is COCO-17 or MediaPipe-33)
    motion: per keypoint mean speed of the normalised coordinates (K); overall mean/std speed;
            centroid speed in body-heights per second
    context: median bbox size (px), median and std of the centroid position (px)
    complete_only: control for missingness leaking into these features. Missing keypoints change the bbox,
            the centroid and the number of frames averaged, so the "body" block can read the mask indirectly.
            Here we keep only frames where EVERY keypoint is present and use the same budget for every
            segment: n_frames evenly spaced complete frames for shape, n_frames evenly spaced pairs of
            consecutive complete frames for motion. Segments with fewer get NaN (dropped by the probe).
    """
    xy = kp["xy"].astype(float)
    miss = missing_mask(xy)
    xy[miss] = np.nan
    T, K, _ = xy.shape
    nan = lambda n: np.full(n, np.nan)
    empty = {"shape": nan(4 * K + 4), "motion": nan(K + 3), "context": nan(5)}
    if complete_only:
        ok = ~miss.any(1)
        idx, pairs = np.flatnonzero(ok), np.flatnonzero(ok[:-1] & ok[1:])
        if len(idx) < n_frames or len(pairs) < n_frames:
            return empty
        pick = lambda v: v[np.linspace(0, len(v) - 1, n_frames).round().astype(int)]
        p = pick(pairs)
        frames, a, b = xy[pick(idx)], xy[p], xy[p + 1]
    else:
        if T < 3:
            return empty
        frames, a, b = xy, xy[:-1], xy[1:]
    with np.errstate(all="ignore"), _quiet():
        z, center, scale, aspect, vert = _normalise(frames)
        shape = np.concatenate([np.nanmean(z, 0).ravel(), np.nanstd(z, 0).ravel(),
                                [np.nanmean(aspect), np.nanstd(aspect), np.nanmean(vert), np.nanstd(vert)]])
        za, ca, sa, _, _ = _normalise(a)
        zb, cb, _, _, _ = _normalise(b)
        sp = np.hypot(*np.moveaxis(zb - za, -1, 0)) * fps                # (pairs, K) body-sizes / s
        allsp = np.nanmean(sp, 1)
        csp = np.hypot(*(cb - ca).T) / sa * fps
        motion = np.concatenate([np.nanmean(sp, 0), [np.nanmean(allsp), np.nanstd(allsp), np.nanmean(csp)]])
        context = np.array([np.nanmedian(scale), *np.nanmedian(center, 0), *np.nanstd(center, 0)])
    if complete_only:
        context = nan(5)
    return {"shape": shape, "motion": motion, "context": context}


def _normalise(xy):
    """(T,K,2) with NaN -> centred/scaled coords z, centroid, bbox diagonal, bbox aspect w/h, torso verticality."""
    T, K, _ = xy.shape
    nvalid = np.isfinite(xy[..., 0]).sum(1)
    lo, hi = np.nanmin(xy, 1), np.nanmax(xy, 1)                          # (T,2)
    wh = hi - lo
    scale = np.hypot(wh[:, 0], wh[:, 1])
    bad = (nvalid < 3) | ~(scale > 0)
    scale[bad] = np.nan
    center = np.nanmean(xy, 1)
    center[bad] = np.nan
    z = (xy - center[:, None]) / scale[:, None, None]
    aspect = wh[:, 0] / wh[:, 1]
    aspect[bad | ~np.isfinite(aspect)] = np.nan
    vert = np.full(T, np.nan)
    if K in JOINTS:
        ls, rs, lh, rh = JOINTS[K]
        v = (xy[:, ls] + xy[:, rs]) / 2 - (xy[:, lh] + xy[:, rh]) / 2
        vert = np.abs(v[:, 1]) / np.hypot(v[:, 0], v[:, 1])               # 1 = upright, 0 = horizontal
    return z, center, scale, aspect, vert


def confidence_features(kp: dict) -> np.ndarray | None:
    """Per keypoint mean/std of detector confidence (quality, not missingness). None if no conf column."""
    c = kp["conf"]
    if c is None:
        return None
    with np.errstate(all="ignore"), _quiet():
        return np.concatenate([np.nanmean(c, 0), np.nanstd(c, 0)])


class _quiet:
    """Silence 'Mean of empty slice' warnings from all-NaN keypoints."""
    def __enter__(self):
        import warnings
        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *a):
        return self._w.__exit__(*a)
