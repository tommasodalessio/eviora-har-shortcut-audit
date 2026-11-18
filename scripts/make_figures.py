"""Figures for the report (figures/). Two groups:

  results-only (run anywhere, from files in results/):
    confound_map      segments per class and cohort (trimmed IMU)
    leakage           SEG vs SUBJ per fold + held-out test (Table 9 reproduction)
    probes_forest     all shortcut probes: AUC with subject-bootstrap 95% CI vs the permutation null
  data (need EVIORA_ROOT, i.e. run on Coder):
    cameras           FV / OV / PTZ frames with the YOLO skeleton; faces pixelated
    imu_examples      acceleration magnitude of the five IMUs for a fall, a lay (each cohort) and a walk
    missing_keypoints MediaPipe missing share per keypoint on `lay`, per cohort (uses results/probes/pose_FV.npz)

    cd ~/eviora-har/eviora-shortcuts && PYTHONPATH=src python3 scripts/make_figures.py          # all
    PYTHONPATH=src python3 scripts/make_figures.py --only confound_map leakage probes_forest       # no data needed
Frames are read with OpenCV if available, else with the ffmpeg command line.
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R, OUT = Path("results"), Path("figures")
YOUNG_C, OLDER_C, NEUTRAL, NULL_C = "#2a78d6", "#eb6834", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e",
                     "ytick.color": "#52514e", "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "savefig.bbox": "tight", "savefig.dpi": 200,
                     "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


# ------------------------------------------------------------------ results-only figures
CLASS_ORDER = ["fallforward", "fallsideward", "fallbackward", "lay", "walk", "stand", "sit", "standsit", "sitstand",
               "sitlay", "laysit"]
CLASS_NAME = {"fallforward": "fall forward", "fallsideward": "fall sideward", "fallbackward": "fall backward",
              "lay": "lay", "walk": "walk", "stand": "stand", "sit": "sit", "standsit": "stand-to-sit",
              "sitstand": "sit-to-stand", "sitlay": "sit-to-lay", "laysit": "lay-to-sit"}


def fig_confound_map():
    d = pd.read_csv(R / "audit" / "confound_map_IMU.csv").set_index("label").reindex(CLASS_ORDER)
    y, o = d["Healthy adult fall cohort"].to_numpy(), d["Older adult ADL cohort"].to_numpy()
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    pos = np.arange(len(d))[::-1]
    ax.barh(pos, y, color=YOUNG_C, height=0.62, label="fall cohort (33 young men, lab)")
    ax.barh(pos, o, left=y + np.where((y > 0) & (o > 0), 6, 0), color=OLDER_C, height=0.62,
            label="ADL cohort (71 older adults, home)")
    ax.set_yticks(pos, [CLASS_NAME[c] for c in d.index])
    for p, a, b in zip(pos, y, o):
        txt = f"{a} / {b}   (only class in both cohorts)" if a and b else f"{a or b}"
        ax.text(a + b + 14, p, txt, va="center", fontsize=8, color="#0b0b0b" if a and b else NEUTRAL)
    ax.set_xlabel("trimmed IMU segments")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(y + o) * 1.55)
    ax.legend(loc="lower right", fontsize=8)
    save(fig, "confound_map")


def fig_leakage():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=False)
    for ax, (metric, label) in zip(axes, [("window_accuracy", "accuracy (%)"), ("window_macro_f1", "macro-F1 (%)")]):
        for j, model in enumerate(("CNN", "LSTM")):
            for k, (proto, c) in enumerate((("SEG", NEUTRAL), ("SUBJ", YOUNG_C))):
                cv = pd.read_csv(R / "table9" / f"{proto}_{model}_cv.csv")[metric].to_numpy() * 100
                x = j * 3 + k
                ax.scatter(np.full(len(cv), x) + np.linspace(-0.12, 0.12, len(cv)), cv, s=16, color=c, zorder=3,
                           edgecolor="white", linewidth=0.6, label=f"{proto} CV folds" if j == 0 else None)
                ax.hlines(cv.mean(), x - 0.3, x + 0.3, color=c, linewidth=2)
                ext = json.load(open(R / "table9" / f"{proto}_{model}_test.json"))[metric] * 100
                ax.scatter([x + 0.42], [ext], marker="D", s=22, color="white", edgecolor=c, linewidth=1.4, zorder=3,
                           label="held-out test" if (j == 0 and k == 1) else None)
        ax.set_xticks([0.5, 3.5], ["CNN", "LSTM"])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    st = R / "stats" / "table9_tests.csv"
    if st.exists():
        t = pd.read_csv(st)
        axes[0].set_title("SEG > SUBJ in every model and metric;\nMann-Whitney p = %.3f-%.3f, Holm %.2f-%.2f"
                          % (t["p"].min(), t["p"].max(), t["p_holm"].min(), t["p_holm"].max()), fontsize=8, loc="left")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=8)
    save(fig, "leakage")


FOREST = [  # (group, source, view, probe, label)
    ("IMU", "imu", "", "P1_lay_cohort", "P1 lay: all features"),
    ("IMU", "imu", "", "P1_lay_no_orientation", "P1 lay: no orientation"),
    ("IMU", "imu", "", "P1_lay_gyro_only", "P1 lay: gyroscope only"),
    ("IMU", "imu", "", "P1_lay_still_half_no_orientation", "P1 lay: stillest half"),
    ("IMU", "p2_preonset", "", "P2_binmatched_no_orientation", "P2 first second, motion-matched"),
    ("IMU", "p2_preonset", "", "P2_binmatched_motion_only", "P2 control: motion only"),
    ("IMU", "imu", "", "SAT_clip_only", "control: clipping only (fall)"),
    ("Pose FV", "pose", "FV", "P1_lay_body", "P1 lay: body (shape + motion)"),
    ("Pose FV", "pose", "FV", "P1_lay_motion", "P1 lay: motion only"),
    ("Pose FV", "pose", "FV", "P1_lay_context", "P1 lay: position/size in image"),
    ("Pose FV", "pose", "FV", "M_Mediapipe_mask_lay_cohort", "lay: MediaPipe missing mask only"),
    ("Pose FV", "pose", "FV", "Q_Yolo_conf_lay_cohort", "lay: YOLO confidence only"),
    ("Pose PTZ", "pose", "PTZ", "P1_lay_body", "P1 lay: body (shape + motion)"),
    ("Pose PTZ", "pose", "PTZ", "P1_lay_motion", "P1 lay: motion only"),
    ("Pose PTZ", "pose", "PTZ", "P1_lay_context", "P1 lay: position/size in image"),
    ("Pose PTZ", "pose", "PTZ", "M_Mediapipe_mask_lay_cohort", "lay: MediaPipe missing mask only"),
    ("Pose PTZ", "pose", "PTZ", "Q_Yolo_conf_lay_cohort", "lay: YOLO confidence only"),
]


def fig_probes_forest(model="rf"):
    d = pd.read_csv(R / "stats" / "probe_ci.csv", keep_default_na=False, na_values=[""])
    d["view"] = d["view"].fillna("").astype(str)
    rows = []
    for grp, src, view, probe, label in FOREST:
        m = d[(d["source"] == src) & (d["view"] == view) & (d["probe"] == probe) & (d["model"] == model)]
        if len(m):
            rows.append((grp, label, *m.iloc[0][["auc", "auc_lo", "auc_hi", "null_95"]].to_numpy(float)))
    # layout: one header row per group, then its probes
    layout = []
    for g in dict.fromkeys(r[0] for r in rows):
        layout.append(("header", g))
        layout += [("probe", r) for r in rows if r[0] == g]
    n = len(layout)
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * n + 0.8))
    y = np.arange(n)[::-1].astype(float)
    labels = []
    for yi, (kind, item) in zip(y, layout):
        if kind == "header":
            labels.append(item)
            ax.axhline(yi + 0.5, color="#c3c2b7", lw=0.6) if yi < n - 1 else None
            continue
        grp, label, auc, lo, hi, n95 = item
        labels.append(label)
        control = "control" in label
        c = NEUTRAL if control else YOUNG_C
        ax.hlines(yi, lo, hi, color=c, linewidth=2)
        ax.scatter([auc], [yi], s=26, color=c if not control else "white", edgecolor=c, linewidth=1.4, zorder=3)
        ax.text(1.005, yi, f"{auc:.2f} [{lo:.2f}, {hi:.2f}]", va="center", fontsize=7.5, color=NEUTRAL,
                transform=ax.get_yaxis_transform())
    null_hi = np.nanmax([r[5] for r in rows])
    ax.axvspan(0.4, null_hi, color=NULL_C, alpha=0.6, lw=0, zorder=0)
    ax.axvline(0.5, color="#8a8984", lw=0.8, ls=":")
    ax.set_yticks(y, labels, fontsize=8)
    for t, (kind, _) in zip(ax.get_yticklabels(), layout):
        if kind == "header":
            t.set_fontweight("bold")
            t.set_color("#0b0b0b")
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.4, 1.0)
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlabel(f"AUC ({'random forest' if model == 'rf' else 'logistic regression'}), 95% subject-bootstrap CI;"
                  f" grey = chance (permutation null, 95th pct ≤ {null_hi:.2f})")
    ax.grid(axis="y", visible=False)
    save(fig, "probes_forest")


# ------------------------------------------------------------------ data figures
COCO_EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14),
              (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]


def read_frame(path, idx):
    try:
        import cv2
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, fr = cap.read()
        cap.release()
        if ok:
            return fr[:, :, ::-1]
    except ImportError:
        pass
    try:  # PyAV (also the backend of torchvision.io)
        import av
        with av.open(str(path)) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i >= idx:
                    return f.to_ndarray(format="rgb24")
    except ImportError:
        pass
    try:
        from torchvision.io import read_video
        v, _, info = read_video(str(path), start_pts=idx / 60, end_pts=idx / 60 + 0.1, pts_unit="sec")
        if len(v):
            return v[0].numpy()
    except Exception:
        pass
    try:  # imageio with its bundled ffmpeg binary (imageio-ffmpeg)
        import imageio.v2 as iio
        with iio.get_reader(str(path)) as rd:
            return np.asarray(rd.get_data(idx))
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        t = idx / 60
        raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                              "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
        if raw:
            import io
            return plt.imread(io.BytesIO(raw), format="png")
    raise RuntimeError("cannot read video frames: none of opencv, av, torchvision.io, imageio, ffmpeg works")


def pixelate(img, box, block=10):
    x0, y0, x1, y1 = [int(v) for v in box]
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return img
    img = img.copy()
    reg = img[y0:y1, x0:x1]
    b = max(2, min(block, (x1 - x0) // 2, (y1 - y0) // 2))
    small = reg[::b, ::b]
    img[y0:y1, x0:x1] = np.repeat(np.repeat(small, b, 0), b, 1)[: y1 - y0, : x1 - x0]
    return img


def fig_cameras():
    from eviora.io import data_root, load_metadata, pose_path
    from eviora.probes.pose import parse_keypoints
    meta = load_metadata("trimmed")
    root = data_root()
    rows = [("fall cohort\nfall forward", (meta["label"] == "fallforward") & meta["young"]),
            ("fall cohort\nlay (after the fall)", (meta["label"] == "lay") & meta["young"]),
            ("ADL cohort\nlay (in bed)", (meta["label"] == "lay") & ~meta["young"]),
            ("ADL cohort\nwalk", (meta["label"] == "walk") & ~meta["young"])]
    views = ["FV", "OV", "PTZ"]
    rng = np.random.default_rng(3)
    fig, axes = plt.subplots(len(rows), 3, figsize=(7.0, 1.55 * len(rows) + 0.3))
    for i, (title, m) in enumerate(rows):
        cand = meta[m & meta["FV"] & meta["OV"] & meta["PTZ"]]
        r = cand.iloc[rng.integers(len(cand))]
        for j, v in enumerate(views):
            ax = axes[i, j]
            ax.axis("off")
            kp = parse_keypoints(pd.read_csv(pose_path(r, v)))
            mid = len(kp["xy"]) // 2
            fidx = int(kp["frame"][mid]) if kp["frame"] is not None else mid
            try:
                img = read_frame(root / r[f"{v}_file_path"], fidx)
            except Exception as e:  # keep going without the image
                print(" frame not read:", e)
                img = np.ones((360, 640, 3))
            h, w = img.shape[:2]
            xy = kp["xy"][mid].astype(float)
            if np.nanmax(xy) <= 1.5:
                xy = xy * [w, h]
            head = xy[:5][np.isfinite(xy[:5]).all(1) & (xy[:5] != 0).all(1)]
            if len(head):  # pixelate the face (participants' privacy)
                pad = max(0.6 * np.ptp(head, 0).max(), 0.035 * max(h, w))
                img = pixelate(img, (*(head.min(0) - pad), *(head.max(0) + pad)), block=max(4, w // 80))
            ax.imshow(img)
            ok = np.isfinite(xy).all(1) & (xy != 0).all(1)
            for a, b in COCO_EDGES:
                if ok[a] and ok[b]:
                    ax.plot(*xy[[a, b]].T, color="#1baf7a", lw=1.1)
            ax.scatter(*xy[ok].T, s=4, color="#eda100", zorder=3)
            if i == 0:
                ax.set_title({"FV": "FV (CAM 1)", "OV": "OV (CAM 2)", "PTZ": "PTZ"}[v], fontsize=9)
        axes[i, 0].text(-0.04, 0.5, title, transform=axes[i, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=8)
    fig.subplots_adjust(wspace=0.03, hspace=0.06)
    save(fig, "cameras")


def fig_imu_examples():
    import re
    from eviora.io import data_root, imu_columns, load_metadata
    meta = load_metadata("trimmed")
    meta = meta[meta["IMU"]]
    rows = [("fall forward (fall cohort)", (meta["label"] == "fallforward") & meta["young"]),
            ("lay (fall cohort)", (meta["label"] == "lay") & meta["young"]),
            ("lay (ADL cohort)", (meta["label"] == "lay") & ~meta["young"]),
            ("walk (ADL cohort)", (meta["label"] == "walk") & ~meta["young"])]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e34948"]
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(len(rows), 1, figsize=(6.4, 1.2 * len(rows) + 0.4), sharex=True)
    for ax, (title, m) in zip(axes, rows):
        cand = meta[m]
        df = pd.read_csv(data_root() / cand.iloc[rng.integers(len(cand))]["IMU_file_path"])
        acc, _ = imu_columns(df)
        df[acc] = df[acc].apply(pd.to_numeric, errors="coerce").interpolate(limit_direction="both")
        t = np.arange(len(df)) / 60
        for s in range(1, 6):  # group the three axes of each sensor by the digit in the column name
            cols = [c for c in acc if re.search(rf"{s}\s*$", c)]
            if len(cols) == 3:
                ax.plot(t, np.linalg.norm(df[cols].to_numpy(float), axis=1), lw=0.9, color=colors[s - 1],
                        label=f"IMU {s}")
        ax.set_title(title, fontsize=8, loc="left")
        ax.set_ylabel("|a| (g)")
        ax.set_xlim(0, min(6, t[-1]) if len(t) else 6)
    axes[-1].set_xlabel("time (s), first 6 s of the segment")
    axes[0].legend(ncol=5, fontsize=7, loc="upper right")
    save(fig, "imu_examples")


MP_NAMES = ["nose", "l eye in", "l eye", "l eye out", "r eye in", "r eye", "r eye out", "l ear", "r ear", "mouth l",
            "mouth r", "l shoulder", "r shoulder", "l elbow", "r elbow", "l wrist", "r wrist", "l pinky", "r pinky",
            "l index", "r index", "l thumb", "r thumb", "l hip", "r hip", "l knee", "r knee", "l ankle", "r ankle",
            "l heel", "r heel", "l foot", "r foot"]


def fig_missing_keypoints(view="FV"):
    from eviora.io import load_metadata
    meta = load_metadata("trimmed")
    meta = meta[meta[view]].reset_index(drop=True)
    z = np.load(R / "probes" / f"pose_{view}.npz")
    mk = z["Mediapipe_mask"][:, :33]
    lay = (meta["label"] == "lay").to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 2.4))
    x = np.arange(33)
    for k, (young, c, lab) in enumerate(((True, YOUNG_C, "fall cohort"), (False, OLDER_C, "ADL cohort"))):
        sel = lay & (meta["young"].to_numpy() == young)
        ax.bar(x + (k - 0.5) * 0.4, np.nanmean(mk[sel], 0), width=0.38, color=c, label=f"{lab} (n = {sel.sum()})")
    ax.set_xticks(x, MP_NAMES, rotation=70, fontsize=6.5)
    ax.set_ylabel("share of frames missing")
    ax.set_title(f"MediaPipe keypoints missing on lay segments ({view})", fontsize=8.5, loc="left")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    save(fig, f"missing_keypoints_{view}")


def fig_mitigation():
    ci = pd.read_csv(R / "stats" / "probe_ci.csv", keep_default_na=False, na_values=[""])
    ci = ci[ci["source"] == "mitigation"].copy()
    ci["kind"] = ci["probe"].str.replace(r"_lambda[0-9.e-]+$", "", regex=True)
    ci["lam"] = ci["probe"].str.extract(r"_lambda([0-9.e-]+)$")[0].astype(float)
    fo = pd.read_csv(R / "mitigation" / "folds.csv")
    lams = sorted(ci["lam"].unique())
    x = np.arange(len(lams))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.6))
    ax = axes[0]
    series = [("adv_train_acc_lay", "adversary, training (cohort acc.)", OLDER_C, "s"),
              ("win_acc", "11-class window accuracy (test)", NEUTRAL, "D")]
    for col, lab, c, mk in series:
        g = fo.groupby("lambda")[col].agg(["mean", "std"]).reindex(lams)
        ax.errorbar(x, g["mean"], yerr=g["std"], color=c, marker=mk, ms=4, lw=1.5, capsize=2, label=lab)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("what the training sees", fontsize=8.5, loc="left")
    ax = axes[1]
    for kind, lab, c in [("P1_emb_lay", "P1: cohort from lay embedding", YOUNG_C),
                         ("P2_emb_first_second", "P2: fall from first-second embedding", "#1baf7a")]:
        d = ci[ci["kind"] == kind].set_index("lam").reindex(lams)
        ax.errorbar(x, d["auc"], yerr=[d["auc"] - d["auc_lo"], d["auc_hi"] - d["auc"]], color=c, marker="o", ms=4,
                    lw=1.5, capsize=2, label=lab)
    ax.axhspan(0.4, 0.57, color=NULL_C, alpha=0.6, lw=0, zorder=0)
    ax.set_ylim(0.4, 1.0)
    ax.set_title("what a fresh probe on held-out subjects sees", fontsize=8.5, loc="left")
    for ax, loc in zip(axes, ("center right", "lower left")):
        ax.set_xticks(x, [f"{v:g}" for v in lams])
        ax.set_xlabel("adversary weight λ")
        ax.legend(fontsize=7, loc=loc)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy")
    axes[1].set_ylabel("AUC (95% subject-bootstrap CI)")
    save(fig, "mitigation")


FIGS = {"confound_map": fig_confound_map, "leakage": fig_leakage, "probes_forest": fig_probes_forest,
        "cameras": fig_cameras, "imu_examples": fig_imu_examples, "missing_keypoints": fig_missing_keypoints, "mitigation": fig_mitigation}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=list(FIGS), default=list(FIGS))
    a = ap.parse_args()
    for name in a.only:
        try:
            FIGS[name]()
        except Exception as e:
            print(f"{name}: FAILED ({type(e).__name__}: {e})")
