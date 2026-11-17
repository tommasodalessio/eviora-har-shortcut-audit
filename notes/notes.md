# Initial data audit – EVIORA-HAR

- **Scripts:** `notebooks/initial_audit.py` (main audit), `scripts/check_table5.py` (Table 5 discrepancy).
- **Outputs:** `results/audit/*.csv`
- **Sources:** Wibowo, Fatichah & Suciati, *Data in Brief* 69 (2026) 113285; Zenodo record 22239523 (metadata CSVs, `Participant-data.csv`, `Table9-experiment/`).
- **Scope:** check that the released data match the paper, and look for anything other than the activity itself that separates the two cohorts (candidate shortcuts). This is done before any modelling.
- **Authors:** we do not contact the authors. Open questions are recorded in Section 8 as explicit assumptions.

---

## 1. Integrity against the paper

| Check | Result |
|---|---|
| Untrimmed recordings per activity and modality (Table 2, p. 5) | match exactly |
| Total durations per modality (Table 2) | match (FV 433.34, OV 430.97, PTZ 401.73, IMU 402.66 min) |
| Trimmed segments per class and modality (Table 3, p. 6) | match exactly, after label normalisation |
| Modality pairs, untrimmed (Table 5, p. 7) | match |
| Modality pairs, trimmed (Table 5) | IMU–PTZ **3701** vs 3705; all four **3400** vs 3489 (explained below) |
| Every file listed in the metadata exists on disk | yes |
| Demographics (Table 6, p. 7) | match; exact ages are available in `Participant-data.csv` |

### Table 5 trimmed discrepancy, explained

`scripts/check_table5.py` tests seven ways of counting pairs.

- **IMU–PTZ (3705 in the paper):** 3705 is the total number of IMU segments. The paper treats every IMU segment as paired with PTZ. In the metadata, 4 IMU rows have no PTZ file: S03 A04 T4 (seg 1–2) and S05 A05 T3 (seg 1–2). The true number of row-level pairs is therefore 3701.
- **All four modalities (3489 in the paper):** the paper's count is reproduced by taking, for each recording, `min(#IMU segments, #FV&OV segments)`. With IMU&PTZ this gives 3485, short by exactly the 4 rows above. This is matching by segment count per recording, not by segment correspondence. Because the two groups were segmented independently (Section 4), equal counts do not guarantee that segments correspond.
- **Decision:** for any multimodal work we use the strict row-level count (3400 four-modality segments).

---

## 2. Cohort confound (core of the project)

| | Fall cohort | ADL cohort |
|---|---|---|
| Subjects | 33 | 71 |
| Age | 18–24 (21.0 ± 1.3) | 60–93 (69.1 ± 7.3) |
| Sex | 33 M / 0 F | 23 M / 48 F |
| Subject-ID prefix | `SA` (all 33) | `S` (all 71) |
| Setting | laboratory, falls onto a mattress | participants' homes |
| Activities | A06–A08 (falls) | A01–A05 (ADL) |

- The `cohort` column in the metadata and the `SA` prefix agree for all 104 subjects. The paper states which cohort performed which activities, but it does not document the prefix.
- **Consequence:** the fall label is fully determined by cohort, by sex, and by the subject-ID prefix in every file name. Anything that reveals the cohort also reveals the label.
- **Rule for our code:** cohort is always read from `Participant-data.csv`. File names and IDs are never used as model inputs.

---

## 3. Confound map: class × cohort

Trimmed segments. Every class occurs in one cohort only, with these exceptions:

| Class | IMU, fall cohort (from A06–A08) | IMU, ADL cohort | FV, fall cohort | FV, ADL cohort |
|---|---|---|---|---|
| lay | 398 | 314 | 482 | 341 |
| stand | 0 | – | 12 | – |

- In the fall cohort, `lay` is the person lying on the mattress after the fall. In the ADL cohort, it is lying on a bed at home.
- **Consequence:** `lay` is the only usable *bridge class*, meaning the same activity performed by both cohorts. It is the basis of probe P1 (predict cohort from `lay` segments only). The 12 `stand` segments, which exist in FV only, are too few to act as a bridge.
- IMU and FV counts differ because the two acquisition groups were segmented separately.

---

## 4. Boundary mismatch between acquisition groups

The data were recorded by two separate systems: IMU + PTZ, and FV + OV. The paper states that they are not synchronised frame by frame. We measured how far apart the segment boundaries are, using |PTZ duration − FV duration| for the same metadata row.

- **26.8 %** of paired segments differ by more than 1 s.
- Worst class: **walk**, with a mean difference of 2.98 s and 57 % above 1 s. Walk also has a different number of segments per group (PTZ 405, FV 340). For example, S01 walk seg 1 lasts 3.2 s in PTZ and 12.2 s in FV.
- Other classes above 1 s: sit-lay 40 %, lay-sit 38 %, sit 33 %.
- **Consequence:** there is no frame-level fusion across groups. Any analysis that crosses groups works at segment level, and we report this as a limitation. Within a group (IMU + PTZ, or FV + OV) the problem does not arise.

---

## 5. IMU signal

Columns: `Ax1…Az5`, `Gx1…Gz5`, for 5 nodes × accelerometer and gyroscope × 3 axes, sampled at 60 Hz.

- **Units:** g. The maximum |acc| over all files is **≈ 2.14 g**.
- **Range differs from the paper:**
  - the accelerometer saturates at ≈ ±2.14 g, while the paper states ±4 g. The sensor was probably configured to ±2 g; this is inferred, not confirmed.
  - the gyroscope reaches **508 °/s**, while the paper states ±250 °/s.
- **Saturation:** a sample counts as saturated when |acc| ≥ 0.99 × the global maximum. Files with at least one saturated sample, by activity:

| Activity | Files with saturation |
|---|---|
| A06 fall forward | 56 / 132 |
| A07 fall sideward | 9 / 131 |
| A08 fall backward | 21 / 132 |
| A01–A05 (ADL) | 1 file in total (A04) |

- **Missing values:** 0.5–1 % of samples are NaN. Our loader interpolates them linearly in time.
- **Consequence:** clipping is a candidate shortcut. "The signal hits ±2.14 g" almost means "fall". This is partly physical, because real falls have strong impacts. But here the impacts come from young adults falling onto a mattress, and clipping removes the peak amplitude. A sensor set to ±8 g or ±16 g would never clip, so a model that relies on clipping would not transfer.
- **Planned controls:**
  1. a saturation-only probe: does the fraction of clipped samples alone detect falls?
  2. re-evaluating the models with saturated windows masked.

---

## 6. Pose keypoints

Measured on a random sample of 150 trimmed segments per view (seed 0).

MediaPipe share of missing values:

| View | Fall cohort | ADL cohort |
|---|---|---|
| FV (CAM 1) | 0.206 | 0.077 |
| OV (CAM 2) | 0.548 | 0.451 |
| PTZ | 0.169 | 0.074 |

YOLO frame coverage (frames with a detection ÷ expected frames) is 0.88–0.997, lowest for OV in the fall cohort.

- **Consequence:** the pattern of missing keypoints alone can predict the cohort, and therefore the label. We add a missingness-only probe whose features are the NaN mask only.
- We prefer YOLO keypoints for pose models. OV is the weakest view.

- **Pose probes (script `scripts/probe_pose.py`, features in `src/eviora/probes/pose.py`).** Views FV and PTZ, subject 5-fold CV, chance by subject-level label shuffling.
  - *P1-pose*: cohort from `lay` only, YOLO keypoints. Feature blocks are kept apart: `body` (shape + motion, position and scale removed), `context` (position/size in pixels = camera set-up), and `body_complete_frames`.
  - *Why the complete-frames control*: missing keypoints change the bbox, the centroid and the number of frames averaged, so `body` can read the mask indirectly. On synthetic data with random coordinates and only a missingness gap, `body` reached AUC ≈ 0.78. The control uses only frames where every keypoint is present, with a fixed budget of 15 frames (and 15 consecutive pairs for motion) per segment.
  - *M (missingness only)*: features are only the mask (per-keypoint missing fraction, frames with any/all missing, longest run, switches), plus YOLO coverage. Targets: cohort on `lay`, cohort on all segments, fall vs non-fall. MediaPipe (NaN) and YOLO ((0, 0) or NaN).
  - *Q*: YOLO confidence only (quality, not missingness).
  - The CSV layout is detected from the header; check it with `--inspect` before the full run.

- **Pose probe results (2026-11-17, `results/probes/probe_pose.csv`).** AUC logreg / RF, subject CV; chance (subject shuffle) 0.44–0.49, 95th pct ≤ 0.57.

  | Probe (cohort from `lay` unless noted) | FV | PTZ |
  |---|---|---|
  | P1 body (YOLO shape + motion, position/scale removed) | 0.96 / 0.97 | 0.97 / 0.97 |
  | P1 shape only | 0.96 / 0.97 | 0.97 / 0.97 |
  | P1 motion only | 0.75 / 0.79 | 0.77 / 0.79 |
  | P1 context (5 feats: person size/position in px) | 0.98 / 0.99 | 0.94 / 0.96 |
  | M MediaPipe NaN mask, `lay` | 0.76 / 0.85 | 0.74 / 0.84 |
  | M MediaPipe NaN mask, cohort on all segments | 0.87 / 0.92 | 0.87 / 0.93 |
  | M MediaPipe NaN mask, fall vs non-fall | 0.86 / 0.96 | 0.88 / 0.96 |
  | M YOLO mask / coverage | 0.50 (YOLO never leaves a keypoint empty) | 0.50 |
  | Q YOLO confidence, `lay` | 0.90 / 0.91 | 0.90 / 0.88 |
  | Q YOLO confidence, fall vs non-fall | 0.96 / 0.99 | 0.97 / 0.99 |

  - YOLO always outputs all 17 keypoints, so its "missingness" lives in the confidence (Q), not in the mask; the complete-frames control is therefore identical to `body` for YOLO.
  - On `lay` the overall MediaPipe missing share is the same in both cohorts (FV 0.22 vs 0.24), yet the per-keypoint pattern gives AUC 0.85: WHICH joints are lost differs (bed/mattress occlusion), not how many.
  - The 2D normalised shape still contains the camera viewpoint (lab camera vs home camera), so P1-pose measures cohort + set-up, not the body alone. The context probe shows the set-up alone (5 numbers) is enough. Motion only (0.75–0.79) is the closest to a "person" signal and is well above chance.

---

## 7. Evaluation protocol of the paper's Table 9

Source: `Table9-experiment/1_EVIORA_Unimodal_v1_1.py` and its README.

- **Inputs:** the script reads pre-cut windows (60 samples, stride 30) arranged in fixed `train/` and `test/` folders. These inputs are **not included** in the Zenodo release.
- **Cross-validation:** `StratifiedGroupKFold` with 5 folds inside the fixed training partition. The groups are the **annotated segment** (trimmed data) or the **recording** (untrimmed data), not the subject.
- **Subject independence:** the setting is `REQUIRE_SUBJECT_INDEPENDENT = False`. The same subject can appear in both training and validation folds.
- **Reported metric:** Table 9 reports `cv_window_accuracy` and `cv_window_macro_f1`, meaning window-level scores from that cross-validation (mean ± SD over folds).
- **Consequence:** Table 9 is affected by subject leakage. Example: trimmed IMU with the CNN, 94.91 ± 0.64 accuracy and 90.71 ± 1.29 macro-F1. The paper presents Table 9 as a usability check, not as a benchmark, so we describe this neutrally and quantify the effect.
- **Our reproduction** (`scripts/build_table9_windows.py`):
  - we rebuild the trimmed IMU windows using the same rules;
  - we run the authors' script twice on identical data:
    - **SEG** is the unmodified code (folds grouped by segment);
    - **SUBJ** changes one line in `create_folds`, marked `# PATCH`, so that folds are grouped by subject. Aggregating window predictions per segment is unchanged.
  - the difference SEG − SUBJ is the inflation caused by subject leakage.

---

## 8. Open questions and the assumptions we use

| Question | Assumption |
|---|---|
| Canonical index of the data | metadata CSVs filtered to `exclusion_status == "included"` |
| How Table 5 "complete sets" are counted | the paper uses per-recording count matching (Section 1); we use strict row-level correspondence |
| Real IMU range (±2 vs ±4 g; gyro > 250 °/s) | use raw values, no rescaling; flag clipping |
| Exact fall-onset timestamps | derived from the trimmed segment boundaries |
| Synchronisation between acquisition groups | none; cross-group analysis at segment level only |
| Background and scene (laboratory vs home) | documented as part of the cohort confound; tested by probe P3 |
| The authors' fixed train/test partition for Table 9 | unknown; our test set is the subjects of fold 4 in `splits/subject_5fold_seed0.csv` |

---

## 9. Consequences for the project

1. **Splits:** every experiment uses subject-level 5-fold CV stratified by cohort (`splits/subject_5fold_seed0.csv`). Leakage tests are in `tests/test_splits.py`.
2. **P1 (bridge class):** predict cohort from `lay` segments only, on IMU and on pose (FV / PTZ).
3. **P2 (pre-onset):** predict from the first second of standing before the movement. We need to check, file by file, that such a window exists.
4. **P3 (background only):** predict the label from RGB frames with the person masked out.
5. **Additional shortcut probes:** IMU saturation (Section 5) and pose missingness (Section 6).
6. **Leakage inflation:** compare Table 9 as published (SEG) with a subject-level protocol (SUBJ), using the authors' own code.
