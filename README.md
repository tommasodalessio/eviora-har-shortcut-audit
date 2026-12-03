# Recognising the fall or the person? A cohort-shortcut audit of EVIORA-HAR

In [EVIORA-HAR](https://doi.org/10.1016/j.dib.2026.113285) (104 participants, five IMUs, three cameras) every fall is performed by 33 young men in a laboratory and every activity of daily living (ADL) by 71 older adults at home. The fall label is therefore the same as the cohort. This repository asks whether a model trained on the dataset detects the **fall** or recognises the **person**. It contains the code, the result tables and the figures of a university project (UiA, IKT 455-G, autumn 2026). The written report is kept separately.

## Main results

| Question | Result |
|---|---|
| Does the published usability table (Table 9) leak subjects? | Yes. Grouping CV folds by segment instead of by participant inflates window accuracy by about **2 points** (CNN 95.4 vs 93.6). This is a small correction. |
| Can the cohort be read from an activity both cohorts perform (`lay`)? | Yes. IMU AUC **0.97** [0.95, 0.98], body keypoints **0.97**, MediaPipe missing-keypoint mask **0.85**, YOLO confidence **0.88–0.91**. The permutation null is about 0.5. |
| Is the fall predictable before it happens? | Yes. From the first second of the untrimmed IMU recording, with motion matched between classes, AUC **0.92**, while motion-only features are at chance (0.52). |
| Can adversarial training remove the shortcut? | No. A gradient-reversal adversary on `lay` is driven to chance at no cost in accuracy, but a fresh probe on held-out participants still recovers the cohort (AUC **0.86–0.89**). |
| Does a detector trained on EVIORA-HAR work elsewhere? | Partly. On SisFall a waist-sensor model ranks falls well (AUC **0.953** vs **0.995** for the same model trained on SisFall), with no age bias in false alarms, but its EVIORA-calibrated threshold catches **74 %** of falls instead of 95 %. |

All probes use subject-level 5-fold cross-validation, subject-level permutation nulls and subject-bootstrap 95 % intervals with Holm correction. Full tables: [`results/stats/report.md`](results/stats/report.md) and [`results/external/report.md`](results/external/report.md).

**Conclusion:** high accuracy on EVIORA-HAR is not evidence of fall detection in older adults. Use participant-level splits and bridge-class probes, and validate on data where the same people both fall and perform ADL.

## Repository structure

```
notebooks/audit.py            data audit against the paper (counts, demographics, pairing, IMU range, pose quality)
notes/notes.md                audit notes, Table 9 protocol, assumptions
src/eviora/
  io/                         loader: metadata, IMU, keypoints (reads $EVIORA_ROOT)
  eval/splits.py              subject-level 5-fold split
  eval/stats.py               subject bootstrap, permutation null, Holm
  probes/                     IMU and pose features, cross-validation helpers
  external/sisfall.py         SisFall loader and orientation-invariant window features
scripts/                      one script per experiment (see "How to run")
splits/subject_5fold_seed0.csv  the split used everywhere
results/                      small result tables, logs and out-of-fold predictions (no raw data)
figures/                      figures (PDF + PNG), made by scripts/make_figures.py
tests/                        unit tests (synthetic data) and leakage tests (real data)
```

## Getting the data

**Neither dataset is included in this repository, and neither may be redistributed through it.**

- **EVIORA-HAR**: Zenodo record [22239523](https://zenodo.org/records/22239523) (DOI 10.21227/2zvc-nb24), licence CC BY-NC, about 131 GB of zip files. `scripts/download_eviora.py` downloads every file of the record into the current folder, resuming interrupted downloads and checking the checksums. Unzip into a folder that contains `Participant-data.csv`, then set `EVIORA_ROOT` to it:
  ```bash
  mkdir -p ~/eviora-har/data && cd ~/eviora-har/data && python3 /path/to/repo/scripts/download_eviora.py
  # unzip ... into ~/eviora-har/data/extracted
  export EVIORA_ROOT=~/eviora-har/data/extracted   # this is also the default
  ```
- **SisFall** (Sucerquia et al., 2017): the original download page is offline. We used the authors' release as mirrored at [Fall-Prevention-Team/sisfallData](https://github.com/Fall-Prevention-Team/sisfallData), which has folders `SA01 … SE15` and no licence file. Clone it to `~/eviora-har/data/sisfall`, or pass `--sisfall <folder>`.
- **Table 9 reproduction only**: the authors' training script `Table9-experiment/1_EVIORA_Unimodal_v1_1.py` comes with the Zenodo release. It is not copied here.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt pytest
export PYTHONPATH=src
```

The results were produced with scikit-learn 1.5.2 and PyTorch 2.6 (CUDA), with NumPy 1.x. Only `mitigate_grl.py` needs a GPU. `make_figures.py` reads video with PyAV, torchvision or imageio, whichever is installed. Be careful not to upgrade NumPy to 2.x in an environment whose PyTorch was built against NumPy 1.x.

## How to run

Run everything from the repository root with `PYTHONPATH=src`. Each script documents its options in its docstring. The steps are listed in the order of the project:

| # | Step | Command | Output |
|---|---|---|---|
| 1 | Data audit | `python3 notebooks/audit.py`, `python3 scripts/check_table5.py` | `results/audit/` |
| 2 | Subject split + leakage test | `python3 scripts/make_splits.py`, `python3 tests/test_splits.py` | `splits/` |
| 3 | Table 9 reproduction | `python3 scripts/build_table9_windows.py`, then run the authors' script on `runs/table9/DATASET_SEG` (unchanged) and on a copy with the one-line `# PATCH` in `create_folds` that groups folds by subject (see `notes/notes.md`, Section 7) | `results/table9/` |
| 4 | IMU probes (P1, SAT, REF) | `python3 scripts/probe_imu.py` | `results/probes/` |
| 5 | Pre-onset probe (P2) | `python3 scripts/probe_p2_preonset.py` | `results/probes/` |
| 6 | Pose probes | `python3 scripts/probe_pose.py --inspect`, then `python3 scripts/probe_pose.py` | `results/probes/` |
| 7 | Mitigation (GRL) | `python3 -u scripts/mitigate_grl.py` (`--quick` for a smoke test) | `results/mitigation/`, `results/probes/oof/mitigation.csv.gz` |
| 8 | SisFall external test | `python3 scripts/identify_imu_nodes.py`, `python3 -u scripts/external_sisfall.py --sisfall <dir>`, `python3 scripts/external_sisfall_age.py` | `results/external/` |
| 9 | Statistics | `python3 scripts/stats_report.py` | `results/stats/` |
| 10 | Figures | `python3 scripts/make_figures.py` (`--only confound_map leakage probes_forest mitigation` works without the data) | `figures/` |

Steps 9 and 10 (results-only figures) run from the tables already in `results/`, so they need no data. Steps 1 to 8 need `EVIORA_ROOT`. The results were produced on a university GPU server; the probe and SisFall scripts use all CPU cores (`--jobs` where available).

Unit tests that need no data:

```bash
PYTHONPATH=src pytest tests/test_stats.py tests/test_pose_features.py tests/test_sisfall.py
```

## Licences and data use

- **Code** (`src/`, `scripts/`, `notebooks/`, `tests/`): MIT, see [`LICENSE`](LICENSE).
- **EVIORA-HAR** is © Wibowo, Fatichah and Suciati, licence CC BY-NC. This repository contains no raw recordings. `results/` holds tables derived from the data (counts, per-segment features and predictions), and `figures/cameras.*` holds a few video frames with the faces pixelated and the released keypoints drawn on them. These derived files are shared with attribution and for non-commercial academic use only, under the dataset's licence. They are not covered by the MIT licence.
- **SisFall** is © Sucerquia, López and Vargas-Bonilla (2017). It is used only to compute the results reported here. `results/external/sisfall_recordings.csv` holds per-recording model outputs, not signals.
- Please cite the original datasets if you use this work (see Citation below).

## Use of AI tools

This project was carried out with the help of Claude (Anthropic; Claude Code), as permitted by the course. Claude was used for project planning, for writing and testing most of the code, for proposing controls and statistical methods, for a first draft of the report, and for English editing. The author chose the project and its scope, decided and approved each step, ran all experiments on the university server, checked the outputs, and takes responsibility for the content. Commits written with Claude carry a `Co-Authored-By` trailer. The complete declaration is in the "Declaration of AI Assistance" section of the report.

## Citation

```
T. D'Alessio, "Recognising the fall or the person? A cohort-shortcut audit of EVIORA-HAR",
course report, IKT 455-G, University of Agder, 2026.
```

Datasets:

- I. K. Wibowo, C. Fatichah, N. Suciati, "EVIORA-HAR: A multimodal dataset for elderly activity recognition and safety-controlled fall detection using wearable inertial sensors and multi-view cameras", *Data in Brief* 69 (2026) 113285, doi:10.1016/j.dib.2026.113285.
- A. Sucerquia, J. D. López, J. F. Vargas-Bonilla, "SisFall: A Fall and Movement Dataset", *Sensors* 17(1) (2017) 198, doi:10.3390/s17010198.
