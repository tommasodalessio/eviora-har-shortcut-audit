# Statistics

Subject-level bootstrap, B = 2000, 95% percentile intervals. p = one-sided Wald p for AUC > 0.5 (subject-bootstrap SE),
Holm-corrected within each family. 'CI > null' = lower bound above the 95th percentile of the subject
permutation null.

## Leakage: SEG vs SUBJ (5-fold CV, exact one-sided Mann-Whitney; folds are different partitions)

| Model | Metric | SEG mean ± sd | SUBJ mean ± sd | Diff | p | p Holm | External SEG / SUBJ |
|---|---|---|---|---|---|---|---|
| CNN | window_accuracy | 0.9536 ± 0.0054 | 0.9359 ± 0.0122 | +0.0177 | 0.0278 | 0.0833 | 0.9403 / 0.9444 |
| CNN | window_macro_f1 | 0.9135 ± 0.0085 | 0.8836 ± 0.0215 | +0.0299 | 0.0278 | 0.0833 | 0.9002 / 0.9024 |
| LSTM | window_accuracy | 0.9514 ± 0.0076 | 0.9319 ± 0.0155 | +0.0195 | 0.0476 | 0.0833 | 0.9454 / 0.9397 |
| LSTM | window_macro_f1 | 0.9055 ± 0.0145 | 0.8718 ± 0.0196 | +0.0337 | 0.0159 | 0.0635 | 0.8985 / 0.8875 |

## Probes: imu

| View | Probe | Model | n (subj) | AUC [95% CI] | Subject AUC [95% CI] | null 95th | CI > null | p Holm |
|---|---|---|---|---|---|---|---|---|
| - | P1_lay_cohort | logreg | 712 (104) | 0.969 [0.952, 0.983] | 0.992 [0.971, 1.000] | 0.548 | yes | <1e-16 |
| - | P1_lay_cohort | rf | 712 (104) | 0.969 [0.951, 0.983] | 1.000 [1.000, 1.000] | 0.521 | yes | <1e-16 |
| - | P1b_lay_cohort_sat | logreg | 712 (104) | 0.645 [0.577, 0.711] | 0.669 [0.561, 0.775] | - | - | 0.00025 |
| - | SAT_fall_from_clipping | logreg | 3705 (104) | 0.985 [0.980, 0.989] | - | - | - | <1e-16 |
| - | SAT_fall_from_clipping | rf | 3705 (104) | 0.980 [0.971, 0.988] | - | - | - | <1e-16 |
| - | REF_fall_full | logreg | 3705 (104) | 1.000 [1.000, 1.000] | - | - | - | <1e-16 |
| - | REF_fall_full | rf | 3705 (104) | 1.000 [1.000, 1.000] | - | - | - | <1e-16 |
| - | P1_lay_no_orientation | logreg | 712 (104) | 0.860 [0.806, 0.909] | 0.930 [0.873, 0.978] | 0.537 | yes | <1e-16 |
| - | P1_lay_no_orientation | rf | 712 (104) | 0.937 [0.905, 0.964] | 0.984 [0.962, 0.999] | 0.540 | yes | <1e-16 |
| - | P1_lay_gyro_only | logreg | 712 (104) | 0.851 [0.800, 0.897] | 0.942 [0.895, 0.980] | 0.567 | yes | <1e-16 |
| - | P1_lay_gyro_only | rf | 712 (104) | 0.904 [0.864, 0.940] | 0.969 [0.937, 0.992] | 0.538 | yes | <1e-16 |
| - | P1_lay_still_half_no_orientation | logreg | 356 (88) | 0.959 [0.932, 0.981] | 0.968 [0.928, 0.995] | 0.558 | yes | <1e-16 |
| - | P1_lay_still_half_no_orientation | rf | 356 (88) | 0.972 [0.953, 0.988] | 0.989 [0.969, 1.000] | 0.565 | yes | <1e-16 |
| - | SAT_clip_only | logreg | 3705 (104) | 0.587 [0.489, 0.684] | - | - | - | 0.81 |
| - | SAT_clip_only | rf | 3705 (104) | 0.587 [0.489, 0.684] | - | - | - | 0.81 |
| - | SAT_max_acc_only | logreg | 3705 (104) | 0.985 [0.979, 0.989] | - | - | - | <1e-16 |
| - | SAT_max_acc_only | rf | 3705 (104) | 0.979 [0.970, 0.987] | - | - | - | <1e-16 |

## Probes: p2_preonset

| View | Probe | Model | n (subj) | AUC [95% CI] | Subject AUC [95% CI] | null 95th | CI > null | p Holm |
|---|---|---|---|---|---|---|---|---|
| - | P2_all | logreg | 1024 (104) | 0.957 [0.936, 0.974] | 0.998 [0.993, 1.000] | 0.561 | yes | <1e-16 |
| - | P2_all | rf | 1024 (104) | 0.964 [0.948, 0.977] | 1.000 [1.000, 1.000] | 0.553 | yes | <1e-16 |
| - | P2_no_orientation | logreg | 1024 (104) | 0.906 [0.867, 0.940] | 0.984 [0.955, 1.000] | 0.548 | yes | <1e-16 |
| - | P2_no_orientation | rf | 1024 (104) | 0.943 [0.923, 0.962] | 1.000 [1.000, 1.000] | 0.524 | yes | <1e-16 |
| - | P2_gyro_only | logreg | 1024 (104) | 0.898 [0.869, 0.925] | 0.992 [0.977, 1.000] | 0.546 | yes | <1e-16 |
| - | P2_gyro_only | rf | 1024 (104) | 0.932 [0.912, 0.951] | 1.000 [1.000, 1.000] | 0.538 | yes | <1e-16 |
| - | P2_quiet_half_no_orientation | logreg | 513 (97) | 0.942 [0.919, 0.963] | 0.978 [0.943, 0.999] | 0.578 | yes | <1e-16 |
| - | P2_quiet_half_no_orientation | rf | 513 (97) | 0.950 [0.929, 0.969] | 0.986 [0.962, 1.000] | 0.537 | yes | <1e-16 |
| - | P2_motion_only | logreg | 1024 (104) | 0.652 [0.569, 0.732] | 0.605 [0.462, 0.750] | 0.529 | yes | 0.0028 |
| - | P2_motion_only | rf | 1024 (104) | 0.703 [0.653, 0.749] | 0.900 [0.830, 0.957] | 0.556 | yes | 1.1e-15 |
| - | P2_motion_matched_no_orientation | logreg | 393 (86) | 0.866 [0.808, 0.916] | 0.899 [0.826, 0.960] | 0.569 | yes | <1e-16 |
| - | P2_motion_matched_no_orientation | rf | 393 (86) | 0.887 [0.844, 0.923] | 0.921 [0.849, 0.974] | 0.590 | yes | <1e-16 |
| - | P2_motion_matched_motion_only | logreg | 393 (86) | 0.672 [0.601, 0.735] | 0.686 [0.569, 0.795] | 0.560 | yes | 1.2e-05 |
| - | P2_motion_matched_motion_only | rf | 393 (86) | 0.637 [0.581, 0.690] | 0.693 [0.575, 0.804] | 0.552 | yes | 1.5e-05 |
| - | P2_binmatched_no_orientation | logreg | 496 (103) | 0.873 [0.823, 0.921] | 0.936 [0.886, 0.981] | 0.553 | yes | <1e-16 |
| - | P2_binmatched_no_orientation | rf | 496 (103) | 0.920 [0.884, 0.951] | 0.979 [0.952, 0.997] | 0.533 | yes | <1e-16 |
| - | P2_binmatched_motion_only | logreg | 496 (103) | 0.470 [0.394, 0.543] | 0.456 [0.340, 0.573] | 0.556 | no | 1 |
| - | P2_binmatched_motion_only | rf | 496 (103) | 0.515 [0.469, 0.563] | 0.502 [0.387, 0.617] | 0.512 | no | 1 |

## Probes: pose

| View | Probe | Model | n (subj) | AUC [95% CI] | Subject AUC [95% CI] | null 95th | CI > null | p Holm |
|---|---|---|---|---|---|---|---|---|
| FV | P1_lay_body | logreg | 822 (104) | 0.961 [0.940, 0.979] | 0.991 [0.971, 1.000] | 0.561 | yes | <1e-16 |
| FV | P1_lay_body | rf | 822 (104) | 0.972 [0.959, 0.984] | 1.000 [0.997, 1.000] | 0.512 | yes | <1e-16 |
| FV | P1_lay_shape | logreg | 822 (104) | 0.964 [0.946, 0.981] | 0.991 [0.968, 1.000] | - | - | <1e-16 |
| FV | P1_lay_shape | rf | 822 (104) | 0.972 [0.958, 0.984] | 1.000 [0.997, 1.000] | - | - | <1e-16 |
| FV | P1_lay_motion | logreg | 822 (104) | 0.753 [0.715, 0.786] | 0.959 [0.918, 0.992] | - | - | <1e-16 |
| FV | P1_lay_motion | rf | 822 (104) | 0.787 [0.746, 0.828] | 0.924 [0.868, 0.971] | - | - | <1e-16 |
| FV | P1_lay_body_complete_frames | logreg | 822 (104) | 0.964 [0.946, 0.981] | 0.992 [0.973, 1.000] | 0.544 | yes | <1e-16 |
| FV | P1_lay_body_complete_frames | rf | 822 (104) | 0.974 [0.961, 0.985] | 0.999 [0.996, 1.000] | 0.515 | yes | <1e-16 |
| FV | P1_lay_context | logreg | 822 (104) | 0.983 [0.964, 0.996] | 0.988 [0.965, 1.000] | 0.549 | yes | <1e-16 |
| FV | P1_lay_context | rf | 822 (104) | 0.987 [0.962, 1.000] | 0.986 [0.957, 1.000] | 0.563 | yes | <1e-16 |
| FV | M_Mediapipe_mask_lay_cohort | logreg | 823 (104) | 0.763 [0.716, 0.808] | 0.926 [0.868, 0.973] | 0.538 | yes | <1e-16 |
| FV | M_Mediapipe_mask_lay_cohort | rf | 823 (104) | 0.846 [0.813, 0.876] | 0.976 [0.944, 0.998] | 0.562 | yes | <1e-16 |
| FV | M_Mediapipe_mask_all_cohort | logreg | 3935 (104) | 0.866 [0.848, 0.884] | 1.000 [1.000, 1.000] | 0.514 | yes | <1e-16 |
| FV | M_Mediapipe_mask_all_cohort | rf | 3935 (104) | 0.918 [0.904, 0.931] | 1.000 [1.000, 1.000] | 0.506 | yes | <1e-16 |
| FV | M_Mediapipe_mask_all_fall | logreg | 3935 (104) | 0.861 [0.839, 0.884] | - | - | - | <1e-16 |
| FV | M_Mediapipe_mask_all_fall | rf | 3935 (104) | 0.957 [0.945, 0.967] | - | - | - | <1e-16 |
| FV | M_Yolo_mask_lay_cohort | logreg | 823 (104) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 | no | 1 |
| FV | M_Yolo_mask_lay_cohort | rf | 823 (104) | 0.517 [0.387, 0.639] | 0.500 [0.374, 0.620] | 0.617 | no | 1 |
| FV | M_Yolo_mask_all_cohort | logreg | 3935 (104) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 | no | 1 |
| FV | M_Yolo_mask_all_cohort | rf | 3935 (104) | 0.502 [0.372, 0.623] | 0.476 [0.349, 0.601] | 0.625 | no | 1 |
| FV | M_Yolo_mask_all_fall | logreg | 3935 (104) | 0.500 [0.500, 0.500] | - | - | - | 1 |
| FV | M_Yolo_mask_all_fall | rf | 3935 (104) | 0.485 [0.386, 0.592] | - | - | - | 1 |
| FV | M_Yolo_coverage_lay_cohort | logreg | 823 (104) | 0.466 [0.355, 0.582] | 0.407 [0.291, 0.532] | - | - | 1 |
| FV | M_Yolo_coverage_all_fall | logreg | 3935 (104) | 0.538 [0.445, 0.634] | - | - | - | 1 |
| FV | Q_Yolo_conf_lay_cohort | logreg | 822 (104) | 0.901 [0.873, 0.926] | 0.997 [0.989, 1.000] | 0.543 | yes | <1e-16 |
| FV | Q_Yolo_conf_lay_cohort | rf | 822 (104) | 0.909 [0.884, 0.932] | 0.986 [0.961, 1.000] | 0.542 | yes | <1e-16 |
| FV | Q_Yolo_conf_all_fall | logreg | 3934 (104) | 0.959 [0.947, 0.970] | - | - | - | <1e-16 |
| FV | Q_Yolo_conf_all_fall | rf | 3934 (104) | 0.985 [0.978, 0.990] | - | - | - | <1e-16 |
| PTZ | P1_lay_body | logreg | 716 (104) | 0.974 [0.961, 0.986] | 1.000 [1.000, 1.000] | 0.550 | yes | <1e-16 |
| PTZ | P1_lay_body | rf | 716 (104) | 0.974 [0.960, 0.986] | 1.000 [1.000, 1.000] | 0.528 | yes | <1e-16 |
| PTZ | P1_lay_shape | logreg | 716 (104) | 0.967 [0.952, 0.980] | 1.000 [1.000, 1.000] | - | - | <1e-16 |
| PTZ | P1_lay_shape | rf | 716 (104) | 0.971 [0.958, 0.984] | 1.000 [1.000, 1.000] | - | - | <1e-16 |
| PTZ | P1_lay_motion | logreg | 716 (104) | 0.771 [0.723, 0.817] | 0.943 [0.896, 0.981] | - | - | <1e-16 |
| PTZ | P1_lay_motion | rf | 716 (104) | 0.788 [0.739, 0.833] | 0.908 [0.844, 0.960] | - | - | <1e-16 |
| PTZ | P1_lay_body_complete_frames | logreg | 716 (104) | 0.970 [0.957, 0.982] | 1.000 [1.000, 1.000] | 0.543 | yes | <1e-16 |
| PTZ | P1_lay_body_complete_frames | rf | 716 (104) | 0.971 [0.957, 0.984] | 1.000 [1.000, 1.000] | 0.521 | yes | <1e-16 |
| PTZ | P1_lay_context | logreg | 716 (104) | 0.944 [0.919, 0.966] | 0.983 [0.952, 1.000] | 0.560 | yes | <1e-16 |
| PTZ | P1_lay_context | rf | 716 (104) | 0.959 [0.935, 0.977] | 0.997 [0.990, 1.000] | 0.565 | yes | <1e-16 |
| PTZ | M_Mediapipe_mask_lay_cohort | logreg | 715 (104) | 0.740 [0.693, 0.785] | 0.934 [0.879, 0.981] | 0.570 | yes | <1e-16 |
| PTZ | M_Mediapipe_mask_lay_cohort | rf | 715 (104) | 0.843 [0.812, 0.874] | 0.981 [0.954, 0.998] | 0.549 | yes | <1e-16 |
| PTZ | M_Mediapipe_mask_all_cohort | logreg | 3722 (104) | 0.869 [0.852, 0.886] | 1.000 [1.000, 1.000] | 0.514 | yes | <1e-16 |
| PTZ | M_Mediapipe_mask_all_cohort | rf | 3722 (104) | 0.926 [0.915, 0.937] | 1.000 [1.000, 1.000] | 0.507 | yes | <1e-16 |
| PTZ | M_Mediapipe_mask_all_fall | logreg | 3722 (104) | 0.883 [0.864, 0.901] | - | - | - | <1e-16 |
| PTZ | M_Mediapipe_mask_all_fall | rf | 3722 (104) | 0.960 [0.945, 0.971] | - | - | - | <1e-16 |
| PTZ | M_Yolo_mask_lay_cohort | logreg | 716 (104) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 | no | 1 |
| PTZ | M_Yolo_mask_lay_cohort | rf | 716 (104) | 0.490 [0.371, 0.612] | 0.519 [0.389, 0.651] | 0.611 | no | 1 |
| PTZ | M_Yolo_mask_all_cohort | logreg | 3723 (104) | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.500 | no | 1 |
| PTZ | M_Yolo_mask_all_cohort | rf | 3723 (104) | 0.498 [0.386, 0.619] | 0.508 [0.388, 0.639] | 0.589 | no | 1 |
| PTZ | M_Yolo_mask_all_fall | logreg | 3723 (104) | 0.500 [0.500, 0.500] | - | - | - | 1 |
| PTZ | M_Yolo_mask_all_fall | rf | 3723 (104) | 0.494 [0.389, 0.597] | - | - | - | 1 |
| PTZ | M_Yolo_coverage_lay_cohort | logreg | 716 (104) | 0.464 [0.360, 0.570] | 0.386 [0.275, 0.502] | - | - | 1 |
| PTZ | M_Yolo_coverage_all_fall | logreg | 3723 (104) | 0.581 [0.492, 0.670] | - | - | - | 0.74 |
| PTZ | Q_Yolo_conf_lay_cohort | logreg | 716 (104) | 0.900 [0.872, 0.926] | 0.991 [0.973, 1.000] | 0.577 | yes | <1e-16 |
| PTZ | Q_Yolo_conf_lay_cohort | rf | 716 (104) | 0.877 [0.847, 0.906] | 0.992 [0.978, 1.000] | 0.534 | yes | <1e-16 |
| PTZ | Q_Yolo_conf_all_fall | logreg | 3723 (104) | 0.966 [0.958, 0.974] | - | - | - | <1e-16 |
| PTZ | Q_Yolo_conf_all_fall | rf | 3723 (104) | 0.988 [0.984, 0.992] | - | - | - | <1e-16 |

## Probes: mitigation

| View | Probe | Model | n (subj) | AUC [95% CI] | Subject AUC [95% CI] | null 95th | CI > null | p Holm |
|---|---|---|---|---|---|---|---|---|
| - | P1_emb_lay_lambda0 | logreg | 712 (104) | 0.907 [0.881, 0.934] | 0.987 [0.964, 1.000] | - | - | <1e-16 |
| - | P2_emb_first_second_lambda0 | logreg | 1024 (104) | 0.979 [0.968, 0.988] | 1.000 [1.000, 1.000] | - | - | <1e-16 |
| - | P2_model_fall_score_first_second_lambda0 | cnn | 1024 (104) | 0.948 [0.924, 0.967] | 0.994 [0.984, 1.000] | - | - | <1e-16 |
| - | P1_emb_lay_lambda0.3 | logreg | 712 (104) | 0.862 [0.828, 0.894] | 0.970 [0.940, 0.992] | - | - | <1e-16 |
| - | P2_emb_first_second_lambda0.3 | logreg | 1024 (104) | 0.975 [0.963, 0.986] | 1.000 [0.997, 1.000] | - | - | <1e-16 |
| - | P2_model_fall_score_first_second_lambda0.3 | cnn | 1024 (104) | 0.954 [0.932, 0.972] | 0.995 [0.986, 1.000] | - | - | <1e-16 |
| - | P1_emb_lay_lambda1 | logreg | 712 (104) | 0.881 [0.851, 0.910] | 0.981 [0.947, 1.000] | - | - | <1e-16 |
| - | P2_emb_first_second_lambda1 | logreg | 1024 (104) | 0.975 [0.963, 0.985] | 1.000 [0.997, 1.000] | - | - | <1e-16 |
| - | P2_model_fall_score_first_second_lambda1 | cnn | 1024 (104) | 0.953 [0.930, 0.970] | 0.994 [0.985, 1.000] | - | - | <1e-16 |
| - | P1_emb_lay_lambda3 | logreg | 712 (104) | 0.889 [0.857, 0.919] | 0.973 [0.933, 1.000] | - | - | <1e-16 |
| - | P2_emb_first_second_lambda3 | logreg | 1024 (104) | 0.971 [0.957, 0.983] | 0.999 [0.996, 1.000] | - | - | <1e-16 |
| - | P2_model_fall_score_first_second_lambda3 | cnn | 1024 (104) | 0.951 [0.927, 0.969] | 0.994 [0.982, 1.000] | - | - | <1e-16 |

## Mitigation (gradient reversal on lay): change in probe AUC vs lambda = 0

Paired subject bootstrap on the same segments/recordings; probe scores averaged over training seeds.

| Probe | lambda | n | Delta AUC [95% CI] | p Holm |
|---|---|---|---|---|
| P1_emb_lay | 0.3 | 712 | -0.045 [-0.069, -0.021] | 0.009 |
| P1_emb_lay | 1 | 712 | -0.027 [-0.047, -0.006] | 0.11 |
| P1_emb_lay | 3 | 712 | -0.019 [-0.039, +0.001] | 0.34 |
| P2_emb_first_second | 0.3 | 1024 | -0.003 [-0.007, -0.000] | 0.16 |
| P2_emb_first_second | 1 | 1024 | -0.003 [-0.008, +0.000] | 0.34 |
| P2_emb_first_second | 3 | 1024 | -0.007 [-0.013, -0.002] | 0.024 |
| P2_model_fall_score_first_second | 0.3 | 1024 | +0.006 [-0.001, +0.015] | 0.34 |
| P2_model_fall_score_first_second | 1 | 1024 | +0.005 [-0.003, +0.014] | 0.58 |
| P2_model_fall_score_first_second | 3 | 1024 | +0.003 [-0.004, +0.011] | 0.58 |

Task metrics (mean ± sd over folds x seeds):

| lambda | win_acc | win_macro_f1 | seg_acc | seg_fall_auc | adv_train_acc_lay |
|---|---|---|---|---|---|
| 0 | 0.9180 ± 0.0119 | 0.8586 ± 0.0198 | 0.9632 ± 0.0080 | 0.9993 ± 0.0013 | 0.8770 ± 0.0088 |
| 0.3 | 0.9189 ± 0.0135 | 0.8619 ± 0.0226 | 0.9644 ± 0.0100 | 0.9994 ± 0.0010 | 0.5116 ± 0.0403 |
| 1 | 0.9179 ± 0.0152 | 0.8608 ± 0.0217 | 0.9632 ± 0.0111 | 0.9994 ± 0.0010 | 0.4929 ± 0.0401 |
| 3 | 0.9208 ± 0.0153 | 0.8625 ± 0.0232 | 0.9663 ± 0.0115 | 0.9993 ± 0.0014 | 0.4757 ± 0.0411 |
