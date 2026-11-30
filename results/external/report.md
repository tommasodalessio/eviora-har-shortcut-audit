# External test: EVIORA (waist node 2) -> SisFall

SisFall: 4505 recordings, 38 subjects. ADL compared on the activities both age groups did: D01, D02, D03, D04, D05, D06, D07, D08, D09, D10, D11, D12, D13, D14, D15, D16, D17, D18, D19.
Threshold: 95% sensitivity on EVIORA (external) or on SisFall OOF (ceiling). FA = share of ADL recordings flagged as falls.

| Model | Setting | AUC [95% CI] | AUC young only | Sens young / older | FA young / older | FA diff young-older [95% CI] |
|---|---|---|---|---|---|---|
| rf | EVIORA subject-CV (in-domain) | 1.000 [1.000, 1.000] | - | - / - | - / - | - |
| rf | EVIORA -> SisFall (external) | 0.953 [0.941, 0.965] | 0.95 | 0.74 / 0.52 | 0.06 / 0.02 | +0.04 [+0.01, +0.07] |
| rf | SisFall subject-CV (ceiling) | 0.995 [0.993, 0.997] | 1.00 | 0.95 / 0.84 | 0.02 / 0.02 | +0.01 [-0.01, +0.02] |
| logreg | EVIORA subject-CV (in-domain) | 0.995 [0.993, 0.997] | - | - / - | - / - | - |
| logreg | EVIORA -> SisFall (external) | 0.794 [0.767, 0.823] | 0.76 | 0.78 / 0.55 | 0.36 / 0.20 | +0.15 [+0.10, +0.21] |
| logreg | SisFall subject-CV (ceiling) | 0.961 [0.952, 0.969] | 0.96 | 0.95 / 0.88 | 0.21 / 0.17 | +0.04 [-0.01, +0.09] |

False alarms per ADL activity (RF):

| activity | ext young | ext older | ceil young | ceil older |
|---|---|---|---|---|
| D01 | 0.00 | 0.00 | 0.00 | 0.00 |
| D02 | 0.00 | 0.00 | 0.00 | 0.00 |
| D03 | 0.17 | 0.40 | 0.00 | 0.00 |
| D04 | 0.39 | 0.69 | 0.04 | 0.00 |
| D05 | 0.00 | 0.00 | 0.00 | 0.00 |
| D06 | 0.41 | 0.20 | 0.12 | 0.00 |
| D07 | 0.00 | 0.00 | 0.00 | 0.00 |
| D08 | 0.01 | 0.01 | 0.00 | 0.01 |
| D09 | 0.00 | 0.00 | 0.00 | 0.00 |
| D10 | 0.02 | 0.03 | 0.01 | 0.01 |
| D11 | 0.08 | 0.04 | 0.03 | 0.01 |
| D12 | 0.00 | 0.00 | 0.00 | 0.00 |
| D13 | 0.00 | 0.00 | 0.02 | 0.00 |
| D14 | 0.00 | 0.00 | 0.09 | 0.17 |
| D15 | 0.00 | 0.00 | 0.00 | 0.00 |
| D16 | 0.00 | 0.00 | 0.00 | 0.00 |
| D17 | 0.00 | 0.00 | 0.00 | 0.00 |
| D18 | 0.21 | 0.00 | 0.09 | 0.00 |
| D19 | 0.16 | 0.00 | 0.02 | 0.00 |
