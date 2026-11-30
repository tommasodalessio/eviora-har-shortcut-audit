# SisFall ADL, young vs older, matched by activity (15 activities with >= 5 subjects per group)

| Model | Setting | Measure | Young - older [95% CI] |
|---|---|---|---|
| rf | external | false-alarm rate | -0.034 [-0.070, +0.007] |
| rf | external | mean ADL score | -0.015 [-0.055, +0.024] |
| rf | ceiling | false-alarm rate | -0.003 [-0.017, +0.011] |
| rf | ceiling | mean ADL score | -0.059 [-0.096, -0.024] |
| logreg | external | false-alarm rate | -0.005 [-0.059, +0.046] |
| logreg | external | mean ADL score | -0.022 [-0.038, -0.007] |
| logreg | ceiling | false-alarm rate | -0.014 [-0.058, +0.032] |
| logreg | ceiling | mean ADL score | -0.072 [-0.107, -0.031] |
| rf | external - ceiling | false-alarm rate | -0.031 [-0.067, +0.009] |
| rf | external - ceiling | mean ADL score | +0.044 [+0.013, +0.076] |
| logreg | external - ceiling | false-alarm rate | +0.009 [-0.041, +0.061] |
| logreg | external - ceiling | mean ADL score | +0.049 [+0.016, +0.078] |

False-alarm rate per activity:

          ext_rf young  ext_rf older  ceil_rf young  ceil_rf older  ext_logreg young  ext_logreg older  ceil_logreg young  ceil_logreg older  n_young  n_older
activity                                                                                                                                                      
D01               0.00          0.00           0.00           0.00              0.00              0.00               0.00               0.00       23       15
D02               0.00          0.00           0.00           0.00              0.04              0.20               0.00               0.07       23       15
D03               0.17          0.40           0.00           0.00              0.78              0.80               0.00               0.00       23       15
D04               0.39          0.69           0.04           0.00              0.48              1.00               0.04               0.08       23       13
D05               0.00          0.00           0.00           0.00              0.03              0.01               0.04               0.03       23       15
D07               0.00          0.00           0.00           0.00              0.00              0.00               0.00               0.00       23       15
D08               0.01          0.01           0.00           0.01              0.69              0.52               0.28               0.36       23       15
D09               0.00          0.00           0.00           0.00              0.06              0.11               0.04               0.14       23       14
D10               0.02          0.03           0.01           0.01              0.81              0.61               0.34               0.30       23       14
D11               0.08          0.04           0.03           0.01              0.87              0.60               0.76               0.56       23       15
D12               0.00          0.00           0.00           0.00              0.00              0.01               0.00               0.00       23       15
D14               0.00          0.00           0.09           0.17              0.10              0.07               0.40               0.48       23       15
D15               0.00          0.00           0.00           0.00              0.00              0.00               0.00               0.00       23       15
D16               0.00          0.00           0.00           0.00              0.00              0.00               0.00               0.01       23       15
D17               0.00          0.00           0.00           0.00              0.00              0.00               0.00               0.09       22       15
