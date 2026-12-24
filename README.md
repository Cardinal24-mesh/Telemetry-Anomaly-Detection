# Spacecraft Telemetry Anomaly Detection (NASA SMAP/MSL)

Find unusual behavior in spacecraft sensor data.

Data: [SMAP/MSL](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
from Hundman et al. (2018). 81 channels, 104 labeled events in my run.

## Method
1. **Baseline:** rolling z-score (window 100, threshold from training data).
2. **LSTM:** 2 layers, 80 units; predicts the next value from the last 250.
3. **State-space model (SSM):** Mamba-style (`mambapy`), 2 layers, width 64.
4. **LSTM + flat rule:** also flags a value that stays unchanged longer
   than it ever did in training.

The neural models flag unusually large smoothed prediction errors, using a
dynamic threshold computed from past errors only. The first 70 test steps
of each channel are not flagged by it.

## Results (all channels, 10 training epochs)
| Metric | Z-score | LSTM | LSTM + flat | SSM |
|---|---|---|---|---|
| Events detected (of 104) | 81 | 81 | **85** | 79 |
| False alarms per channel | 28.7 | **4.4** | 5.5 | 5.3 |
| Range F1 | 0.159 | **0.236** | 0.209 | 0.205 |
| Point F1 | 0.166 | **0.301** | 0.272 | 0.278 |
| Point-adjusted F1 | **0.677** | 0.626 | 0.568 | 0.617 |
| Mean delay (steps) | 102 | 121 | **80** | 149 |

The LSTM detected as many events as the baseline with about 85% fewer false
alarms. The flat rule caught 4 more events at the cost of more false alarms.
The SSM did not improve on the LSTM.

![P-1 test data with labeled anomalies](results/p1_overview.png)

## Window-length check (z-score only)
| Window | 25 | 50 | 100 | 250 |
|---|---|---|---|---|
| Events detected | 87 | 86 | 81 | 78 |
| Range F1 | 0.144 | 0.159 | 0.159 | 0.152 |
| False alarms per channel | 30.4 | 30.2 | 28.7 | 28.2 |

This is a sensitivity check on test data, not a way of choosing the window.

On channel P-1, the z-score scored **0.98 point-adjusted F1 but 0.04 point F1**,
because one hit gets credit for an entire anomaly.

## Limitations
- The benchmark has been criticized for label quality and easy anomalies.
- One random seed, 10 training epochs in the full run, and no pruning of alarms.
- Only the first telemetry column is predicted.
- All range and point F1 scores are low.
- Some channels change behavior between train and test.
- Delay only counts detected events, which differ between models.
- The flat rule was inspired by P-1's test labels.
- On P-1, forecast errors were not higher during anomalies.

## How to run
Open the notebook in Colab (T4 GPU), upload the dataset zip when asked,
and run the cells in order. The full run takes over an hour.

Built with help from Claude.

Code license: MIT. The data has its own terms.
