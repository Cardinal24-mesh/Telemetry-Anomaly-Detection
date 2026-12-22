# Spacecraft Telemetry Anomaly Detection (NASA SMAP/MSL)

Find unusual behavior in spacecraft sensor data.

Data: [SMAP/MSL](https://www.kaggle.com/datasets/patrickfleith/nasa-anomaly-detection-dataset-smap-msl)
from Hundman et al. (2018). 81 channels, 104 labeled events in my run.

## Method
1. **Baseline:** rolling z-score (window 100, threshold from training data).
2. **LSTM:** 2 layers, 80 units; predicts the next value from the last 250.
3. **State-space model:** Mamba-style (`mambapy`), 2 layers, width 64.

Models 2 and 3 flag unusually large smoothed prediction errors

## Results (all channels, 10 training epochs)
| Metric | Z-score | LSTM | SSM |
|---|---|---|---|
| Events detected (of 104) | **81** | 74 | 73 |
| False alarms per channel | 28.7 | **4.3** | 4.4 |
| Range F1 | 0.159 | **0.194** | 0.184 |
| Point F1 | 0.166 | **0.212** | 0.203 |
| Point-adjusted F1 | 0.677 | 0.672 | 0.658 |
| Mean delay (steps) | **102** | 142 | 169 |

The Mamba-style model did not improve on the LSTM.Both networks raised
about 85% fewer false alarms than the baseline but missed more events.

![P-1 test data with labeled anomalies](results/p1_overview.png)

## Window-length check (z-score only)
| Window | 25 | 50 | 100 | 250 |
|---|---|---|---|---|
| Events detected | 87 | 86 | 81 | 78 |
| Range F1 | 0.144 | 0.159 | 0.159 | 0.152 |
| False alarms per channel | 30.4 | 30.2 | 28.7 | 28.2 |

On channel P-1, the z-score scored **0.98 point-adjusted F1 but 0.04 point F1**.
One hit gets credit for an entire anomaly.

## Limitations
- The benchmark has been criticized for label quality and easy anomalies.
- One random seed with only 10 training epochs in the full run.No pruning.
- All range and point F1 scores are low.
- Some channels change scale between train and test.
- Delay only counts detected events, which differ between models.
- On P-1, forecast errors fell during anomalies, so the networks struggled.

## How to run
Open the notebook in Colab (T4 GPU), upload the dataset zip when asked,
and run the cells in order. The full run takes over an hour.

Code license: MIT. The data has its own terms.
