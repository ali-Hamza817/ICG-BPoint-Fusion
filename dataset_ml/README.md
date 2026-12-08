# ML-ready dataset: every usable beat of all 39 patients in one place

11,694 beats (EmpkinS 4,936 / Guardian 6,758), 39 patients. Source: public datasets of Abel et al. 2026. Built by `pipeline/30_ml_dataset.py`.
Row i of every array and of `beats_index.csv` is the same beat.

| File | What it is |
|---|---|
| `dataset_ml.npz` | all arrays (below), 76 MB |
| `beats_index.csv` | one row per beat, readable in Excel: patient, phase, beat id, **fold5**, Q, B, PEP, C, RR, HR, rater-2 B and PEP |
| `features_465_columns.txt` | names of the 465 features, in column order |
| `explore_dataset.py` | prints the structure, any patient, any beat; exports one patient to CSV; shows the subject-wise CV loop |

## Arrays in `dataset_ml.npz`
| Array | Shape | Meaning |
|---|---|---|
| `ecg`, `icg` | (11694, 701) | one window per beat, R-100 ms .. R+600 ms, 1 kHz. ICG = dZ/dt, band-pass 0.5-40 Hz. ECG = neurokit-cleaned. Column j = time (j-100) ms after R |
| `t_ms_after_R` | (701,) | the time axis |
| `X465` | (11694, 465) | Sheikh's 465 features (450 waveform values + 15 shape measurements) |
| `feature_names` | (465,) | names of the columns of `X465` |
| `B_ms`, `Q_ms`, `PEP_ms`, `C_ms`, `C_amplitude` | (11694,) | labels of rater 1. **PEP = B - Q.** Times in ms after R |
| `RR_prev_ms` | (11694,) | interval to the previous beat (missing for the first beat of a recording) |
| `patient`, `dataset`, `phase`, `beat_id` | (11694,) | which patient, EmpkinS or Guardian, recording phase, label id |
| `fold5` | (11694,) | 0-4: the subject-wise fold of our experiments. All beats of one patient have the same fold |

## Using it for ML (no patient ever sits in both train and test)
```python
import numpy as np
d = np.load("dataset_ml.npz")
X, y, fold = d["X465"], d["B_ms"], d["fold5"]      # target: B point in ms after R (PEP_ms is the other target)
for k in range(5):
    train, test = fold != k, fold == k              # train on 4 folds, test on the 5th
    ...                                             # fit on X[train], y[train]; evaluate on X[test], y[test]
```
Cross-dataset test: `train = d["dataset"] == "EmpkinS"`, `test = d["dataset"] == "Guardian"` (and the reverse).
For deep learning use `ecg` and `icg` (701 samples per beat) instead of `X465`.

## Notes
- Only usable beats are included: clean B and Q label (artefact markers removed) and PEP between 20 and 250 ms. All 12,014 annotated beats, with a `usable` flag, are in `../dataset_task2/task2_beats.csv`.
- `fold5` is the split used in `pipeline/14_models_v3.py` (repeat 0), read from the saved result files. Tuning of settings must happen only inside the training folds.
- The 465 features come from a line-by-line Python port of Sheikh's MATLAB file (validated on his two demo beats, 0.0 deviation; his .m file itself was not run on these beats).
