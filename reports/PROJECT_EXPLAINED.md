# The project in plain words

*A walk-through for a meeting. No prior knowledge needed.*

## 1. The problem in one minute

Each heartbeat, the heart's aortic valve opens and blood leaves the heart. The time between the electrical start of the beat (the **Q wave** on the ECG) and that valve opening is the **pre-ejection period, PEP**. PEP tells doctors and researchers how hard the heart is being driven by stress (sympathetic activity).

We cannot see the valve directly, but we can measure the body's electrical impedance (**ICG**). The valve opening leaves a small mark on that signal, the **B point**. So:

> **PEP = B point time − Q wave time.** Find the B point accurately and you have PEP.

The B point is hard to find. The mark is small and noisy, and different people (and different algorithms) place it at different times. Experts placing it by hand differ by about **8 ms** between two raters.

## 2. The two papers behind the project

| | Sheikh et al. 2022 | Abel et al. 2026 |
|---|---|---|
| Idea | Give a machine-learning model the whole ICG shape and let it learn where B is | Run 12 classic B-point algorithms, then let a model combine their guesses |
| Input | 465 numbers per beat (450 waveform samples + 15 shape measurements) | 13 numbers per beat (12 algorithm guesses + heart interval) |
| Model | AdaBoost | Random Forest |
| Data | Private, averaged beats | Public, single beats |
| Reported error | 3.5 ms (averaged beats, so easier) | 8.13 ms (single beats) |

Their numbers are **not directly comparable**: different data, and averaged beats are much cleaner than single beats.

## 3. What our project asks

> Does Sheikh's rich 465-number description of each beat find the B point better than Abel's 13 algorithm guesses, on Abel's public single-beat data? And does it work on a *different* group of people than it was trained on?

## 4. What we did, step by step

1. **Got the data.** Two public datasets: EmpkinS (15 people, stress test) and Guardian (24 people, breathing and tilt). Total 39 people and 12,014 hand-labelled heartbeats.
2. **Cleaned it.** Beats where a rater marked "artefact" instead of a real point, or where PEP was impossible (outside 20–250 ms), are removed. **11,694 usable beats** remain. (We once read the artefact marks as real points by mistake. We found it, fixed it, re-ran everything, and withdrew the earlier numbers.)
3. **Built the beat table (Task 1).** For every person, every beat: ECG, ICG, Q, B, PEP, C point (the big ICG peak). Rater 1 is the reference, rater 2 is kept for comparison.
4. **Rebuilt Sheikh's 465 features in Python.** His code is MATLAB, which we did not have. We ported it line by line and checked that it reproduces his own demo output exactly (zero difference).
5. **Ran Abel's 12 algorithms unmodified** to get his 13 numbers.
6. **Trained and compared models.** AdaBoost, Random Forest, LightGBM and SVR, each on Sheikh's 465 and on 465 + Abel's 13.
7. **Tested honestly.**
   - *Subject-wise cross-validation*: the model is always tested on **people it has never seen**, never on other beats of someone it trained on. Settings are tuned only inside the training part.
   - *Cross-dataset*: train on one dataset, test on the other.
8. **Built tools to inspect it all:** a login-protected website with every patient's beats, the dataset pages, a **Lab** where you can recompute features and run models in the browser, and a **Final Results** tab with the evidence.
9. **Proved the numbers are real:** an independent script recomputed every reported error from the saved predictions (they match), and we retrained the 7 headline models from scratch: identical predictions.

## 5. What we achieved

| Result (error = how many ms off the B point is, on average) | Value |
|---|---|
| Our best, Sheikh 465 + AdaBoost, unseen people | **6.73 ms** |
| Abel's published result | 8.13 ± 12.12 ms |
| EmpkinS → Guardian (train on one, test on the other) | **12.5–14.1 ms** (Abel: RF 36.24, SVR 19.39) |
| Guardian → EmpkinS | 25.4–34.5 ms (Abel: RF 52.92, SVR **12.70**) |
| Averaging predictions over 10 s | 4.71 ms |
| Two human raters vs each other | about 8.35 ms |

Plain reading: Sheikh's features give a **comparable-to-better** error than Abel's approach, and **transfer across datasets clearly better in one direction**. Our error is about the size of the disagreement between two human experts.

## 6. What we must be honest about

- **Not a proven win over Abel.** Our cohort and folds differ from his, and the 95 % interval over the 39 people, [5.8, 9.0] ms, contains his 8.13. His numbers are quoted from his paper, not re-run by us.
- **Guardian → EmpkinS does not beat his SVR** (12.70 ms). The two datasets differ a lot (B point about 58 ms vs 106 ms after R), which explains the large error.
- **AdaBoost was run once** with a small tuning grid; no repeated seeds yet.
- **Averaged-beat tests** use 10 s and 20 s windows (Sheikh used 60 s) and an assumed label, so they are not comparable to his 3.5 ms.
- One rater's labels are the reference.
- We could not run his `.m` file itself (no MATLAB here). The Python port matches his demo output exactly; a quick MATLAB check would be the last proof.

## 7. What exists in the repo (what to show)

| Where | What |
|---|---|
| `dataset_task2/` | **The dataset to give him:** per patient, per beat: ECG, ICG, B, PEP, C, plus the 465 features and the MATLAB-format files |
| `dataset_beats/` | Lighter beat tables (ICG and PEP only) |
| `evidence/` | Logs, per-fold settings, every beat's prediction, screenshots: proof the results are real |
| `pipeline/` | The numbered scripts that produce everything (01 to 29) |
| Website, tab **Final Results** | Charts, reproduction proof, logs |
| Website, tab **Lab** | Recompute features and run models in the browser |

## 8. Likely questions and short answers

- **"Why 465 features?"** 450 are the raw ICG shape (the signal and its two derivatives from R to R+150 ms) and 15 describe the shape near the B point (notch, inflection, C peak and their timings).
- **"Why test on unseen people?"** Otherwise the model memorises each person's beats and looks better than it is.
- **"Are these numbers real?"** Yes: recomputed independently, and the headline models retrain to identical predictions.
- **"Did you beat Abel?"** Comparable or better on a different cohort. To claim it properly we need his exact folds and repeated runs.
- **"What next?"** Same-fold comparison with Abel's pipeline, several random seeds, a paired per-patient test, a wider tuning grid, and a MATLAB check of the feature port.
