"""Step 30 (advisor request): ONE machine-learning-ready dataset, all 39 patients, every usable beat, everything aligned row by row.
Output: dataset_ml/dataset_ml.npz  (ecg, icg windows R-100..R+600 ms; 465 Sheikh features; labels; patient / dataset ids; subject-wise 5-fold id),
        dataset_ml/beats_index.csv (human-readable: one row per beat), dataset_ml/features_465_columns.txt.
Fold id = the subject-wise fold of our own experiment (repeat 0, read from the saved task files), so a reader can reproduce the evaluation split.
Rows = the 11,694 usable beats, in the same order as dataset_task2/features_465.npy (checked below)."""
import glob, pickle
import numpy as np, pandas as pd
from common import *
OUT = ROOT / "dataset_ml"; OUT.mkdir(exist_ok=True)
m, W, E = load_beats(cohort=True)                                   # 11,694 usable beats
X = np.load(ROOT / "dataset_task2/features_465.npy"); idx = pd.read_csv(ROOT / "dataset_task2/features_465_index.csv")
assert len(m) == len(X) == len(idx) == len(W) == len(E)
assert (idx.patient.values == m.subject.values).all() and (idx.beat_id.values == m.heartbeat_id.values).all() and (idx.phase.values == m.phase.values).all() and (idx.dataset.values == m.dataset.values).all(), "row order mismatch"
assert np.allclose(idx.B_ms_after_R_rater1.values, m.B1_ms.values)
coh = pd.read_csv(PROC / "cohort_meta.csv"); assert len(coh) == len(m) and (coh.subject.values == m.subject.values).all()
fold_of = {}                                                          # subject -> fold (all beats of a subject are in one fold)
for k in range(5):
    d = pickle.load(open(RES / f"tasks_v4/pooled__sheikh_ada__r0f{k}.pkl", "rb"))
    for s in set(coh.subject.values[d["test_idx"]]): fold_of[s] = k
miss = sorted(set(m.subject) - set(fold_of)); assert not miss, miss
fold = np.array([fold_of[s] for s in m.subject])
tab = pd.DataFrame({"row": np.arange(len(m)), "dataset": m.dataset.values, "patient": m.subject.values, "phase": m.phase.values, "beat_id": m.heartbeat_id.values, "fold5": fold,
                    "Q_ms_after_R": m.Q1_ms.values, "B_ms_after_R": m.B1_ms.values, "PEP_ms": m.PEP1.values, "C_ms_after_R": m.C_ms.values, "C_amplitude": m.C_amp.values,
                    "RR_prev_ms": m.RR_prev_ms.values, "HR_bpm": m.HR.values, "B_ms_after_R_rater2": m.B2_ms.values, "PEP_ms_rater2": m.PEP2.values})
tab.round(4).to_csv(OUT / "beats_index.csv", index=False)
cols = [l.strip() for l in open(ROOT / "dataset_task2/features_465_columns.txt") if l.strip()]; assert len(cols) == 465, len(cols)
(OUT / "features_465_columns.txt").write_text("\n".join(cols) + "\n")
np.savez_compressed(OUT / "dataset_ml.npz", ecg=E.astype(np.float32), icg=W.astype(np.float32), X465=X, t_ms_after_R=np.arange(-PRE, POST + 1), feature_names=np.array(cols),
                    Q_ms=m.Q1_ms.values, B_ms=m.B1_ms.values, PEP_ms=m.PEP1.values, C_ms=m.C_ms.values, C_amplitude=m.C_amp.values, RR_prev_ms=m.RR_prev_ms.values,
                    patient=m.subject.values.astype(str), dataset=m.dataset.values.astype(str), phase=m.phase.values.astype(str), beat_id=m.heartbeat_id.values, fold5=fold)
print("rows", len(m), "patients", m.subject.nunique(), "| folds (beats):", np.bincount(fold).tolist(), "| subjects per fold:", [len({s for s in fold_of if fold_of[s] == k}) for k in range(5)])
print("EmpkinS", int((m.dataset == "EmpkinS").sum()), "Guardian", int((m.dataset == "Guardian").sum()))
