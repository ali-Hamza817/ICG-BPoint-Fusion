"""Explore dataset_ml.npz without any ML knowledge.  Needs only numpy + pandas.
  python explore_dataset.py                       -> structure of the whole dataset + one line per patient
  python explore_dataset.py EmpkinS VP_001        -> every beat of that patient (table)
  python explore_dataset.py EmpkinS VP_001 5      -> beat 5 of that patient: Q, B, PEP, C and the first values of ECG / ICG
  python explore_dataset.py EmpkinS VP_001 --csv  -> writes EmpkinS_VP_001.csv (labels + 701 ICG + 701 ECG columns per beat; opens in Excel)
  python explore_dataset.py --cv                  -> demo: subject-wise 5-fold loop with the stored fold ids (no patient is in train and test)"""
import sys, numpy as np, pandas as pd
d = np.load("dataset_ml.npz"); t = d["t_ms_after_R"]
tab = pd.read_csv("beats_index.csv"); a = [x for x in sys.argv[1:] if not x.startswith("--")]; fl = [x for x in sys.argv[1:] if x.startswith("--")]
if "--cv" in fl:
    X, y, g, f = d["X465"], d["B_ms"], d["patient"], d["fold5"]
    for k in range(5):
        tr, te = f != k, f == k; assert not set(g[tr]) & set(g[te])
        print(f"fold {k}: train {tr.sum()} beats / {len(set(g[tr]))} patients  |  test {te.sum()} beats / {len(set(g[te]))} patients  (X shape {X[te].shape}, target = B point in ms after R)")
elif len(a) == 0:
    print("arrays in dataset_ml.npz (row i = beat i, all arrays aligned):")
    for k in d.files: print(f"  {k:14s} shape {str(d[k].shape):12s} {d[k].dtype}")
    print(f"\ntime axis: ecg/icg columns = {t[0]}..{t[-1]} ms relative to the R peak (R = 0), 1 kHz\n")
    print(tab.groupby(["dataset", "patient"]).agg(beats=("row", "size"), fold5=("fold5", "first"), PEP_mean_ms=("PEP_ms", "mean"), B_mean_ms=("B_ms_after_R", "mean")).round(1).to_string())
else:
    sel = (tab.dataset == a[0]) & (tab.patient == a[1]); ix = np.where(sel)[0]; assert len(ix), "patient not found (dataset names: EmpkinS, Guardian; patients: e.g. VP_001, GDN0005)"
    if "--csv" in fl:
        o = pd.concat([tab[sel].reset_index(drop=True), pd.DataFrame(d["icg"][ix], columns=[f"icg_{int(x)}ms" for x in t]), pd.DataFrame(d["ecg"][ix], columns=[f"ecg_{int(x)}ms" for x in t])], axis=1)
        o.round(5).to_csv(f"{a[0]}_{a[1]}.csv", index=False); print(f"wrote {a[0]}_{a[1]}.csv: {len(o)} beats x {o.shape[1]} columns")
    elif len(a) == 2: print(tab[sel].drop(columns=["row"]).to_string(index=False))
    else:
        i = ix[int(a[2]) - 1]; r = tab.loc[i]
        print(f"{a[0]} {a[1]} beat {a[2]} (id {r.beat_id}, phase {r.phase}, fold {r.fold5}):  Q {r.Q_ms_after_R:.0f} ms | B {r.B_ms_after_R:.0f} ms | PEP = B - Q = {r.PEP_ms:.0f} ms | C {r.C_ms_after_R:.0f} ms")
        j = [int(np.where(t == x)[0][0]) for x in (-100, -50, 0, 50, 100, 150)]
        print("time (ms after R):", [int(t[k]) for k in j]); print("ECG:", np.round(d["ecg"][i][j], 3).tolist()); print("ICG:", np.round(d["icg"][i][j], 3).tolist()); print("first 5 of the 465 features:", dict(zip(d["feature_names"][:5], np.round(d["X465"][i][:5], 3).tolist())))
