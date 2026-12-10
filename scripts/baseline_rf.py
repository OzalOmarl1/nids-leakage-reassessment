"""CPU-only RandomForest baseline across split protocols (PREREG P0/P1/P3 subset).
Usage: python -I baseline_rf.py <csv> <out_csv> [seeds=0,1,2,3,4] [n_trees=100] [frac=1.0] [n_jobs=4]  (resumes from out_csv)
Protocols (binary task, Label 0/1):
  P0_random      stratified random 70/30
  P1_dedup_rand  drop label-conflicting feature-vector groups, keep 1 copy per vector, then stratified random 70/30
  P3_temporal    sort by FLOW_START_MILLISECONDS, first 70% train / last 30% test
  P13_dedup_temp dedup as P1, then temporal 70/30
Metrics: macro-F1 (threshold 0.5), attack PR-AUC, TPR@FPR=1%, FPR@TPR=95%.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, time
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, average_precision_score, roc_curve

ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
      "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
T = "FLOW_START_MILLISECONDS"


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return dict(macro_f1=f1_score(y, p >= 0.5, average="macro"),
                pr_auc=average_precision_score(y, p),
                tpr_at_fpr1=float(np.interp(0.01, fpr, tpr)),
                fpr_at_tpr95=float(fpr[np.searchsorted(tpr, 0.95)]))


def dedup(df, feats):
    h = pd.util.hash_pandas_object(df[feats], index=False)
    nl = df.groupby(h)["Label"].transform("nunique")
    keep = (nl == 1).to_numpy()
    d = df[keep].copy(); hk = h[keep]
    return d[~hk.duplicated(keep="first").to_numpy()]


def main(csv, out, seeds="0,1,2,3,4", n_trees="100", frac="1.0", n_jobs="4"):
    seeds = [int(s) for s in seeds.split(",")]; n_trees = int(n_trees); frac = float(frac); n_jobs = int(n_jobs)
    t0 = time.time()
    df = pd.read_csv(csv, low_memory=False)
    if frac < 1.0:  # fixed uniform row subsample (seed 0), identical for all protocols; logged as PREREG deviation
        df = df.sample(frac=frac, random_state=0)
    feats = [c for c in df.columns if c not in ID + ["Label", "Attack"]]
    df[feats] = df[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
    dd = dedup(df, feats)
    print(f"loaded {len(df):,} rows; dedup -> {len(dd):,} ({time.time()-t0:.0f}s)", flush=True)
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []  # resume
    done = {(r["protocol"], int(r["seed"])) for r in rows}
    for proto in ["P0_random", "P1_dedup_rand", "P3_temporal", "P13_dedup_temp"]:
        base = dd if "dedup" in proto else df
        for s in seeds:
            if (proto, s) in done:
                continue
            if "temp" in proto:
                b = base.sort_values(T, kind="stable"); cut = int(0.7 * len(b))
                tr, te = b.iloc[:cut], b.iloc[cut:]
            else:
                tr, te = train_test_split(base, test_size=0.3, random_state=s, stratify=base["Label"])
            clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=n_jobs, random_state=s,
                                         min_samples_leaf=1, max_features="sqrt")
            t1 = time.time(); clf.fit(tr[feats].to_numpy(), tr["Label"].to_numpy())
            p = clf.predict_proba(te[feats].to_numpy())[:, 1]
            m = metrics(te["Label"].to_numpy(), p)
            r = dict(protocol=proto, seed=s, n_train=len(tr), n_test=len(te),
                     test_attack_frac=float(te["Label"].mean()), fit_s=round(time.time() - t1, 1), **m)
            rows.append(r); print(r, flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows).groupby("protocol")[["macro_f1", "pr_auc", "tpr_at_fpr1", "fpr_at_tpr95"]]
          .agg(["mean", "std"]).round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
