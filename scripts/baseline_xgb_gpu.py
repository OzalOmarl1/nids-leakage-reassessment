"""Trivial-floor + XGBoost(GPU) baselines across PREREG protocols, low-RAM chunked loading.
Usage: python -I baseline_xgb_gpu.py <csv> <out_csv> [frac=1.0] [seeds=0,1,2,3,4]
Protocols (binary Label 0/1; feature vector excludes IPs/ports/timestamps/labels):
  P0_random        stratified random 70/30
  P1_dedup_rand    dedup (drop label-conflict groups, keep first copy) then stratified random 70/30
  P3a_temporal     global chronological 70/30 (novelty axis: may contain unseen attack classes)
  P3b_withinday    each UTC capture day split chronologically 70/30, pooled (leakage axis)
  P13b_dedup_wday  dedup then within-day 70/30
Models: depth-1 tree, depth-3 tree (CPU, trivial floor), XGBoost hist on CUDA (300 trees).
Metrics: macro-F1@0.5, attack PR-AUC, TPR@FPR=1%, test attack prevalence, unseen-class share of test attacks.
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_curve
import xgboost as xgb

ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
T = "FLOW_START_MILLISECONDS"


def load(csv, frac):
    parts = []
    for i, ch in enumerate(pd.read_csv(csv, chunksize=1_000_000, low_memory=False)):
        if frac < 1.0:
            ch = ch.sample(frac=frac, random_state=i)  # fixed per-chunk subsample (== uniform), deterministic
        feats = [c for c in ch.columns if c not in ID + ["Label", "Attack"]]
        ch[feats] = ch[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
        parts.append(ch.drop(columns=[c for c in ID if c != T]))
    df = pd.concat(parts, ignore_index=True)
    return df, [c for c in df.columns if c not in [T, "Label", "Attack"]]


def dedup(df, feats):
    h = pd.util.hash_pandas_object(df[feats], index=False)
    keep = (df.groupby(h)["Label"].transform("nunique") == 1).to_numpy()
    d = df[keep]
    return d[~h[keep].duplicated(keep="first").to_numpy()]


def temporal(df):
    o = df.sort_values(T, kind="stable"); c = int(0.7 * len(o))
    return o.iloc[:c], o.iloc[c:]


def within_day(df):
    day = pd.to_datetime(df[T], unit="ms").dt.floor("D")
    tr, te = [], []
    for _, g in df.groupby(day.to_numpy()):
        g = g.sort_values(T, kind="stable"); c = int(0.7 * len(g))
        tr.append(g.iloc[:c]); te.append(g.iloc[c:])
    return pd.concat(tr), pd.concat(te)


def metrics(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return dict(macro_f1=f1_score(y, p >= 0.5, average="macro"), pr_auc=average_precision_score(y, p),
                tpr_at_fpr1=float(np.interp(0.01, fpr, tpr)))


def main(csv, out, frac="1.0", seeds="0,1,2,3,4"):
    frac = float(frac); seeds = [int(s) for s in seeds.split(",")]
    t0 = time.time(); df, feats = load(csv, frac); dd = dedup(df, feats)
    print(f"rows {len(df):,} dedup {len(dd):,} feats {len(feats)} load {time.time()-t0:.0f}s", flush=True)
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    done = {(r["protocol"], r["model"], int(r["seed"])) for r in rows}
    protos = {"P0_random": (df, "rand"), "P1_dedup_rand": (dd, "rand"), "P3a_temporal": (df, "temp"),
              "P3b_withinday": (df, "wday"), "P13b_dedup_wday": (dd, "wday")}
    for proto, (base, kind) in protos.items():
        for s in seeds:
            if kind == "rand":
                tr, te = train_test_split(base, test_size=0.3, random_state=s, stratify=base["Label"])
            elif s != seeds[0] and all((proto, m, s) in done for m in ["tree1", "tree3", "xgb"]):
                continue
            else:
                tr, te = temporal(base) if kind == "temp" else within_day(base)
            att_tr = set(tr.loc[tr.Label == 1, "Attack"]); att_te = te.loc[te.Label == 1, "Attack"]
            unseen = float((~att_te.isin(att_tr)).mean()) if len(att_te) else float("nan")
            Xtr, ytr, Xte, yte = tr[feats].to_numpy(), tr["Label"].to_numpy(), te[feats].to_numpy(), te["Label"].to_numpy()
            for name in ["tree1", "tree3", "xgb"]:
                if (proto, name, s) in done:
                    continue
                t1 = time.time()
                if name == "xgb":
                    m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                                          device="cuda", random_state=s, eval_metric="logloss").fit(Xtr, ytr)
                else:
                    m = DecisionTreeClassifier(max_depth=1 if name == "tree1" else 3, random_state=s).fit(Xtr, ytr)
                p = m.predict_proba(Xte)[:, 1]
                r = dict(protocol=proto, model=name, seed=s, n_train=len(tr), n_test=len(te),
                         test_attack_frac=float(yte.mean()), unseen_attack_share=unseen,
                         fit_s=round(time.time() - t1, 1), **metrics(yte, p))
                rows.append(r); print(r, flush=True); pd.DataFrame(rows).to_csv(out, index=False)
    d = pd.DataFrame(rows)
    print(d.groupby(["protocol", "model"])[["macro_f1", "pr_auc", "tpr_at_fpr1", "unseen_attack_share"]].mean().round(4).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
