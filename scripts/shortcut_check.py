"""Single-feature separability (ROC-AUC per feature, folded to >=0.5) + depth-limited trees. CPU only.
Usage: python -I shortcut_check.py <csv> <out_csv> [nrows_sample=400000]"""
import os; os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.tree import DecisionTreeClassifier
ID = ["IPV4_SRC_ADDR","IPV4_DST_ADDR","L4_SRC_PORT","L4_DST_PORT","FLOW_START_MILLISECONDS","FLOW_END_MILLISECONDS"]
csv, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else 400000
df = pd.read_csv(csv, low_memory=False).sample(n=None, frac=1.0, random_state=0)
df = df.sort_values("FLOW_START_MILLISECONDS", kind="stable"); cut = int(0.7*len(df))
tr, te = df.iloc[:cut], df.iloc[cut:]
feats = [c for c in df.columns if c not in ID+["Label","Attack"]]
rows = []
for f in feats:
    x = te[f].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
    a = roc_auc_score(te["Label"], x); rows.append((f, max(a, 1-a)))
r = pd.DataFrame(rows, columns=["feature","auc_folded"]).sort_values("auc_folded", ascending=False)
r.to_csv(out, index=False); print(r.head(10).to_string(index=False))
X = lambda d, fs: d[fs].replace([np.inf,-np.inf],np.nan).fillna(0).to_numpy()
for fs_name, fs in [("all", feats), ("top1", [r.feature.iloc[0]]), ("all_minus_TTL", [f for f in feats if "TTL" not in f])]:
    for depth in [1, 2, 3]:
        t = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X(tr, fs), tr["Label"])
        print(f"temporal split | features={fs_name:14s} depth={depth}: macro-F1={f1_score(te['Label'], t.predict(X(te, fs)), average='macro'):.4f}")
