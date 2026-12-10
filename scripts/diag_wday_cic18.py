"""D40 diagnostic (read-only w.r.t. experiments): attack-class composition of the EXACT GraphIDS splits on CIC18.

Reproduces GraphIDS utils/dataloaders.py row selection with only 3 columns (low RAM):
  df.groupby("Attack").sample(frac=0.2, random_state=seed)   (same row order as the full read -> same rows)
  within_day: per UTC day, sort_values(FLOW_START_MILLISECONDS) (default kind, identical key array -> identical order),
              80/10/10 by position; stratified: train_test_split(0.2, stratify=Attack) then (0.5, stratify=Attack).
Must run with the SAME pandas/sklearn as the GraphIDS runs (.venv-gpu).
Output: results/diag/wday_cic18_composition.csv (+ printed summary).
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(R, "data/graphids_cic18/orig/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv")
T = "FLOW_START_MILLISECONDS"
seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(",")]

parts = [ch for ch in pd.read_csv(CSV, usecols=[T, "Attack", "Label"], chunksize=2_000_000)]
df = pd.concat(parts, ignore_index=True); del parts
print("rows", len(df), "pandas", pd.__version__, flush=True)

rows = []
for s in seeds:
    d = df.groupby(by="Attack").sample(frac=0.2, random_state=s)
    # within_day exactly as dataloaders._split_within_day
    day = pd.to_datetime(d[T], unit="ms").dt.floor("D")
    sp = {"train": [], "val": [], "test": []}
    for dkey, g in d.groupby(day.to_numpy()):
        g = g.sort_values(by=T).reset_index(drop=True); n = len(g); a, b = int(n * 0.8), int(n * 0.9)
        for name, part in (("train", g.iloc[:a]), ("val", g.iloc[a:b]), ("test", g.iloc[b:])):
            part = part.assign(day=str(pd.Timestamp(dkey).date())); sp[name].append(part)
    wd = {k: pd.concat(v, ignore_index=True) for k, v in sp.items()}
    tr, vt = train_test_split(d, test_size=0.2, random_state=s, stratify=d["Attack"])
    va, te = train_test_split(vt, test_size=0.5, random_state=s, stratify=vt["Attack"])
    st = {"train": tr, "val": va, "test": te}
    for proto, splits in (("within_day", wd), ("stratified", st)):
        for name, p in splits.items():
            for cls, n in p["Attack"].value_counts().items():
                rows.append(dict(seed=s, protocol=proto, split=name, attack=cls, n=int(n), split_n=len(p)))
        if proto == "within_day":
            te_ = splits["test"]
            for (dk, cls), n in te_.groupby(["day", "Attack"]).size().items():
                rows.append(dict(seed=s, protocol="within_day_test_by_day", split=dk, attack=cls, n=int(n), split_n=len(te_)))
    print(f"seed {s} done: wday test n={len(wd['test'])} prev={wd['test'].Label.mean():.4f}; "
          f"strat test prev={te.Label.mean():.4f}", flush=True)

out = pd.DataFrame(rows); os.makedirs(os.path.join(R, "results/diag"), exist_ok=True)
out.to_csv(os.path.join(R, "results/diag/wday_cic18_composition.csv"), index=False)
c = out[out.protocol.isin(["within_day", "stratified"])]
pv = c.groupby(["protocol", "split", "attack"])["n"].mean().unstack(["protocol", "split"]).fillna(0).round(0).astype(int)
print(pv.to_string())
