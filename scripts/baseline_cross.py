"""P6 cross-dataset baselines (PREREG P6, STATE D34b). Binary Label, NetFlow-v3 shared schema.
A P6 cell (direction, model, seed s) = the model trained EXACTLY as the source dataset's P0_random cell (seed s)
-> evaluated on the TARGET dataset's P0_random test split (seed s), decision rule = source rule (p >= 0.5).
The in-domain comparison is the existing P0 row of the target CSV (same target test flows).

Faithful replication (no edits to the original scripts):
  features      = all columns minus IPs/ports/timestamps/Label/Attack        baseline_xgb_gpu.py:20,29 ; baseline_rf.py:18-19,45
  inf/NaN       = replace(+-inf, NaN).fillna(0).astype(float32)              baseline_xgb_gpu.py:30    ; baseline_rf.py:46
  tree1/3, xgb  : CIC18 20% = per-1M-chunk ch.sample(frac, random_state=i)    baseline_xgb_gpu.py:26-28
  rf            : CIC18 20% = whole-frame df.sample(frac, random_state=0)     baseline_rf.py:43-44
                  (the two baseline families used DIFFERENT 20% samples -> both are reproduced, per model family)
  P0 split      = train_test_split(test_size=0.3, random_state=s, stratify=Label)  baseline_xgb_gpu.py:74 ; baseline_rf.py:60
  models        = baseline_xgb_gpu.py:87-90 ; baseline_rf.py:61-62 ; metrics baseline_xgb_gpu.py:57-60
Low-RAM loading: usecols + float32, rows selected by position with pandas' own sample() on a same-length index, so the
selected rows AND their order are identical to the original full-frame loaders. src_test_* columns re-score the source
P0 test split: they must reproduce the existing results/{xgb,rf}_*.csv P0 rows (replication check).
Usage: python -I baseline_cross.py [--out results/cross_baselines.csv] [--models tree1,tree3,xgb,rf] [--seeds 0,1,2,3,4]
                                    [--directions unsw2cic18,cic182unsw] [--max_rows N (smoke only)] [--n_jobs 4]
"""
import os, sys, time, json, argparse, glob, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, average_precision_score, roc_curve

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # research/
ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
DROP = ID + ["Label", "Attack"]
# UNSW: data/graphids copy is byte-identical to data/ex/nf_unsw_v3 (cmp, 2026-12-04); same path as run_xgb_baselines.sh:12
CSV = {"unsw": os.path.join(R, "data/graphids/NF-UNSW-NB15-v3/NF-UNSW-NB15-v3.csv"),
       "cic18": (glob.glob(os.path.join(R, "data/ex/nf_cic18_v3/*/data/NF-CICIDS2018-v3.csv")) or [None])[0]}  # run_xgb_baselines.sh:13
FRAC = {"unsw": 1.0, "cic18": 0.2}  # run_xgb_baselines.sh:12-13 ; manifest: rf CIC18 frac 0.2
DIRS = {"unsw2cic18": ("unsw", "cic18"), "cic182unsw": ("cic18", "unsw")}
FAMILY = {"tree1": "xgbload", "tree3": "xgbload", "xgb": "xgbload", "rf": "rfload"}
COLS = ["direction", "model", "seed", "n_train", "n_test", "test_attack_frac", "macro_f1", "pr_auc", "tpr_at_fpr1",
        "src_n_test", "src_test_attack_frac", "src_test_macro_f1", "src_test_pr_auc", "sampler", "fit_s", "device", "peak_rss_gb"]


def metrics(y, p):  # == baseline_xgb_gpu.py:57-60
    fpr, tpr, _ = roc_curve(y, p)
    return dict(macro_f1=f1_score(y, p >= 0.5, average="macro"), pr_auc=average_precision_score(y, p),
                tpr_at_fpr1=float(np.interp(0.01, fpr, tpr)))


def peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    except Exception:
        return float("nan")


def features(csv):
    cols = pd.read_csv(csv, nrows=0).columns.tolist()
    return [c for c in cols if c not in DROP]  # file order, == baseline_xgb_gpu.py:29 / baseline_rf.py:45


def clean(ch, feats):  # == baseline_xgb_gpu.py:30 / baseline_rf.py:46
    return ch[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32).to_numpy()


def count_rows(csv):
    n, last = 0, b"\n"
    with open(csv, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            n += b.count(b"\n"); last = b[-1:]
    return n - 1 + (last != b"\n")  # minus header, plus unterminated last line


def load_xgbstyle(csv, frac, feats, max_rows):
    """baseline_xgb_gpu.py:24-33: per 1M-row chunk i, ch.sample(frac, random_state=i), concat in that order."""
    Xs, ys = [], []
    for i, ch in enumerate(pd.read_csv(csv, chunksize=1_000_000, low_memory=False, usecols=feats + ["Label"], nrows=max_rows)):
        if frac < 1.0:
            ch = ch.sample(frac=frac, random_state=i)
        Xs.append(clean(ch, feats)); ys.append(ch["Label"].to_numpy())
    X = np.concatenate(Xs); del Xs
    return X, np.concatenate(ys)


def load_rfstyle(csv, frac, feats, max_rows):
    """baseline_rf.py:42-46: full frame, df.sample(frac, random_state=0). Positions come from pandas' own sample()
    on a same-length Series (sampling depends only on the length), rows are gathered chunk-wise into sample order."""
    n_all = max_rows if max_rows else count_rows(csv)
    if frac >= 1.0:
        return load_xgbstyle(csv, 1.0, feats, max_rows)  # no subsample -> file order (identical to xgb-style)
    pos = pd.Series(np.arange(n_all)).sample(frac=frac, random_state=0).to_numpy()
    rank = np.full(n_all, -1, dtype=np.int64); rank[pos] = np.arange(len(pos))
    X = np.empty((len(pos), len(feats)), dtype=np.float32); y = np.empty(len(pos), dtype=np.int64); off = 0
    for ch in pd.read_csv(csv, chunksize=1_000_000, low_memory=False, usecols=feats + ["Label"], nrows=max_rows):
        r = rank[off:off + len(ch)]; k = r >= 0; off += len(ch)
        if k.any():
            sub = ch.iloc[np.flatnonzero(k)]
            X[r[k]] = clean(sub, feats); y[r[k]] = sub["Label"].to_numpy()
    assert off == n_all, f"row count mismatch {off} vs {n_all} ({csv})"
    return X, y


def assert_cuda_xgb():
    import xgboost as xgb
    assert xgb.build_info().get("USE_CUDA"), "xgboost built without CUDA -> refuse (no silent CPU fallback)"
    out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
    assert out.returncode == 0 and "GPU" in out.stdout, "no visible NVIDIA GPU -> refuse (no silent CPU fallback)"
    return out.stdout.strip().splitlines()[0]


def p_attack(m, X):
    """P(Label=1) == predict_proba[:, 1] for a two-class fit; a single-class fit (only possible in --max_rows
    smokes) gives a constant score."""
    pr = m.predict_proba(X); c = list(m.classes_)
    return pr[:, c.index(1)] if 1 in c else np.zeros(len(X))


def fit_predict(name, s, Xtr, ytr, n_jobs):
    """Model definitions copied from baseline_xgb_gpu.py:86-90 and baseline_rf.py:61-62."""
    dev = "cpu"
    if name == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                              device="cuda", random_state=s, eval_metric="logloss").fit(Xtr, ytr)
        dev = json.loads(m.get_booster().save_config())["learner"]["generic_param"]["device"]
        assert str(dev).startswith("cuda"), f"XGBoost ran on {dev!r}, expected cuda"
    elif name == "rf":
        m = RandomForestClassifier(n_estimators=100, n_jobs=n_jobs, random_state=s, min_samples_leaf=1,
                                   max_features="sqrt").fit(Xtr, ytr)
    else:
        m = DecisionTreeClassifier(max_depth=1 if name == "tree1" else 3, random_state=s).fit(Xtr, ytr)
    return m, dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(R, "results/cross_baselines.csv"))
    ap.add_argument("--models", default="tree1,tree3,xgb,rf")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--directions", default="unsw2cic18,cic182unsw")
    ap.add_argument("--max_rows", type=int, default=None, help="SMOKE ONLY: read the first N rows of each csv")
    ap.add_argument("--n_jobs", type=int, default=4)
    a = ap.parse_args()
    models = a.models.split(","); seeds = [int(s) for s in a.seeds.split(",")]; dirs = a.directions.split(",")
    assert all(m in FAMILY for m in models) and all(d in DIRS for d in dirs)
    for k, v in CSV.items():
        assert v and os.path.exists(v), f"missing csv for {k}: {v}"
    feats = features(CSV["unsw"]); assert feats == features(CSV["cic18"]), "feature schema differs between datasets"
    print(f"feats {len(feats)}; csv {CSV}; max_rows {a.max_rows}", flush=True)
    if "xgb" in models:
        print("GPU:", assert_cuda_xgb(), flush=True)

    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []  # resume
    done = {(r["direction"], r["model"], int(r["seed"])) for r in rows}
    for fam in ["xgbload", "rfload"]:
        todo = [(d, m, s) for d in dirs for m in models for s in seeds if FAMILY[m] == fam and (d, m, s) not in done]
        if not todo:
            continue
        data = {}
        for ds in sorted({x for d, _, _ in todo for x in DIRS[d]}):
            t0 = time.time()
            loader = load_xgbstyle if fam == "xgbload" else load_rfstyle
            data[ds] = loader(CSV[ds], FRAC[ds], feats, a.max_rows)
            print(f"[{fam}] {ds}: rows {len(data[ds][1]):,} attack {data[ds][1].mean():.4f} load {time.time()-t0:.0f}s "
                  f"peak_rss {peak_rss_gb()} GB", flush=True)
        for d in dirs:
            src, tgt = DIRS[d]
            for s in seeds:
                ms = [m for m in models if (d, m, s) in todo]
                if not ms:
                    continue
                Xs, ys = data[src]; Xt, yt = data[tgt]
                # P0_random split, seed s (index-level == DataFrame-level: depends only on n and stratify labels)
                tr, ste = train_test_split(np.arange(len(ys)), test_size=0.3, random_state=s, stratify=ys)
                _, tte = train_test_split(np.arange(len(yt)), test_size=0.3, random_state=s, stratify=yt)
                Xtr, ytr = Xs[tr], ys[tr]
                for name in ms:
                    t1 = time.time()
                    m, dev = fit_predict(name, s, Xtr, ytr, a.n_jobs)
                    fit_s = round(time.time() - t1, 1)
                    p_src = p_attack(m, Xs[ste]); p_tgt = p_attack(m, Xt[tte])
                    ms_src = metrics(ys[ste], p_src); mt = metrics(yt[tte], p_tgt)
                    r = dict(direction=d, model=name, seed=s, n_train=len(tr), n_test=len(tte),
                             test_attack_frac=float(yt[tte].mean()), **mt, src_n_test=len(ste),
                             src_test_attack_frac=float(ys[ste].mean()), src_test_macro_f1=ms_src["macro_f1"],
                             src_test_pr_auc=ms_src["pr_auc"], sampler=fam, fit_s=fit_s, device=dev,
                             peak_rss_gb=peak_rss_gb())
                    del m
                    rows.append(r); print(r, flush=True)
                    pd.DataFrame(rows)[COLS].to_csv(a.out, index=False)
                del Xtr, ytr
        del data
    if rows:
        print(pd.DataFrame(rows).groupby(["direction", "model"])[["macro_f1", "pr_auc", "tpr_at_fpr1", "src_test_macro_f1"]]
              .mean().round(4).to_string())


if __name__ == "__main__":
    main()
