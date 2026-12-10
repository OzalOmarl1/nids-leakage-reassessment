"""CPU-only duplicate / label-conflict / split-overlap audit for NIDS flow CSVs.
Usage: python -I dup_audit.py <name> <csv_path_or_dir> <out_json>
Feature vector = all columns except identifiers/timestamps/labels (defined below).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import sys, json, glob, time
import numpy as np
import pandas as pd

ID_COLS = {  # identifiers & timestamps, excluded from the feature vector
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
    "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
    "Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp",
}
LABEL_COLS = {"Label", "Attack"}
TIME_COL = "FLOW_START_MILLISECONDS"


def read_chunks(path):
    files = sorted(glob.glob(os.path.join(path, "*.csv"))) if os.path.isdir(path) else [path]
    for f in files:
        for ch in pd.read_csv(f, chunksize=1_000_000, low_memory=False, encoding="latin-1"):
            ch.columns = [c.strip() for c in ch.columns]
            ch["__file"] = os.path.basename(f)
            yield ch


def main(name, path, out):
    t0 = time.time()
    H_all, H_feat, LAB, ATT, TS, FILE = [], [], [], [], [], []
    feat_cols = None
    for ch in read_chunks(path):
        if feat_cols is None:
            feat_cols = [c for c in ch.columns if c not in ID_COLS | LABEL_COLS | {"__file"}]
            all_cols = [c for c in ch.columns if c != "__file"]
        att = ch["Attack"].astype(str) if "Attack" in ch else ch["Label"].astype(str)
        lab = (ch["Label"] != 0) if pd.api.types.is_numeric_dtype(ch["Label"]) else (ch["Label"].astype(str).str.strip().str.upper() != "BENIGN")
        H_all.append(pd.util.hash_pandas_object(ch[all_cols], index=False).to_numpy())
        H_feat.append(pd.util.hash_pandas_object(ch[feat_cols], index=False).to_numpy())
        LAB.append(lab.to_numpy(np.int8)); ATT.append(att.to_numpy())
        TS.append(ch[TIME_COL].to_numpy(np.int64) if TIME_COL in ch else np.full(len(ch), -1, np.int64))
        FILE.append(ch["__file"].to_numpy())
        print(f"  {name}: {sum(map(len, H_all)):,} rows, {time.time()-t0:.0f}s", flush=True)
    ha, hf = np.concatenate(H_all), np.concatenate(H_feat)
    lab, att, ts, fil = np.concatenate(LAB), np.concatenate(ATT), np.concatenate(TS), np.concatenate(FILE)
    n = len(ha)
    df = pd.DataFrame({"hf": hf, "lab": lab, "att": att})
    g = df.groupby("hf").agg(cnt=("lab", "size"), nlab=("lab", "nunique"), natt=("att", "nunique"))
    dup_rows_feat = int(n - len(g))
    conflict_rows_bin = int(g.loc[g.nlab > 1, "cnt"].sum())
    conflict_rows_att = int(g.loc[g.natt > 1, "cnt"].sum())
    res = {
        "dataset": name, "rows": n, "n_feature_cols": len(feat_cols),
        "attack_frac": float(lab.mean()),
        "class_counts": pd.Series(att).value_counts().to_dict(),
        "exact_dup_rows_allcols": int(n - len(np.unique(ha))),
        "dup_rows_featvec": dup_rows_feat, "dup_frac_featvec": dup_rows_feat / n,
        "rows_in_binary_label_conflict_groups": conflict_rows_bin,
        "rows_in_multiclass_label_conflict_groups": conflict_rows_att,
        "dup_frac_featvec_benign": float(1 - df[df.lab == 0].hf.nunique() / max(1, (df.lab == 0).sum())),
        "dup_frac_featvec_attack": float(1 - df[df.lab == 1].hf.nunique() / max(1, (df.lab == 1).sum())),
    }
    # test rows whose feature vector also occurs in train
    rng = np.random.default_rng(0)
    def overlap(tr_idx, te_idx):
        trs = np.unique(hf[tr_idx]); m = np.isin(hf[te_idx], trs)
        te_lab = lab[te_idx]
        return {"test_rows": int(len(te_idx)), "test_in_train_frac": float(m.mean()),
                "test_attack_in_train_frac": float(m[te_lab == 1].mean()) if (te_lab == 1).any() else None,
                "test_benign_in_train_frac": float(m[te_lab == 0].mean()) if (te_lab == 0).any() else None,
                "test_attack_frac": float(te_lab.mean())}
    perm = rng.permutation(n); cut = int(0.7 * n)
    res["random_70_30"] = overlap(perm[:cut], perm[cut:])
    if (ts >= 0).all():
        order = np.argsort(ts, kind="stable"); cut = int(0.7 * n)
        res["temporal_70_30"] = overlap(order[:cut], order[cut:])
        res["time_range_ms"] = [int(ts.min()), int(ts.max())]
    else:  # CIC-IDS2017 ML CSVs: no timestamp -> day-file split (Mon-Wed train, Thu-Fri test)
        tr = np.where(pd.Series(fil).str.match(r"(Monday|Tuesday|Wednesday)").to_numpy())[0]
        te = np.setdiff1d(np.arange(n), tr)
        res["dayfile_MonWed_vs_ThuFri"] = overlap(tr, te)
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "class_counts"}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:4])
