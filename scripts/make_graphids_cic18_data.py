"""Prepare NF-CICIDS2018-v3 for GraphIDS (orig copy + dedup copy), low RAM, byte-exact rows.
Usage: python -I make_graphids_cic18_data.py <src_csv> <out_root>
  <out_root>/orig/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv   (byte copy, SHA256 verified)
  <out_root>/dedup/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv  (rows kept by the dedup rule)
Dedup rule = identical to scripts/baseline_xgb_gpu.py dedup() and to the NF-UNSW-NB15-v3 dedup csv:
feature vector excludes IPs/ports/timestamps/Label/Attack, inf/nan -> 0, float32; groups with conflicting
Label are dropped entirely; otherwise the first copy is kept. Pass 1 hashes chunks; pass 2 copies raw lines.
"""
import hashlib, json, os, shutil, sys, time
import numpy as np, pandas as pd

ID = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]
NAME = "NF-CSE-CIC-IDS2018-v3"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(src, root):
    t0 = time.time()
    o_dir, d_dir = os.path.join(root, "orig", NAME), os.path.join(root, "dedup", NAME)
    os.makedirs(o_dir, exist_ok=True); os.makedirs(d_dir, exist_ok=True)
    o_csv, d_csv = os.path.join(o_dir, NAME + ".csv"), os.path.join(d_dir, NAME + ".csv")
    stats = {"src": src}

    # 1) byte copy of the original + SHA256 check
    if not (os.path.exists(o_csv) and os.path.getsize(o_csv) == os.path.getsize(src)):
        shutil.copyfile(src, o_csv + ".part"); os.replace(o_csv + ".part", o_csv)
    stats["sha256_src"] = s1 = sha256(src); stats["sha256_orig_copy"] = s2 = sha256(o_csv)
    assert s1 == s2, "orig copy SHA256 mismatch"
    print(f"orig copy ok {s1} ({time.time()-t0:.0f}s)", flush=True)

    # 2) pass 1: hash feature vectors
    hs, ys = [], []
    for ch in pd.read_csv(src, chunksize=1_000_000, low_memory=False):
        feats = [c for c in ch.columns if c not in ID + ["Label", "Attack"]]
        x = ch[feats].replace([np.inf, -np.inf], np.nan).fillna(0).astype(np.float32)
        hs.append(pd.util.hash_pandas_object(x, index=False).to_numpy()); ys.append(ch["Label"].to_numpy(np.int8))
    h = pd.Series(np.concatenate(hs)); y = pd.Series(np.concatenate(ys)); del hs, ys
    conflict = (pd.DataFrame({"h": h, "y": y}).groupby("h")["y"].transform("nunique") > 1).to_numpy()
    dup = h.duplicated(keep="first").to_numpy()
    keep = ~conflict & ~dup
    stats.update(rows=int(len(h)), conflict_rows=int(conflict.sum()), dup_rows_nonconflict=int((dup & ~conflict).sum()),
                 kept_rows=int(keep.sum()), kept_attack_frac=float(y[keep].mean()), orig_attack_frac=float(y.mean()))
    print(json.dumps(stats), flush=True)

    # 3) pass 2: copy kept raw lines (header + rows), byte-exact
    n = 0
    with open(src, "rb") as fi, open(d_csv + ".part", "wb") as fo:
        fo.write(fi.readline())
        for line in fi:
            if keep[n]:
                fo.write(line)
            n += 1
    assert n == len(keep), f"line count {n} != parsed rows {len(keep)}"
    os.replace(d_csv + ".part", d_csv)
    stats["sha256_dedup"] = sha256(d_csv); stats["seconds"] = round(time.time() - t0)
    with open(os.path.join(root, "prep_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("DONE", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
