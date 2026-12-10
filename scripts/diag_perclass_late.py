"""D40 step 4 (read-only, no training): does a FINISHED CIC18 P0 (stratified) checkpoint detect the flows that the
within-day protocol would put in its test slice (last 10% of each UTC day) worse than the other flows of the same class?

Same reconstruction as diag_perclass_eval.py (rows, stratified split, run's own benign-train scaler, run's threshold,
GraphIDS _collect_errors_and_labels). Extra: before splitting, every sampled row is tagged 'late' iff the within-day
split of dataloaders._split_within_day (lines 255-271) would place it in TEST -- reproduced exactly: per UTC day,
g.sort_values(by=FLOW_START_MILLISECONDS) on the same rows in the same order, late = positions [int(0.9 n):].
edge_label = 2*class_code + late, so errors come back aligned with (class, late) despite loader shuffling.
The tag is NOT a model input (added after the feature list is fixed).
TPR@1%FPR per group uses the benign q99 of (a) all benign test flows and (b) late benign test flows only.
Output: results/diag/perclass_late_<cell>_s<seed>.json
"""
import os, sys, json, time, argparse, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import graphids_cross_eval as X  # noqa: E402
import numpy as np, pandas as pd  # noqa: E402

T = "FLOW_START_MILLISECONDS"


def late_index(df):
    day = pd.to_datetime(df[T], unit="ms").dt.floor("D")
    idx = []
    for _, g in df.groupby(day.to_numpy()):
        g = g.sort_values(by=T)
        idx.extend(g.index[int(len(g) * 0.9):])
    return pd.Index(idx)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", default="P0w2", choices=["P0w2"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")
    import torch
    assert torch.cuda.is_available(), "CUDA required (no CPU fallback)"
    from utils.dataloaders import NetFlowDataset
    from utils.trainers import _collect_errors_and_labels
    from torch_geometric.loader import LinkNeighborLoader
    from torch_geometric.data import Data
    R = X.R; spec = dict(X.SPEC["cic18"])
    spec["csv"] = os.path.join(R, "data/graphids_cic18/orig/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv")
    ckpt = os.path.join(R, f"results/gpu/ckpt/cic18_{a.cell}_s{a.seed}.ckpt"); assert os.path.exists(ckpt), ckpt
    out = os.path.join(R, f"results/diag/perclass_late_{a.cell}_s{a.seed}.json")
    cfg = X.load_config(spec["config"]); t0 = time.time(); X.set_seed(a.seed)

    df = X.read_frame(spec["csv"], cfg["fraction"], a.seed)
    x = df.drop(columns=["Attack", "Label"]); y = df[["Attack", "Label"]]; del df
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    ef = [c for c in x.columns if c not in X.NON_EDGE]; df = pd.concat([x, y], axis=1); del x, y
    li = late_index(df); df["_late"] = 0; df.loc[li, "_late"] = 1          # added AFTER ef is fixed -> not a feature
    n_late_all = int(df["_late"].sum())
    ds = object.__new__(NetFlowDataset); ds.name, ds.seed, ds.split_mode = spec["name"], a.seed, "stratified"
    tr, va, te = ds._split_dataframe(df); del df
    tr = tr[tr["Label"] == 0].copy()
    sc = X.fit_scaler(tr, ef)
    classes = sorted(te["Attack"].unique(), key=lambda c: (c != "Benign", c)); code = {c: i for i, c in enumerate(classes)}
    attr = torch.tensor(np.clip(sc.transform(te[ef]), -10, 10), dtype=torch.float)
    nodes = pd.Index(pd.concat([tr["IPV4_SRC_ADDR"], tr["IPV4_DST_ADDR"], va["IPV4_SRC_ADDR"], va["IPV4_DST_ADDR"],
                                te["IPV4_SRC_ADDR"], te["IPV4_DST_ADDR"]]).unique())
    src, dst = nodes.get_indexer(te["IPV4_SRC_ADDR"]), nodes.get_indexer(te["IPV4_DST_ADDR"])
    lab = torch.tensor((te["Attack"].map(code) * 2 + te["_late"]).to_numpy(), dtype=torch.long)
    g = Data(x=torch.ones(len(nodes), attr.shape[1]), edge_index=torch.tensor(np.array([src, dst]), dtype=torch.long),
             edge_attr=attr, edge_labels=lab, num_nodes=len(nodes))
    n_test = len(te); del tr, va, te
    model = X.build_model(cfg, attr.shape[1]).to("cuda")
    ck = torch.load(ckpt, map_location="cuda", weights_only=True); model.load_state_dict(ck["model_state_dict"])
    thr = ck["threshold"]; thr = float(thr.item() if hasattr(thr, "item") else thr)
    loader = LinkNeighborLoader(data=g, num_neighbors=[cfg["fanout"]] if cfg["fanout"] != -1 else [-1],
                                edge_label_index=g.edge_index, edge_label=g.edge_labels, batch_size=cfg["batch_size"],
                                shuffle=cfg["positional_encoding"] == "None", num_workers=a.workers, pin_memory=True,
                                persistent_workers=a.workers > 0, drop_last=False)
    _, err, lc = _collect_errors_and_labels(model, loader, cfg["ae_batch_size"], cfg["window_size"], "cuda")
    e = err.cpu().numpy(); lc = lc.cpu().numpy(); c, late = lc // 2, lc % 2
    q99_all = float(np.quantile(e[c == 0], .99)); q99_late = float(np.quantile(e[(c == 0) & (late == 1)], .99))
    groups = {}
    for i, name in enumerate(classes):
        for lt, tag in ((0, "early"), (1, "late")):
            ei = e[(c == i) & (late == lt)]
            if len(ei) == 0:
                continue
            groups[f"{name}|{tag}"] = dict(n=int(len(ei)), flagged_at_thr=float((ei > thr).mean()),
                                          tpr_at_benign_q99_all=float((ei > q99_all).mean()),
                                          tpr_at_benign_q99_late=float((ei > q99_late).mean()),
                                          q50=float(np.median(ei)))
    res = dict(cell=a.cell, seed=a.seed, ckpt=ckpt, threshold=thr, n_test=int(n_test), n_late_in_sample=n_late_all,
               benign_q99_all=q99_all, benign_q99_late=q99_late, groups=groups, seconds=round(time.time() - t0, 1))
    json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}), flush=True)
    for k, v in groups.items():
        print(f"  {k:32s} n={v['n']:7d} flag={v['flagged_at_thr']:.3f} tpr@q99all={v['tpr_at_benign_q99_all']:.3f} "
              f"tpr@q99late={v['tpr_at_benign_q99_late']:.3f} q50={v['q50']:.2e}")


if __name__ == "__main__":
    sys.exit(main())
