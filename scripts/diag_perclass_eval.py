"""D40 diagnostic: per-attack-class detection of a FINISHED GraphIDS CIC18 checkpoint (no training, no repo edits).

Same reconstruction as graphids_cross_eval.py (verified against a GraphIDS cache there), but in-domain:
  rows    : groupby(Attack).sample(frac=0.2, random_state=seed)            (dataloaders.py:295-298)
  split   : NetFlowDataset._split_stratified / _split_within_day           (called directly, read-only)
  scaler  : MinMaxScaler on the run's OWN benign train                     (dataloaders.py:329-343)
  scoring : utils/trainers._collect_errors_and_labels with the run's loader settings (main.py:185-196)
Trick: edge_label carries the attack-class CODE instead of the binary Label. GraphIDS only collects edge_label
(trainers.py:193), so errors come back aligned with the class of every test flow. Threshold = the checkpoint's own.
Shuffle order differs from the original run (RNG state), so overall metrics are re-reported as a sanity check.
Output: results/diag/perclass_<cell>_s<seed>.json
"""
import os, sys, json, time, argparse, warnings
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import graphids_cross_eval as X  # noqa: E402  (puts repos/GraphIDS on sys.path)
import numpy as np, pandas as pd  # noqa: E402

CELLS = {"P0w2": "stratified", "P3b_wday": "within_day", "P1dedup": "stratified", "P5_clean": "within_day",
         "P3b_dedup_wday": "within_day", "P5only_labelfree": "stratified", "P3a_temporal": "temporal"}
DATA = {"P1dedup": "dedup", "P5_clean": "dedup", "P3b_dedup_wday": "dedup"}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cell", required=True, choices=sorted(CELLS))
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")
    import torch
    assert torch.cuda.is_available(), "CUDA required (no CPU fallback)"
    from utils.dataloaders import NetFlowDataset
    from utils.trainers import _collect_errors_and_labels
    from torch_geometric.loader import LinkNeighborLoader
    from torch_geometric.data import Data
    from sklearn.metrics import f1_score, average_precision_score
    R = X.R; spec = dict(X.SPEC["cic18"]); kind = DATA.get(a.cell, "orig")
    spec["csv"] = os.path.join(R, f"data/graphids_cic18/{kind}/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv")
    ckpt = os.path.join(R, f"results/gpu/ckpt/cic18_{a.cell}_s{a.seed}.ckpt"); assert os.path.exists(ckpt), ckpt
    out = os.path.join(R, f"results/diag/perclass_{a.cell}_s{a.seed}.json"); os.makedirs(os.path.dirname(out), exist_ok=True)
    cfg = X.load_config(spec["config"]); t0 = time.time(); X.set_seed(a.seed)

    df = X.read_frame(spec["csv"], cfg["fraction"], a.seed)
    x = df.drop(columns=["Attack", "Label"]); y = df[["Attack", "Label"]]; del df
    x = x.replace([np.inf, -np.inf], np.nan).fillna(0)
    ef = [c for c in x.columns if c not in X.NON_EDGE]; df = pd.concat([x, y], axis=1); del x, y
    ds = object.__new__(NetFlowDataset); ds.name, ds.seed, ds.split_mode = spec["name"], a.seed, CELLS[a.cell]
    tr, va, te = ds._split_dataframe(df); del df
    tr = tr[tr["Label"] == 0].copy()
    sc = X.fit_scaler(tr, ef)
    classes = sorted(te["Attack"].unique(), key=lambda c: (c != "Benign", c)); code = {c: i for i, c in enumerate(classes)}
    assert classes[0] == "Benign"
    attr = torch.tensor(np.clip(sc.transform(te[ef]), -10, 10), dtype=torch.float)
    nodes = pd.Index(pd.concat([tr["IPV4_SRC_ADDR"], tr["IPV4_DST_ADDR"], va["IPV4_SRC_ADDR"], va["IPV4_DST_ADDR"],
                                te["IPV4_SRC_ADDR"], te["IPV4_DST_ADDR"]]).unique())
    src, dst = nodes.get_indexer(te["IPV4_SRC_ADDR"]), nodes.get_indexer(te["IPV4_DST_ADDR"])
    lab = torch.tensor(te["Attack"].map(code).to_numpy(), dtype=torch.long)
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
    _, err, cls = _collect_errors_and_labels(model, loader, cfg["ae_batch_size"], cfg["window_size"], "cuda")
    e = err.cpu().numpy(); c = cls.cpu().numpy(); yb = (c > 0).astype(int); b = e[c == 0]
    per = {}
    for i, name in enumerate(classes):
        ei = e[c == i]
        per[name] = dict(n=int(len(ei)), flagged_at_thr=float((ei > thr).mean()) if len(ei) else None,
                         q10=float(np.quantile(ei, .1)), q50=float(np.median(ei)), q90=float(np.quantile(ei, .9)),
                         frac_above_benign_q99=float((ei > np.quantile(b, .99)).mean()))
    res = dict(cell=a.cell, seed=a.seed, split=CELLS[a.cell], data=kind, ckpt=ckpt, threshold=thr, n_test=int(n_test),
               test_attack_frac=float(yb.mean()), macro_f1=float(f1_score(yb, e > thr, average="macro")),
               pr_auc=float(average_precision_score(yb, e)), benign_fpr=float((b > thr).mean()), per_class=per,
               seconds=round(time.time() - t0, 1))
    json.dump(res, open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in res.items() if k != "per_class"}), flush=True)
    for k, v in per.items():
        print(f"  {k:28s} n={v['n']:7d} flagged={v['flagged_at_thr']:.3f} >benign_q99={v['frac_above_benign_q99']:.3f} q50={v['q50']:.2e}")


if __name__ == "__main__":
    sys.exit(main())
