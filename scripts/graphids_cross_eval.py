"""P6 cross-dataset evaluation of GraphIDS (PREREG P6, STATE D34b). NO training, NO edits to repos/GraphIDS.
A P6 cell (direction, seed s) = the SOURCE P0 checkpoint of seed s (UNSW: ckpt/P0w1_s<s>.ckpt, CIC18: ckpt/cic18_P0w2_s<s>.ckpt)
with ITS OWN threshold (stored in the checkpoint, chosen on source val), applied to the TARGET dataset's P0 test split
(seed s) scaled with the SOURCE MinMaxScaler (fit on source benign train, seed s). No target label is used before test.
In-domain comparison = the target's own P0 run (same target test flows).

Faithful replication of repos/GraphIDS/utils/dataloaders.py (read-only import via sys.path):
  CSV read                 :293            per-class fraction (config `fraction`) :295-298 (groupby(Attack).sample, random_state=seed)
  inf/NaN, edge features   :300-325        stratified 80/10/10 split            :221-238 (called directly: NetFlowDataset._split_stratified)
  benign-only train        :329-330        MinMaxScaler fit on benign train      :342-343 ; test transform+clip(-10,10) :352-354
  node map / graph         :356-386        test loader = main.py:185-196 ; scoring = utils/trainers.py test() :226-245
Low-RAM equivalent of :293-298: the Attack column alone is read first; pandas' own groupby('Attack').sample() on it gives
the sampled row labels in the original order (sampling depends only on the grouping column), then only those rows are
read chunk-wise and put back into that order. Verified against a GraphIDS-built cache with --check_cache.
No cache is written anywhere (never touches data/**/pyg_graph_data).

Usage:
  python -I -B graphids_cross_eval.py --direction unsw2cic18 --seed 0            # full eval, CUDA required
  python -I -B graphids_cross_eval.py --direction unsw2cic18 --seed 0 --dry_check   # CPU: args, config, ckpt keys, model load
  python -I -B graphids_cross_eval.py --direction unsw2cic18 --seed 4 --check_cache data/graphids/pyg_graph_data/NF-UNSW-NB15-v3
"""
import os, sys, time, json, argparse, pickle, random, warnings
sys.dont_write_bytecode = True  # never write .pyc into repos/GraphIDS
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # research/
G = os.path.join(R, "repos", "GraphIDS")
sys.path.insert(0, G)
import numpy as np, pandas as pd

SPEC = {
    "unsw": dict(name="NF-UNSW-NB15-v3", csv=os.path.join(R, "data/graphids/NF-UNSW-NB15-v3/NF-UNSW-NB15-v3.csv"),
                 config=os.path.join(G, "configs/NF-UNSW-NB15-v3.yaml"),
                 ckpt=os.path.join(R, "results/gpu/ckpt/P0w1_s{s}.ckpt"), workers=1),   # run_graphids_p0w1.sh:11 (1 worker)
    "cic18": dict(name="NF-CSE-CIC-IDS2018-v3",
                  csv=os.path.join(R, "data/graphids_cic18/orig/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv"),
                  config=os.path.join(G, "configs/NF-CSE-CIC-IDS2018-v3.yaml"),
                  ckpt=os.path.join(R, "results/gpu/ckpt/cic18_P0w2_s{s}.ckpt"), workers=2),  # run_graphids_cic18.sh:5,30
}
DIRS = {"unsw2cic18": ("unsw", "cic18"), "cic182unsw": ("cic18", "unsw")}
NON_EDGE = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "FLOW_END_MILLISECONDS", "FLOW_START_MILLISECONDS"]  # dataloaders.py:306-317


def load_config(path):
    """wandb-style YAML ({key: {value: v}}) over GraphIDS Parser defaults (main.py:79-86, parser.py)."""
    import yaml
    from utils.parser import Parser
    cfg = vars(Parser().parse_args(["--data_dir", "unused"]))
    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    cfg.update({k: (v["value"] if isinstance(v, dict) and "value" in v else v) for k, v in y.items()})
    return cfg


def set_seed(seed):  # == main.py:66-70
    import torch
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def peak_rss_gb():
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**30, 2)
    except Exception:
        return float("nan")


def read_frame(csv, fraction, seed):
    """== dataloaders.py:293-298 without holding the full CSV in RAM when fraction is set."""
    if fraction is None:
        return pd.read_csv(csv)
    att = pd.read_csv(csv, usecols=["Attack"])
    order = att.groupby(by="Attack").sample(frac=fraction, random_state=seed).index.to_numpy()  # labels == positions
    del att
    keep = np.zeros(order.max() + 1, dtype=bool); keep[order] = True
    parts = []
    for ch in pd.read_csv(csv, chunksize=1_000_000):  # chunk index continues the RangeIndex -> labels == positions
        idx = ch.index.to_numpy(); k = np.zeros(len(ch), dtype=bool); ok = idx < len(keep); k[ok] = keep[idx[ok]]
        if k.any():
            parts.append(ch.iloc[np.flatnonzero(k)])
    df = pd.concat(parts); del parts
    df = df.loc[order]  # sampled order, == groupby(...).sample(...) output order
    assert len(df) == len(order)
    return df


def prep_splits(spec, seed, cfg):
    """== dataloaders.py:293-332 for split_mode=stratified. Returns benign train, val, test, edge features."""
    from utils.dataloaders import NetFlowDataset
    assert cfg["data_type"] == "benign" and "v3" in spec["name"]
    df = read_frame(spec["csv"], cfg["fraction"], seed)
    x = df.drop(columns=["Attack", "Label"]); y = df[["Attack", "Label"]]; del df
    x = x.replace([np.inf, -np.inf], np.nan); x = x.fillna(0)
    edge_features = [c for c in x.columns if c not in NON_EDGE]
    df = pd.concat([x, y], axis=1); del x, y
    ds = object.__new__(NetFlowDataset)  # only for its split method; no __init__ -> no cache dir is touched
    ds.name, ds.seed, ds.split_mode = spec["name"], seed, "stratified"
    df_train, df_val, df_test = ds._split_stratified(df); del df
    df_train = df_train[df_train["Label"] == 0].copy()
    return df_train, df_val, df_test, edge_features


def fit_scaler(df_train, edge_features):  # == dataloaders.py:342-343
    from sklearn.preprocessing import MinMaxScaler
    return MinMaxScaler().fit(df_train[edge_features])


def build_test_graph(df_train, df_val, df_test, edge_features, scaler):
    """== dataloaders.py:352-386 for the test split, with the given (possibly foreign) scaler."""
    import torch
    from torch_geometric.data import Data
    attr = np.clip(scaler.transform(df_test[edge_features]), -10, 10)
    raw = scaler.transform(df_test[edge_features])
    diag = dict(frac_values_clipped=float((np.abs(raw) > 10).mean()),
                frac_values_outside_01=float(((raw < 0) | (raw > 1)).mean()))
    del raw
    nodes = pd.Index(pd.concat([df_train["IPV4_SRC_ADDR"], df_train["IPV4_DST_ADDR"], df_val["IPV4_SRC_ADDR"],
                                df_val["IPV4_DST_ADDR"], df_test["IPV4_SRC_ADDR"], df_test["IPV4_DST_ADDR"]]).unique())
    src = nodes.get_indexer(df_test["IPV4_SRC_ADDR"]); dst = nodes.get_indexer(df_test["IPV4_DST_ADDR"])
    assert (src >= 0).all() and (dst >= 0).all()
    edge_attr = torch.tensor(attr, dtype=torch.float)
    g = Data(x=torch.ones(len(nodes), edge_attr.shape[1], dtype=torch.float),
             edge_index=torch.tensor(np.array([src, dst]), dtype=torch.long), edge_attr=edge_attr,
             edge_labels=torch.tensor(df_test["Label"].values, dtype=torch.long), num_nodes=len(nodes))
    return g, diag


def build_model(cfg, n_feat):  # == main.py:133-147
    from models.graphids import GraphIDS
    return GraphIDS(ndim_in=n_feat, edim_in=n_feat, edim_out=cfg["edim_out"], embed_dim=cfg["ae_embedding_dim"],
                    num_heads=4, num_layers=cfg["num_layers"], window_size=cfg["window_size"], dropout=cfg["dropout"],
                    ae_dropout=cfg["ae_dropout"], positional_encoding=cfg["positional_encoding"],
                    agg_type=cfg["agg_type"], mask_ratio=cfg["mask_ratio"], ae_feedforward_dim=cfg["ae_feedforward_dim"])


def check_cache(a, src, cfg):
    """Replication check (CPU): rebuild the SOURCE in-domain test graph + scaler and compare with a GraphIDS cache."""
    import torch
    import utils.dataloaders  # noqa: F401  (registers torch safe globals, dataloaders.py:23-29)
    d = a.check_cache
    with open(os.path.join(d, ".seed")) as f:
        cs = int(f.read().strip())
    assert cs == a.seed, f"cache seed {cs} != --seed {a.seed}"
    tr, va, te, ef = prep_splits(SPEC[src], a.seed, cfg)
    sc = fit_scaler(tr, ef)
    with open(os.path.join(d, "scaler.pkl"), "rb") as f:
        ref = pickle.load(f)
    g, _ = build_test_graph(tr, va, te, ef, sc)
    t = torch.load(os.path.join(d, "test.pt"), weights_only=False)[0]
    res = dict(scaler_min_equal=bool(np.array_equal(sc.data_min_, ref.data_min_)),
               scaler_max_equal=bool(np.array_equal(sc.data_max_, ref.data_max_)),
               n_test=(g.edge_attr.shape[0], t.edge_attr.shape[0]), edge_attr_equal=bool(torch.equal(g.edge_attr, t.edge_attr)),
               labels_equal=bool(torch.equal(g.edge_labels, t.edge_labels)),
               edge_index_equal=bool(torch.equal(g.edge_index, t.edge_index)), num_nodes=(g.num_nodes, t.num_nodes),
               peak_rss_gb=peak_rss_gb())
    print("CHECK_CACHE", json.dumps(res), flush=True)
    return 0 if all(v for k, v in res.items() if k.endswith("_equal")) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--direction", required=True, choices=sorted(DIRS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ckpt", default=None, help="default: source P0 checkpoint of this seed (SPEC)")
    ap.add_argument("--out_dir", default=os.path.join(R, "results/gpu/cross"))
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers; default = source P0 run's count")
    ap.add_argument("--dry_check", action="store_true", help="CPU only: config + checkpoint + model load, no data")
    ap.add_argument("--check_cache", default=None, help="CPU only: compare SOURCE rebuild with a GraphIDS cache dir")
    a = ap.parse_args()
    warnings.filterwarnings("ignore", message="The PyTorch API of nested tensors is in prototype stage")  # main.py:17-19
    src, tgt = DIRS[a.direction]
    cfg = load_config(SPEC[src]["config"]); cfg_t = load_config(SPEC[tgt]["config"])
    ckpt = a.ckpt or SPEC[src]["ckpt"].format(s=a.seed)
    workers = a.workers if a.workers is not None else SPEC[src]["workers"]
    print(f"direction {a.direction} seed {a.seed} ckpt {ckpt} workers {workers}\n source cfg {cfg}\n target fraction "
          f"{cfg_t['fraction']}", flush=True)
    import torch
    if a.check_cache:
        return check_cache(a, src, cfg)
    if a.dry_check:
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        print("ckpt keys:", sorted(ck), "epoch:", ck.get("epoch"), "threshold:", ck.get("threshold"))
        n_feat = ck["model_state_dict"][next(k for k in ck["model_state_dict"] if k.startswith("encoder."))].shape
        m = build_model(cfg, 49); m.load_state_dict(ck["model_state_dict"])  # strict: config <-> checkpoint match
        print("model load OK (strict, n_feat=49); first encoder tensor shape", tuple(n_feat))
        return 0

    # ---- full evaluation: CUDA mandatory (no silent CPU fallback) ----
    assert torch.cuda.is_available(), "CUDA not available -> refuse to run GraphIDS eval on CPU"
    device = "cuda"
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, f"{a.direction}_s{a.seed}")
    assert os.path.exists(ckpt), f"missing checkpoint {ckpt}"
    t0 = time.time()
    set_seed(a.seed)  # main.py:114
    tr, va, te, ef = prep_splits(SPEC[src], a.seed, cfg)
    scaler = fit_scaler(tr, ef); n_src_benign_train = len(tr); del tr, va, te
    print(f"source scaler fit on {n_src_benign_train:,} benign train flows ({time.time()-t0:.0f}s, rss {peak_rss_gb()} GB)", flush=True)
    tr, va, te, ef_t = prep_splits(SPEC[tgt], a.seed, cfg_t)
    assert ef_t == ef and list(scaler.feature_names_in_) == ef, "edge feature schema differs between datasets"
    g, diag = build_test_graph(tr, va, te, ef_t, scaler); del tr, va, te
    print(f"target test graph: {g.edge_attr.shape[0]:,} edges, {g.num_nodes:,} nodes, {diag} "
          f"({time.time()-t0:.0f}s, rss {peak_rss_gb()} GB)", flush=True)

    from torch_geometric.loader import LinkNeighborLoader
    from utils.trainers import test
    model = build_model(cfg, g.edge_attr.shape[1]).to(device)
    ck = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ck["model_state_dict"]); threshold = ck["threshold"]
    threshold = float(threshold.item() if hasattr(threshold, "item") else threshold)
    assert next(model.parameters()).is_cuda
    loader = LinkNeighborLoader(data=g, num_neighbors=[cfg["fanout"]] if cfg["fanout"] != -1 else [-1],
                                edge_label_index=g.edge_index, edge_label=g.edge_labels, batch_size=cfg["batch_size"],
                                shuffle=cfg["positional_encoding"] == "None", num_workers=workers, pin_memory=True,
                                persistent_workers=workers > 0, drop_last=False)  # == main.py:185-196
    torch.cuda.reset_peak_memory_stats()
    f1, pr_auc, errors, labels, pred_t = test(model, loader, cfg["ae_batch_size"], cfg["window_size"], device,
                                               threshold=threshold)
    from sklearn.metrics import roc_curve
    e = errors.detach().cpu().numpy().astype(np.float32); y = labels.detach().cpu().numpy().astype(np.int8)
    fpr, tpr, _ = roc_curve(y, e)
    res = dict(direction=a.direction, source=SPEC[src]["name"], target=SPEC[tgt]["name"], seed=a.seed, ckpt=ckpt,
               ckpt_epoch=int(ck.get("epoch", -1)), threshold=threshold, macro_f1=float(f1), pr_auc=float(pr_auc),
               tpr_at_fpr1=float(np.interp(0.01, fpr, tpr)), n_test=int(len(y)), test_attack_frac=float(y.mean()),
               pred_attack_frac=float((e > threshold).mean()), n_features=int(g.edge_attr.shape[1]),
               num_nodes=int(g.num_nodes), n_src_benign_train=int(n_src_benign_train),
               target_fraction=cfg_t["fraction"], source_fraction=cfg["fraction"], workers=workers, device=device,
               gpu=torch.cuda.get_device_name(0), peak_gpu_mb=round(torch.cuda.max_memory_allocated() / 2**20, 1),
               prediction_time_s=round(pred_t, 2), peak_rss_gb=peak_rss_gb(), seconds=round(time.time() - t0, 1), **diag)
    np.savez_compressed(base + ".scores.npz", errors=e, labels=y, threshold=np.float64(threshold))
    with open(base + ".json.tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(base + ".json.tmp", base + ".json")  # atomic: the queue skips cells whose JSON exists
    print(f"Test macro F1-score: {f1:.4f}\nTest PR-AUC/AP: {pr_auc:.4f}\n{json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
