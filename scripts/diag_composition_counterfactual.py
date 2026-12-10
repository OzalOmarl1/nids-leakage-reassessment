"""D40 step 3 (read-only): is the CIC18 within-day collapse explained by test-slice COMPOSITION alone?

Inputs: results/diag/perclass_<cell>_s<seed>.json (diag_perclass_eval.py). Metric per class: frac_above_benign_q99
= share of that class's test flows whose reconstruction error exceeds the 99th percentile of the SAME run's benign test
errors, i.e. per-class TPR at a 1% benign-FPR operating point. It is threshold-free (no checkpoint threshold, no
validation set), so it compares the models' ranking ability, not their calibration.

For every P0 (stratified) seed s and every within-day seed w:
  p0_native   = attack-weighted TPR@1%FPR of P0 seed s on its own (stratified) test composition
  p0_reweight = P0 seed s per-class TPR@1%FPR re-weighted to the attack composition of within-day test seed w
                (classes absent from P0 test -> none; every within-day test class occurs in P0 test)
  wday_actual = attack-weighted TPR@1%FPR measured on within-day seed w
If p0_reweight ~ wday_actual (and << p0_native) the drop is reproduced by composition alone, without any leakage effect.
Output: results/diag/composition_counterfactual.csv (+ printed table and summary).
"""
import glob, json, os, csv
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(R, "results", "diag")


def load(cell):
    out = {}
    for p in sorted(glob.glob(os.path.join(D, f"perclass_{cell}_s*.json"))):
        d = json.load(open(p))
        out[d["seed"]] = d
    return out


def tpr(pc, weights=None):
    att = [k for k in pc if k != "Benign"]
    w = {k: (weights[k] if weights is not None else pc[k]["n"]) for k in att if (weights is None or k in weights)}
    tot = sum(w.values())
    return sum(w[k] * pc[k]["frac_above_benign_q99"] for k in w) / tot if tot else float("nan")


def late_rates(seed):
    """Per-class TPR@1%FPR of P0 seed on its LATE flows only (diag_perclass_late.py; benign q99 of all benign test
    flows, the same reference as frac_above_benign_q99). None if the late diagnostic is missing."""
    p = os.path.join(D, f"perclass_late_P0w2_s{seed}.json")
    if not os.path.exists(p):
        return None
    g = json.load(open(p))["groups"]
    return {k.split("|")[0]: {"n": v["n"], "frac_above_benign_q99": v["tpr_at_benign_q99_all"]}
            for k, v in g.items() if k.endswith("|late")}


p0, wd = load("P0w2"), load("P3b_wday")
rows = []
for w, dw in sorted(wd.items()):
    comp = {k: v["n"] for k, v in dw["per_class"].items() if k != "Benign"}
    actual = tpr(dw["per_class"])
    for s, ds in sorted(p0.items()):
        missing = [k for k in comp if k not in ds["per_class"]]
        assert not missing, f"class absent from P0 test: {missing}"
        lr = late_rates(s)
        # classes with no late P0 flow fall back to the all-flow rate of that class (reported in late_fallback)
        lpc = None if lr is None else {k: (lr[k] if k in lr else ds["per_class"][k]) for k in ds["per_class"]}
        rows.append(dict(p0_seed=s, wday_seed=w, p0_native=tpr(ds["per_class"]),
                         p0_reweight=tpr(ds["per_class"], comp),
                         p0_reweight_late=float("nan") if lpc is None else tpr(lpc, comp),
                         late_fallback="" if lr is None else ";".join(k for k in comp if k not in lr),
                         wday_actual=actual,
                         wday_attack_n=sum(comp.values()),
                         wday_bot_share=comp.get("Bot", 0) / sum(comp.values()),
                         wday_infil_share=comp.get("Infilteration", 0) / sum(comp.values())))

out = os.path.join(D, "composition_counterfactual.csv")
with open(out + ".tmp", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
os.replace(out + ".tmp", out)
for r in rows:
    print("P0 s{p0_seed} -> wday s{wday_seed}: native {p0_native:.3f}  reweighted {p0_reweight:.3f}  reweighted-late "
          "{p0_reweight_late:.3f} [fallback: {late_fallback}]  wday actual {wday_actual:.3f}"
          "  (wday attacks {wday_attack_n}, Bot {wday_bot_share:.2f}, Infil {wday_infil_share:.2f})".format(**r))
a = np.array([[r["p0_native"], r["p0_reweight"], r["p0_reweight_late"], r["wday_actual"]] for r in rows])
print(f"\nmean over {len(rows)} pairs: P0 native {a[:,0].mean():.3f} | P0 reweighted to within-day composition "
      f"{a[:,1].mean():.3f} (range {a[:,1].min():.3f}-{a[:,1].max():.3f}) | P0 late-flow rates reweighted "
      f"{np.nanmean(a[:,2]):.3f} (range {np.nanmin(a[:,2]):.3f}-{np.nanmax(a[:,2]):.3f}; median {np.nanmedian(a[:,2]):.3f}) | "
      f"within-day actual {a[:,3].mean():.3f} (range {a[:,3].min():.3f}-{a[:,3].max():.3f})")
print("per P0 seed, per class TPR@1%FPR (Bot, Infilteration):",
      {s: (round(d["per_class"]["Bot"]["frac_above_benign_q99"], 3), round(d["per_class"]["Infilteration"]["frac_above_benign_q99"], 3)) for s, d in p0.items()})
print("per wday seed, per class TPR@1%FPR (Bot, Infilteration):",
      {s: (round(d["per_class"]["Bot"]["frac_above_benign_q99"], 3), round(d["per_class"]["Infilteration"]["frac_above_benign_q99"], 3)) for s, d in wd.items()})
