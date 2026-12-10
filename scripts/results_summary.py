"""Read-only: per-cell summary of all finished runs (GraphIDS logs, NEGSC json, P6) as Markdown tables."""
import glob, json, os, re, statistics as st, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def fmt(v): return " ".join(f"{x:.3f}" for x in v)
rows = {}
for f in glob.glob(os.path.join(R, "results/gpu/graphids_*_s[0-9].log")):
    m = re.match(r"graphids_(.*)_s(\d)\.log$", os.path.basename(f)); t = open(f, encoding="utf-8", errors="ignore").read()
    a = re.search(r"Test macro F1-score: ([\d.]+)", t); p = re.search(r"Test PR-AUC/AP: ([\d.]+)", t)
    if m and a: rows.setdefault(m.group(1), []).append((int(m.group(2)), float(a.group(1)), float(p.group(1)) if p else float("nan")))
print("### GraphIDS (results/gpu/graphids_<cell>_s<seed>.log)\n\n| cell | n | macro-F1 mean | per seed | AP mean |\n|---|---|---|---|---|")
for k in sorted(rows):
    v = sorted(rows[k]); f1 = [x[1] for x in v]; ap = [x[2] for x in v]
    print(f"| {k} | {len(v)} | {st.mean(f1):.4f} | {' '.join(f's{x[0]}={x[1]:.3f}' for x in v)} | {st.mean(ap):.4f} |")
neg = {}
for f in glob.glob(os.path.join(R, "results/negsc/cic18_*_s[0-9].json")):
    m = re.match(r"cic18_(.*)_s(\d)\.json$", os.path.basename(f)); d = json.load(open(f))
    neg.setdefault(m.group(1), []).append((int(m.group(2)), d["multi_macro_f1"], d["binary_macro_f1"]))
print("\n### NEGSC CIC18 (results/negsc/cic18_<cell>_s<seed>.json)\n\n| cell | n | multi macro-F1 | binary macro-F1 |\n|---|---|---|---|")
for k in sorted(neg):
    v = sorted(neg[k]); print(f"| {k} | {len(v)} | {fmt([x[1] for x in v])} | {fmt([x[2] for x in v])} |")
print("\n### P6 GraphIDS (results/gpu/cross/<dir>_s<seed>.json)\n\n| file | content |\n|---|---|")
for f in sorted(glob.glob(os.path.join(R, "results/gpu/cross/*_s[0-9].json"))):
    d = json.load(open(f)); keep = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if isinstance(v, (int, float))}
    print(f"| {os.path.basename(f)} | {str(keep)[:220]} |")
