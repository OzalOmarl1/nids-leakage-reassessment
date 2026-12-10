"""Pre-compute NEGSC's per-class sample once per (data kind, seed) with the notebook's exact call
(cell 2: data.groupby(by='Attack').sample(frac=0.03, random_state=13+seed) on pd.read_csv of the full csv),
so each NEGSC run reads a ~130 MB file instead of the 4.2 GB one (RAM ~13 GB -> ~4 GB). negsc_run.py is then
called with --frac 1.0, which skips cell 2, so rows AND row order are identical to the notebook path.
Usage: python -I negsc_presample.py <full_csv> <out_prefix> [frac=0.03] [seeds=0,1,2,3,4]
"""
import os, sys, time
import pandas as pd

src, prefix = sys.argv[1], sys.argv[2]
frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
seeds = [int(s) for s in (sys.argv[4] if len(sys.argv) > 4 else "0,1,2,3,4").split(",")]
todo = [s for s in seeds if not os.path.exists(f"{prefix}_s{s}.csv")]
if not todo:
    print("all present"); sys.exit(0)
t0 = time.time(); data = pd.read_csv(src); print(f"read {len(data)} rows in {time.time()-t0:.0f}s", flush=True)
for s in todo:
    d = data.groupby(by="Attack").sample(frac=frac, random_state=13 + s)
    d.to_csv(f"{prefix}_s{s}.csv.part", index=False); os.replace(f"{prefix}_s{s}.csv.part", f"{prefix}_s{s}.csv")
    print(f"seed {s}: {len(d)} rows, attack share {d['Label'].mean():.4f}", flush=True)
