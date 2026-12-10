#!/usr/bin/env bash
# T2 NEGSC on NF-CSE-CIC-IDS2018-v3 on GPU (dgl 2.2.1+cu121 from anaconda dglteam, sha256-verified; torch 2.2.2+cu121).
# --require_cuda: a run fails loudly instead of silently falling back to CPU (strict GPU enforcement).
# Parallel to GraphIDS but yielding: no new run while a GraphIDS CIC18 run loads data / waits for RAM, or GPU free < 2.5 GB.
# Resumable: skips cells whose result JSON exists. Presampled inputs: data/negsc/cic18_<kind>_s<seed>.csv.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; export DGLBACKEND=pytorch; cd "$R"
PY="$R/.venv-negsc-gpu/Scripts/python.exe"; OUT="$R/results/negsc"; D="$R/data/negsc"; mkdir -p "$OUT" "$D"
log_() { echo "$(date '+%F %T') [negsc-gpu] $*" >> "$R/results/gpu/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r '; }
graphids_busy() {   # 0 = GraphIDS CIC18 needs the RAM now (loading or waiting)
  last=$(grep '\[cic18\]' "$R/results/gpu/runs.txt" | tail -1); case "$last" in *waiting*) return 0;; esac
  f=$(ls -t "$R"/results/gpu/graphids_cic18_*.log 2>/dev/null | head -1); [ -z "$f" ] && return 1
  grep -q "Test macro F1" "$f" && return 1; grep -q "Epochs:" "$f" && return 1
  [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 1800 ]
}
"$PY" -I scripts/negsc_convert.py > /dev/null || { log_ "ABORT convert failed"; exit 1; }
"$PY" -I -c "import torch, dgl; assert torch.cuda.is_available(); g=dgl.graph(([0,1],[1,0])).to('cuda:0'); print(g.device)" || { log_ "ABORT: DGL CUDA check failed"; exit 1; }

for kind in orig dedup; do
  ls "$D"/cic18_${kind}_s{0,1,2,3,4}.csv > /dev/null 2>&1 && continue
  while [ "$(free_gb)" -lt 16 ] || graphids_busy; do sleep 300; done
  log_ "presample $kind (RAM free $(free_gb) GB)"
  "$PY" -I scripts/negsc_presample.py "$R/data/graphids_cic18/$kind/NF-CSE-CIC-IDS2018-v3/NF-CSE-CIC-IDS2018-v3.csv" "$D/cic18_$kind" >> "$OUT/presample.log" 2>&1
  log_ "presample $kind exit $?"
done

# tag | data kind | split protocol   (published P0 first, then the leakage axis)
LIST="P0|orig|random
P3b_wday|orig|within_day
P13b_dedup_wday|dedup|within_day
P1dedup|dedup|random"
while IFS="|" read -r tag kind split <&3; do
  for s in 0 1 2 3 4; do
    js="$OUT/cic18_${tag}_s$s.json"; [ -f "$js" ] && continue
    while [ "$(free_gb)" -lt 10 ] || [ "$(gpu_free_mb)" -lt 2500 ] || graphids_busy; do sleep 300; done
    log_ "start $tag seed $s (RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB)"
    "$PY" -I scripts/negsc_run.py --csv "$D/cic18_${kind}_s$s.csv" --frac 1.0 --seed "$s" --protocol "$split" --require_cuda \
      --out "$js" < /dev/null > "$OUT/cic18_${tag}_s$s.log" 2>&1
    log_ "end $tag seed $s exit $? $(grep -E 'Test macro F1' "$OUT/cic18_${tag}_s$s.log")"
  done
done 3<<<"$LIST"
log_ "DONE"
