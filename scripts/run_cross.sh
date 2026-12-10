#!/usr/bin/env bash
# P6 cross-dataset queue (PREREG P6, STATE D34b). Single lane, resumable, yields to GraphIDS:
#   1) baselines tree1/tree3/XGB(GPU)/RF both directions -> results/cross_baselines.csv (script skips done rows)
#   2) GraphIDS UNSW->CIC18 s0-4 from ckpt/P0w1_s<s>.ckpt (exist)          -> results/gpu/cross/unsw2cic18_s<s>.json
#   3) GraphIDS CIC18->UNSW s0-4, each waits for ckpt/cic18_P0w2_s<s>.ckpt AND its finished log -> cic182unsw_s<s>.json
# Guards before every job: MemFree >= 14 GB, no GraphIDS run in its data-loading phase / RAM wait (graphids_busy, pattern of
# run_negsc_gpu.sh:10-15), GPU free >= 2500 MB. A cell is skipped when its output exists. GPU work refuses CPU fallback.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/gpu/cross"; mkdir -p "$OUT"
BCSV="$R/results/cross_baselines.csv"; CK="$R/results/gpu/ckpt"
log_() { echo "$(date '+%F %T') [cross] $*" >> "$R/results/gpu/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r '; }
graphids_busy() {   # 0 = a GraphIDS run needs the RAM now (CIC18 queue waiting for RAM, or newest run still loading data)
  last=$(grep '\[cic18\]' "$R/results/gpu/runs.txt" | tail -1); case "$last" in *waiting*) return 0;; esac
  f=$(ls -t "$R"/results/gpu/graphids_*.log 2>/dev/null | head -1); [ -z "$f" ] && return 1
  grep -q "Test macro F1" "$f" && return 1; grep -q "Epochs:" "$f" && return 1
  [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 1800 ]
}
wait_res() {
  w=0
  while [ "$(free_gb)" -lt 14 ] || [ "$(gpu_free_mb)" -lt 2500 ] || graphids_busy; do
    [ $w = 0 ] && log_ "waiting before $1: RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB"; w=1; sleep 300
  done
}
n_rows() { [ -f "$BCSV" ] && echo $(( $(wc -l < "$BCSV") - 1 )) || echo 0; }

"$PY" -I -c "import torch, xgboost as x; assert torch.cuda.is_available() and x.build_info()['USE_CUDA']" \
  || { log_ "ABORT: CUDA check failed (no CPU fallback)"; exit 1; }
log_ "queue start (RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB)"

# 1) baselines (40 rows = 2 directions x 4 models x 5 seeds)
if [ "$(n_rows)" -lt 40 ]; then
  wait_res baselines; log_ "start baselines (rows done $(n_rows))"
  nice -n 10 "$PY" -I scripts/baseline_cross.py --out "$BCSV" --n_jobs 4 < /dev/null >> "$R/results/cross_baselines.log" 2>&1
  log_ "end baselines exit $? rows $(n_rows)"
fi

# 2) + 3) GraphIDS
gcell() { # direction seed workers
  js="$OUT/$1_s$2.json"; [ -f "$js" ] && return 0
  wait_res "$1 s$2"; log_ "start GraphIDS $1 seed $2 (RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB)"
  "$PY" -I -B scripts/graphids_cross_eval.py --direction "$1" --seed "$2" --workers "$3" < /dev/null > "$OUT/$1_s$2.log" 2>&1
  log_ "end GraphIDS $1 seed $2 exit $? $(grep -E 'Test macro F1|Test PR-AUC' "$OUT/$1_s$2.log" | tr '\n' ' ')"
}
for s in 0 1 2 3 4; do gcell unsw2cic18 "$s" 1; done          # source P0w1 used 1 worker (run_graphids_p0w1.sh)
for s in 0 1 2 3 4; do
  [ -f "$OUT/cic182unsw_s$s.json" ] && continue
  lg="$R/results/gpu/graphids_cic18_P0w2_s$s.log"; w=0
  until [ -f "$CK/cic18_P0w2_s$s.ckpt" ] && grep -q "Test macro F1" "$lg" 2>/dev/null; do
    [ $w = 0 ] && log_ "waiting for source model cic18_P0w2 s$s"; w=1; sleep 600
  done
  gcell cic182unsw "$s" 2                                       # source CIC18 runs use 2 workers (run_graphids_cic18.sh:5)
done
log_ "DONE"
