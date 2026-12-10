#!/usr/bin/env bash
# D40 per-class diagnostic queue (scripts/diag_perclass_eval.py): for every FINISHED GraphIDS CIC18 cell, evaluate its
# checkpoint again with attack-class codes as labels -> results/diag/perclass_<cell>_s<seed>.json. Eval only (~3-5 min).
# Resumable (skips existing JSON); waits for the checkpoint AND the finished run log; yields RAM/GPU (RAM free >= 12 GB,
# GPU free >= 1500 MB, no GraphIDS run loading data). Ends when all 35 CIC18 cells are diagnosed.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/diag"; mkdir -p "$OUT"
log_() { echo "$(date '+%F %T') [diag] $*" >> "$R/results/gpu/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r '; }
graphids_busy() {
  last=$(grep '\[cic18\]' "$R/results/gpu/runs.txt" | tail -1); case "$last" in *waiting*) return 0;; esac
  f=$(ls -t "$R"/results/gpu/graphids_*.log 2>/dev/null | head -1); [ -z "$f" ] && return 1
  grep -q "Test macro F1" "$f" && return 1; grep -q "Epochs:" "$f" && return 1
  [ $(( $(date +%s) - $(stat -c %Y "$f") )) -lt 1800 ]
}
CELLS="P0w2 P3b_wday P5_clean P1dedup P3a_temporal P3b_dedup_wday P5only_labelfree"
log_ "queue start"
while :; do
  left=0; did=0
  for c in $CELLS; do for s in 0 1 2 3 4; do
    js="$OUT/perclass_${c}_s$s.json"; { [ -f "$js" ] || [ -f "$js.failed" ]; } && continue; left=$((left+1))
    lg="$R/results/gpu/graphids_cic18_${c}_s$s.log"; [ -f "$R/results/gpu/ckpt/cic18_${c}_s$s.ckpt" ] && grep -q "Test macro F1" "$lg" 2>/dev/null || continue
    [ "$(free_gb)" -ge 12 ] && [ "$(gpu_free_mb)" -ge 1500 ] && ! graphids_busy || continue
    log_ "start $c seed $s (RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB)"
    nice -n 10 "$PY" -I -B scripts/diag_perclass_eval.py --cell "$c" --seed "$s" < /dev/null > "$OUT/perclass_${c}_s$s.log" 2>&1 || touch "$js.failed"
    st=ok; [ -f "$js.failed" ] && st=FAILED; log_ "end $c seed $s $st $(head -c 300 "$OUT/perclass_${c}_s$s.log" | tr '\n' ' ' | grep -o '"macro_f1": [0-9.]*, "pr_auc": [0-9.]*')"; did=1
  done; done
  [ $left = 0 ] && { log_ "DONE"; exit 0; }
  [ $did = 0 ] && sleep 120
done
