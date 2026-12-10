#!/usr/bin/env bash
# D40 step 4: diag_perclass_late.py for CIC18 P0w2 s0-4 (eval only, ~3 min each). Resumable; same RAM/GPU guards as
# run_diag.sh and never concurrent with a run_diag.sh evaluation (waits while the last [diag] event is a 'start').
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/diag"
log_() { echo "$(date '+%F %T') [diag-late] $*" >> "$R/results/gpu/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
gpu_free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '\r '; }
diag_running() { grep '\[diag\] ' "$R/results/gpu/runs.txt" | tail -1 | grep -q '\[diag\] start'; }
for s in 0 1 2 3 4; do
  js="$OUT/perclass_late_P0w2_s$s.json"; { [ -f "$js" ] || [ -f "$js.failed" ]; } && continue
  until [ "$(free_gb)" -ge 12 ] && [ "$(gpu_free_mb)" -ge 1500 ] && ! diag_running; do sleep 60; done
  log_ "start P0w2 seed $s (RAM free $(free_gb) GB, GPU free $(gpu_free_mb) MB)"
  nice -n 10 "$PY" -I -B scripts/diag_perclass_late.py --cell P0w2 --seed "$s" < /dev/null > "$OUT/perclass_late_P0w2_s$s.log" 2>&1 || touch "$js.failed"
  st=ok; [ -f "$js.failed" ] && st=FAILED; log_ "end P0w2 seed $s $st"
done
log_ "DONE"
