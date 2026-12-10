#!/usr/bin/env bash
# Parallel lane 2: P0w1 (published protocol, 1 worker/loader) seeds 0-4. Lane 1 skips any run whose log already has the final metric.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R/repos/GraphIDS"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/gpu"
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
for s in 0 1 2 3 4; do
  log="$OUT/graphids_unsw_P0w1_s$s.log"; [ -f "$log" ] && grep -q "Test macro F1" "$log" && continue
  while [ "$(free_gb)" -lt 8 ]; do echo "$(date '+%F %T') lane2 waiting: RAM free $(free_gb) GB < 8" >> "$OUT/runs.txt"; sleep 300; done
  ck="$OUT/ckpt/P0w1_s$s.ckpt"; rm -f "$ck"
  echo "$(date '+%F %T') [lane2] start P0w1 seed $s (RAM free $(free_gb) GB)" >> "$OUT/runs.txt"
  "$PY" main.py --data_dir "$R/data/graphids" --config configs/NF-UNSW-NB15-v3.yaml --seed "$s" --split_mode stratified --reload_dataset --checkpoint "$ck" > "$log" 2>&1
  echo "$(date '+%F %T') [lane2] end P0w1 seed $s exit $? $(grep -E 'Test macro F1|Test PR-AUC|Peak GPU' "$log" | tr '\n' ' ')" >> "$OUT/runs.txt"
done
echo "$(date '+%F %T') [lane2] DONE" >> "$OUT/runs.txt"
