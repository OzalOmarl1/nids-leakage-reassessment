#!/usr/bin/env bash
# Sequential GraphIDS runs on NF-UNSW-NB15-v3 (PREREG P0, P1, P3a). Published config; only runtime keys vary.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd "$R/repos/GraphIDS"
source "$R/env.sh"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/gpu"; mkdir -p "$OUT"
run() { # tag data_dir split seed
  log="$OUT/graphids_unsw_$1_s$4.log"; [ -f "$log" ] && grep -q "Test macro F1" "$log" && return
  echo "$(date '+%F %T') start $1 seed $4" >> "$OUT/runs.txt"
  ck="$OUT/ckpt/$1_s$4.ckpt"; rm -f "$ck"  # unique per (protocol,seed): GraphIDS auto-resumes from GraphIDS_<dataset>_<seed>.ckpt otherwise
  "$PY" main.py --data_dir "$2" --config configs/NF-UNSW-NB15-v3.yaml --seed "$4" --split_mode "$3" --reload_dataset --checkpoint "$ck" > "$log" 2>&1
  echo "$(date '+%F %T') end $1 seed $4 exit $? $(grep -E 'Test macro F1|Test PR-AUC|Peak GPU' "$log" | tr '\n' ' ')" >> "$OUT/runs.txt"
}
for s in 1 2 3 4; do run P0 "$R/data/graphids" stratified $s; done
for s in 0 1 2 3 4; do run P1dedup "$R/data/graphids_dedup" stratified $s; done
for s in 0 1 2 3 4; do run P3a_temporal "$R/data/graphids" temporal $s; done
# P0 rerun with the same worker cap as P1/P3a (comparability)
for s in 0 1 2 3 4; do run P0w1 "$R/data/graphids" stratified $s; done
echo "$(date '+%F %T') ALL DONE" >> "$OUT/runs.txt"
