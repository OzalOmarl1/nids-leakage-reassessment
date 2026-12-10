#!/usr/bin/env bash
# GraphIDS ladder on NF-CSE-CIC-IDS2018-v3 (published config: fraction 0.2 per attack class, seed-dependent).
# Single lane. Waits for NIDS_chain (UNSW q2-A) and NIDS_prep_cic18 to finish. Resumable: skips cells whose log
# has the final metric. Workers: GRAPHIDS_NUM_WORKERS=2 for ALL CIC18 cells (D29; UNSW used 1).
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; export GRAPHIDS_NUM_WORKERS=2
cd "$R/repos/GraphIDS"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/gpu"; mkdir -p "$OUT/ckpt"; D="$R/data/graphids_cic18"
log_() { echo "$(date '+%F %T') [cic18] $*" >> "$OUT/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
commit_gb() { powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)' < /dev/null | tr -d '\r'; }
st() { powershell -NoProfile -Command "(Get-ScheduledTask -TaskName $1).State" < /dev/null | tr -d '\r'; }
done_() { [ -f "$OUT/graphids_cic18_$1_s$2.log" ] && grep -q "Test macro F1" "$OUT/graphids_cic18_$1_s$2.log"; }

while [ "$(st NIDS_chain)" = "Running" ] || [ "$(st NIDS_prep_cic18)" = "Running" ]; do sleep 120; done
grep -q sha256_dedup "$D/prep_stats.json" 2>/dev/null || { log_ "ABORT: data prep not finished ($D/prep_stats.json)"; exit 1; }
log_ "predecessors finished -> start (workers=$GRAPHIDS_NUM_WORKERS)"

# tag | data kind | split_mode | GRAPHIDS_LABELFREE   (priority order: replication gate, leakage axis, P_clean first)
LIST="P0w2|orig|stratified|0
P3b_wday|orig|within_day|0
P5_clean|dedup|within_day|1
P1dedup|dedup|stratified|0
P3a_temporal|orig|temporal|0
P3b_dedup_wday|dedup|within_day|0
P5only_labelfree|orig|stratified|1"

while IFS="|" read -r tag kind split lf <&3; do
  for s in 0 1 2 3 4; do
    done_ "$tag" "$s" && continue
    while [ "$(free_gb)" -lt 14 ] || [ "$(commit_gb)" -lt 12 ]; do log_ "waiting: RAM free $(free_gb) GB, commit free $(commit_gb) GB"; sleep 300; done
    log="$OUT/graphids_cic18_${tag}_s$s.log"; ck="$OUT/ckpt/cic18_${tag}_s$s.ckpt"; rm -f "$ck"
    log_ "start $tag seed $s (RAM free $(free_gb) GB)"
    GRAPHIDS_LABELFREE=$lf "$PY" main.py --data_dir "$D/$kind" --config configs/NF-CSE-CIC-IDS2018-v3.yaml --seed "$s" \
      --split_mode "$split" --reload_dataset --checkpoint "$ck" < /dev/null > "$log" 2>&1
    rc=$?; echo "GRAPHIDS_LABELFREE=$lf data=$kind split=$split workers=$GRAPHIDS_NUM_WORKERS" >> "$log"
    log_ "end $tag seed $s exit $rc $(grep -E 'Test macro F1|Test PR-AUC|Peak GPU' "$log" | tr '\n' ' ')"
  done
done 3<<<"$LIST"
log_ "DONE"
