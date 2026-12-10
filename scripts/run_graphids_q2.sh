#!/usr/bin/env bash
# GraphIDS queue 2 on NF-UNSW-NB15-v3: P3a s3-4 + P3b / P5 ladder cells. Usage: run_graphids_q2.sh <LANE A|B> [wait_task]
# - Shared work list; each run is claimed atomically (mkdir) so two lanes never run the same cell.
# - Each lane has its OWN data copy (data/lanes/<LANE>/{orig,dedup}): GraphIDS caches processed graphs per
#   <data_dir>/pyg_graph_data/<name>[_<split>] and --reload_dataset rmtree's it, so lanes must not share data_dir.
# - Unique --checkpoint per cell (GraphIDS otherwise auto-resumes from GraphIDS_<dataset>_<seed>.ckpt).
# - RAM guard: start only if MemFree >= 8 GB and free commit >= 7 GB (no swapping).
LANE="$1"; WAIT_TASK="$2"
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R/repos/GraphIDS"
PY="$R/.venv-gpu/Scripts/python.exe"; OUT="$R/results/gpu"; CL="$OUT/claims"; mkdir -p "$CL" "$OUT/ckpt"
D="$R/data/lanes/$LANE"
log_() { echo "$(date '+%F %T') [q2-$LANE] $*" >> "$OUT/runs.txt"; }
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
commit_gb() { powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB)' | tr -d '\r'; }
done_() { [ -f "$OUT/graphids_unsw_$1_s$2.log" ] && grep -q "Test macro F1" "$OUT/graphids_unsw_$1_s$2.log"; }

if [ -n "$WAIT_TASK" ]; then
  while [ "$(powershell -NoProfile -Command "(Get-ScheduledTask -TaskName $WAIT_TASK).State" | tr -d '\r')" = "Running" ]; do sleep 120; done
  log_ "predecessor $WAIT_TASK finished"
fi
# release this lane's stale claims (crashed / killed runs without a final metric)
for c in "$CL"/*; do [ -f "$c/lane" ] && [ "$(cat "$c/lane")" = "$LANE" ] && { b=$(basename "$c"); done_ "${b%_s*}" "${b##*_s}" || rm -rf "$c"; }; done

# tag | data kind | split_mode | GRAPHIDS_LABELFREE
LIST="P3a_temporal|orig|temporal|0
P3b_dedup_wday|dedup|within_day|0
P5_clean|dedup|within_day|1
P5only_labelfree|orig|stratified|1
P3b_wday|orig|within_day|0"

while IFS="|" read -r tag kind split lf <&3; do
  for s in 0 1 2 3 4; do
    done_ "$tag" "$s" && continue
    mkdir "$CL/${tag}_s$s" 2>/dev/null || continue   # claimed by the other lane
    echo "$LANE" > "$CL/${tag}_s$s/lane"
    while [ "$(free_gb)" -lt 8 ] || [ "$(commit_gb)" -lt 7 ]; do log_ "waiting: RAM free $(free_gb) GB, commit free $(commit_gb) GB"; sleep 300; done
    log="$OUT/graphids_unsw_${tag}_s$s.log"; ck="$OUT/ckpt/${tag}_s$s.ckpt"; rm -f "$ck"
    log_ "start $tag seed $s (RAM free $(free_gb) GB)"
    GRAPHIDS_LABELFREE=$lf "$PY" main.py --data_dir "$D/$kind" --config configs/NF-UNSW-NB15-v3.yaml --seed "$s" \
      --split_mode "$split" --reload_dataset --checkpoint "$ck" < /dev/null > "$log" 2>&1
    rc=$?; echo "GRAPHIDS_LABELFREE=$lf data=$kind split=$split lane=$LANE" >> "$log"
    log_ "end $tag seed $s exit $rc $(grep -E 'Test macro F1|Test PR-AUC|Peak GPU' "$log" | tr '\n' ' ')"
  done
done 3<<<"$LIST"
log_ "DONE"
