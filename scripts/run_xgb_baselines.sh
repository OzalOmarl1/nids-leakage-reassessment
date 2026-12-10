#!/usr/bin/env bash
# Baseline lane: trivial floor + GPU XGBoost on both NF v3 datasets. RAM guard 8 GB. Resumable.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R"
free_gb() { awk '/MemFree/ {printf "%d", $2/1048576}' /proc/meminfo; }
PY="$R/.venv-gpu/Scripts/python.exe"; L="$R/results/runs_baselines.txt"
job() { # name csv frac
  while [ "$(free_gb)" -lt 8 ]; do echo "$(date '+%F %T') waiting RAM $(free_gb) GB" >> "$L"; sleep 300; done
  echo "$(date '+%F %T') start $1" >> "$L"
  "$PY" -I scripts/baseline_xgb_gpu.py "$2" "results/xgb_$1.csv" "$3" >> "results/xgb_$1.log" 2>&1
  echo "$(date '+%F %T') end $1 exit $?" >> "$L"
}
job nf_unsw_v3 "data/graphids/NF-UNSW-NB15-v3/NF-UNSW-NB15-v3.csv" 1.0
job nf_cic18_v3_f20 "$(ls data/ex/nf_cic18_v3/*/data/NF-CICIDS2018-v3.csv)" 0.2
echo "$(date '+%F %T') DONE" >> "$L"
