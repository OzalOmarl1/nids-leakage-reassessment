#!/usr/bin/env bash
# One-off: build GraphIDS-format NF-CSE-CIC-IDS2018-v3 data (orig copy + dedup) under data/graphids_cic18.
R="$(cd "$(dirname "$0")/.." && pwd)"; source "$R/env.sh"; cd "$R"
SRC="$(ls data/ex/nf_cic18_v3/*/data/NF-CICIDS2018-v3.csv)"
[ -f data/graphids_cic18/prep_stats.json ] && grep -q sha256_dedup data/graphids_cic18/prep_stats.json && { echo "already done"; exit 0; }
echo "$(date '+%F %T') [prep-cic18] start" >> results/gpu/runs.txt
.venv-gpu/Scripts/python.exe -I scripts/make_graphids_cic18_data.py "$SRC" data/graphids_cic18
echo "$(date '+%F %T') [prep-cic18] end exit $?" >> results/gpu/runs.txt
