#!/usr/bin/env bash
# Single-lane chain (user: no swapping): wait for lane2 (P0w1) -> finish XGB baselines (resumable) -> GraphIDS queue 2 as lane A only.
R="$(cd "$(dirname "$0")/.." && pwd)"; cd "$R"
st() { powershell -NoProfile -Command "(Get-ScheduledTask -TaskName $1).State" < /dev/null | tr -d '\r'; }
while [ "$(st NIDS_GraphIDS_lane2)" = "Running" ]; do sleep 120; done
echo "$(date '+%F %T') [chain] lane2 finished -> xgb" >> results/gpu/runs.txt
bash scripts/run_xgb_baselines.sh < /dev/null
echo "$(date '+%F %T') [chain] xgb finished -> q2 lane A" >> results/gpu/runs.txt
bash scripts/run_graphids_q2.sh A < /dev/null
