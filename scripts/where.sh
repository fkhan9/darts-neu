#!/usr/bin/env bash
# One look at a running queue: status, current job, results table so far, GPU.
#   bash scripts/where.sh            (RESULTS=/workspace/results_smoke bash scripts/where.sh for the smoke test)
R="${RESULTS:-/workspace/results}"
echo "--- status (last 4)"; tail -n 4 "$R/_queue/status.txt"
f=$(ls -t "$R"/_queue/*.log 2>/dev/null | head -1)
echo "--- current log: $f"; [ -n "$f" ] && tail -n 2 "$f" | cut -c1-220
echo "--- results so far"; cat "$R/_queue/progress.txt" 2>/dev/null
echo "--- GPU"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
