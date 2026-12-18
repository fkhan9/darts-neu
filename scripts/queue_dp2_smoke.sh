#!/usr/bin/env bash
# Smoke test for the DP2 arms, about 20 minutes. Run with its own results folder:
#   cd /workspace/darts-neu && RESULTS=/workspace/results_smoke nohup bash scripts/queue_dp2_smoke.sh > /workspace/smoke.out 2>&1 &
# Part A: does correction at the retraining change the 5% result? (clean genotype of seed1_e80, seeds 1 and 2)
#         compare with pilot_inclusion_0.05_s1/s2 without correction (96.39 % and 95.83 %). Mechanics only, not a verdict.
# Part B: 2-epoch search and retrain through all three arms, to check counts, flags and logs.
# The pod is NOT stopped at the end.
export RESULTS="${RESULTS:-/workspace/results_smoke}"
source "$(dirname "$0")/pod_queue.sh"
GENO=/workspace/results/seed1_e80/search/genotype.txt
RED="--set data.reduce_class=inclusion --set data.reduce_fraction=0.05"
progress () { python scripts/summarize_runs.py "$RESULTS" smoke_ > "$QDIR/progress.txt" 2>&1; }

for s in 1 2; do
  n="smoke_corr_s${s}"
  job "$n" retrain "$n" "$GENO" "$s" $RED --set retrain.oversample=true
  progress
done

IMB="$RED --set search.arch_lr=0.003 --set search.epochs=2"
job smoke_none_s1_search  search  smoke_none_s1 1 $IMB
job smoke_none_s1_retrain retrain smoke_none_s1 "$RESULTS/smoke_none_s1/search/genotype.txt" 1 $RED --set retrain.epochs=2
job smoke_rtonly_s1_retrain retrain smoke_rtonly_s1 "$RESULTS/smoke_none_s1/search/genotype.txt" 1 $RED --set retrain.epochs=2 --set retrain.oversample=true
job smoke_both_s1_search  search  smoke_both_s1 1 $IMB --set search.oversample=true
job smoke_both_s1_retrain retrain smoke_both_s1 "$RESULTS/smoke_both_s1/search/genotype.txt" 1 $RED --set retrain.epochs=2 --set retrain.oversample=true
progress
python scripts/recover_logs.py "$RESULTS"
{ python scripts/summarize_runs.py "$RESULTS" smoke_; echo; python scripts/smoke_check.py "$RESULTS"; } | tee "$RESULTS/smoke_report.txt"
echo "$(date '+%F %T') SMOKE FINISHED" | tee -a "$QDIR/status.txt"
