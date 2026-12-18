#!/usr/bin/env bash
# DP2 arms: class "inclusion" thinned to 5% of its train images (12 of 240), 5 seeds, three arms.
#   none         : no correction (search and retrain on the imbalanced data)
#   retrain-only : search as in "none", correction (random oversampling) at the retrain only
#                  (reuses the search of "none", so only a new retrain is needed)
#   both         : correction at the search and at the retrain
# Search settings: arch_lr 3e-3, 50 epochs (the main configuration of the thesis).
# Per seed about 3 h 15 min on the RTX PRO 4500; 5 seeds about 16 h.
# Seeds can be split over two pods:  SEEDS="1 2 3" bash scripts/queue_dp2_arms.sh   and   SEEDS="4 5" ...
# Every job is skipped if it already finished, so the script can be started again after an interruption.
#   cd /root/darts-neu && nohup bash scripts/queue_dp2_arms.sh > /workspace/queue_dp2_arms.out 2>&1 &
source "$(dirname "$0")/pod_queue.sh"
SEEDS="${SEEDS:-1 2 3 4 5}"
LEVEL="${LEVEL:-0.05}"
progress () { python scripts/summarize_runs.py "$RESULTS" dp2_ > "$QDIR/progress.txt" 2>&1; }
IMB="--set data.reduce_class=inclusion --set data.reduce_fraction=$LEVEL --set search.arch_lr=0.003"

for s in $SEEDS; do
  none="dp2_none_s${s}"
  rto="dp2_rtonly_s${s}"
  both="dp2_both_s${s}"

  job "${none}_search"  search  "$none" "$s" $IMB
  progress
  job "${none}_retrain" retrain "$none" "$RESULTS/$none/search/genotype.txt" "$s" \
      --set data.reduce_class=inclusion --set data.reduce_fraction="$LEVEL"
  progress

  job "${rto}_retrain"  retrain "$rto" "$RESULTS/$none/search/genotype.txt" "$s" \
      --set data.reduce_class=inclusion --set data.reduce_fraction="$LEVEL" --set retrain.oversample=true
  progress

  job "${both}_search"  search  "$both" "$s" $IMB --set search.oversample=true
  progress
  job "${both}_retrain" retrain "$both" "$RESULTS/$both/search/genotype.txt" "$s" \
      --set data.reduce_class=inclusion --set data.reduce_fraction="$LEVEL" --set retrain.oversample=true

  # appended log lines were lost on the pod volume once; rebuild epochs.jsonl from the checkpoints
  python scripts/recover_logs.py "$RESULTS" >> "$QDIR/recover.log" 2>&1
  progress
done
finish_queue
