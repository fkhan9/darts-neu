#!/usr/bin/env bash
# DP2 calibration pilot: how much does the thinned class suffer without any correction?
# Retrains the baseline genotype (seed1_e80) with the class "inclusion" cut to 10%, 5%, 2%.
# Two retrain seeds per level (the retrain noise is about one test image).
# About 5 minutes per run, about 30 minutes in total.
#   cd /root/darts-neu && bash scripts/queue_dp2_pilot.sh
source "$(dirname "$0")/pod_queue.sh"
GENO="$RESULTS/seed1_e80/search/genotype.txt"
CLASS="inclusion"

for frac in 0.1 0.05 0.02; do
  for seed in 1 2; do
    job "pilot_${CLASS}_${frac}_s${seed}" retrain "pilot_${CLASS}_${frac}_s${seed}" "$GENO" "$seed" \
        --set data.reduce_class="$CLASS" --set data.reduce_fraction="$frac"
  done
done
finish_queue
