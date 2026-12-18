#!/usr/bin/env bash
# First batch for the noise experiments and the DP2 pilot, run in this order:
#   1. DP2 pilot: baseline genotype retrained with the class "inclusion" cut to 10%, 5%, 2% (6 runs, about 30 min)
#   2. Noise pilot: baseline genotype retrained on noisy data, sigma 0.05, 0.10, 0.20 (6 runs, about 30 min)
#      This shows where the accuracy leaves the ceiling. Levels are fixed here, before any result is seen.
#   3. DP1 gate: one search per noise level 0.10 and 0.20 at arch_lr 3e-3, 50 epochs, seed 1,
#      each followed by a retrain (about 1h30 each). Use scripts/replay_rules.py on the finished searches.
# About 4 hours in total. Every job writes a checkpoint each epoch and is skipped if finished,
# so the script can simply be started again after an interruption.
#   cd /root/darts-neu && nohup bash scripts/queue_tonight.sh > /workspace/queue_tonight.out 2>&1 &
source "$(dirname "$0")/pod_queue.sh"
GENO="$RESULTS/seed1_e80/search/genotype.txt"

# 1. DP2 pilot
for frac in 0.1 0.05 0.02; do
  for seed in 1 2; do
    n="pilot_inclusion_${frac}_s${seed}"
    job "$n" retrain "$n" "$GENO" "$seed" \
        --set data.reduce_class=inclusion --set data.reduce_fraction="$frac"
  done
done

# 2. Noise pilot
for sigma in 0.05 0.1 0.2; do
  for seed in 1 2; do
    n="noisepilot_${sigma}_s${seed}"
    job "$n" retrain "$n" "$GENO" "$seed" --set data.noise_std="$sigma"
  done
done

# 3. DP1 gate: noisy searches
for sigma in 0.1 0.2; do
  n="gate_noise${sigma}_lr3e3_s1"
  job "${n}_search" search "$n" 1 --set search.arch_lr=0.003 --set data.noise_std="$sigma"
  job "${n}_retrain" retrain "$n" "$RESULTS/$n/search/genotype.txt" 1 --set data.noise_std="$sigma"
done
finish_queue
