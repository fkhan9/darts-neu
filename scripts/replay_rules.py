"""
Replay the DP1 stop rules on finished search logs. No GPU needed.

For every run it reads <run>/search/epochs.jsonl and reports, per epoch range:
  - the largest number of skip connections and of parameter-free operations
    (skip + pooling) in the discretized normal cell,
  - the epochs at which the DARTS+ style rule "2 or more skip connections in the
    normal cell" would have fired,
  - how the softmax weight on parameter-free operations (mass_normal.param_free)
    moves from the first epoch to the last,
  - how often the discretized genotype changed, and the longest stretch of
    epochs in which it stayed the same (a simple ranking-stability measure).

The rule is only checked from --min_epoch on, because the alphas are close to
random in the first epochs.

Usage:
    python scripts/replay_rules.py results/seed1_e80 results/seed1_lr3e3
"""

import argparse
import json
import os


def load_rows(run_dir):
    path = os.path.join(run_dir, 'search', 'epochs.jsonl')
    with open(path, 'r') as f:
        return [json.loads(line) for line in f if line.strip()]


def longest_stable(genotypes):
    best = run = 1
    for i in range(1, len(genotypes)):
        run = run + 1 if genotypes[i] == genotypes[i - 1] else 1
        best = max(best, run)
    return best


def replay(run_dir, min_epoch, skip_limit):
    rows = load_rows(run_dir)
    n = len(rows)
    late = [r for r in rows if r['epoch'] >= min_epoch]
    skips = [r['normal']['skip_count'] for r in rows]
    pf = [r['normal']['param_free_count'] for r in rows]
    fired = [r['epoch'] for r in late if r['normal']['skip_count'] >= skip_limit]
    mass = [r['mass_normal']['param_free'] for r in rows]
    gen = [json.dumps(r['genotype'], sort_keys=True) for r in rows]
    changes = [rows[i]['epoch'] for i in range(1, n) if gen[i] != gen[i - 1]]

    print(f'== {run_dir}  ({n} epochs)')
    print(f'  normal cell, all epochs: max skips {max(skips)}, max parameter-free ops {max(pf)}')
    print(f'  normal cell, from epoch {min_epoch}: max skips {max(r["normal"]["skip_count"] for r in late)}, '
          f'max parameter-free ops {max(r["normal"]["param_free_count"] for r in late)}')
    print(f'  rule ">= {skip_limit} skips" fires at epochs: {fired[:5] if fired else "never"}')
    print(f'  softmax mass on parameter-free ops (normal): first {mass[0]:.3f}, '
          f'min {min(mass):.3f}, max {max(mass):.3f}, last {mass[-1]:.3f}')
    print(f'  genotype changed in {len(changes)} of {n - 1} epochs, last change at epoch '
          f'{changes[-1] if changes else "none"}, longest unchanged stretch {longest_stable(gen)} epochs')
    print(f'  largest change of any alpha since initialisation (last epoch): {rows[-1]["alpha_max_abs_change"]:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='run folders that contain search/epochs.jsonl')
    ap.add_argument('--min_epoch', type=int, default=10)
    ap.add_argument('--skip_limit', type=int, default=2)
    a = ap.parse_args()
    for r in a.runs:
        replay(r, a.min_epoch, a.skip_limit)


if __name__ == '__main__':
    main()
