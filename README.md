# darts-neu

Differentiable architecture search (DARTS) and one-shot NAS for manufacturing
surface-defect classification on the NEU-CLS dataset. This repository holds the
code behind the thesis *Evidence-Based Design Principles for DARTS and One-Shot
Neural Architecture Search in Manufacturing Defect Classification*, and in
particular the verification experiments of Chapter 6.

Every experiment is a **search** (`train_search.py`) followed by a **retrain**
(`train_final.py`). Both are driven by a single configuration file
(`configs/default.yaml`) with command-line overrides; no setting is hard-coded
in the scripts, and each run writes a snapshot of its exact configuration.

> **Where the results come from.** The Chapter 6 experiments were developed and
> executed on a RunPod GPU instance (NVIDIA RTX PRO 4500 Blackwell, CUDA 12.8)
> during November 2026. The code here is the exact version that produced the
> reported results. Each run folder additionally stores a snapshot of its
> resolved configuration, so every result can be traced back to the settings
> that produced it.

## Environment

- Ubuntu 24.04, Python 3.12
- NVIDIA RTX PRO 4500 Blackwell (single GPU), driver 595.112.13, CUDA 12.8
- PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, NumPy 2.5.2, PyYAML 6.0.3, matplotlib

Install (CUDA 12.8):

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The code falls back to CPU if no GPU is present, but a search is then very slow.

## Data

NEU-CLS is the classification release of the NEU surface-defect database: 1,800
grayscale images, 6 defect classes of 300 images each. Build the split folder
once:

```bash
python scripts/split_neu_cls.py <path-to-raw-NEU-CLS> data/NEU-CLS-final
```

This writes `data/NEU-CLS-final/` with the per-class folders that `data.root`
points to. Images are read at 96x96. The train/test split is fixed by
`data.split_seed=42` and is identical across every seed and every arm.

## Configuration

All settings live in `configs/default.yaml`. Override any key on the command
line with `--set key=value` (an unknown key is an error, not a silent no-op),
and `--seed` sets the global seed. A snapshot of the resolved configuration is
saved inside each run folder.

The knobs used in Chapter 6:

| Setting | Meaning |
|---|---|
| `search.epochs` (50 / 80) | search length |
| `search.arch_lr` (3e-4 / 3e-3) | alpha (architecture) learning rate |
| `data.noise_std` (0.10 / 0.20) | DP1: Gaussian input noise |
| `data.reduce_class`, `data.reduce_fraction` (0.10 / 0.05 / 0.02) | DP2: which class is thinned, and to what fraction |
| `search.oversample`, `retrain.oversample` | DP2: at which stage random oversampling is applied |

## Running one experiment

```bash
python train_search.py --name seed1_e80 --seed 1 --set search.epochs=80
python train_final.py  --name seed1_e80 --seed 1
```

Outputs land in `runs/seed1_e80/`:

- `search/`: `genotype.txt`, `summary.json`, `epochs.jsonl`, `search_curves.png`, `meta.json`, `config.yaml`
- `retrain/`: `metrics.json`, `per_image.csv`, `retrain_curves.png`, `final_model.pt`, `config.yaml`

The model evaluated is always the last epoch; the test set is never used for
selection.

## Reproducing Chapter 6

The `scripts/queue_*.sh` files run these batches unattended on a pod and are safe
to restart (a finished job is detected and skipped). The individual commands:

**Baseline searches (Section 6.2)**

```bash
python train_search.py --name seed1_e80   --seed 1 --set search.epochs=80
python train_search.py --name seed1_lr3e3 --seed 1 --set search.arch_lr=0.003
for s in 1 2 3 4 5; do python train_final.py --name seed1_e80 --seed $s; done
```

**Noise pilot (Section 6.3)** — baseline genotype retrained on noisy data:

```bash
for sig in 0.05 0.1 0.2; do for s in 1 2; do
  python train_final.py --name noisepilot_${sig}_s${s} \
    --genotype_file runs/seed1_e80/search/genotype.txt --seed $s --set data.noise_std=$sig
done; done
```

**DP1 noise gate (Section 6.3)** — one search per noise level, then the stop-rule replay:

```bash
for sig in 0.1 0.2; do
  python train_search.py --name gate_noise${sig}_lr3e3_s1 --seed 1 \
    --set search.arch_lr=0.003 --set data.noise_std=$sig
  python train_final.py  --name gate_noise${sig}_lr3e3_s1 \
    --genotype_file runs/gate_noise${sig}_lr3e3_s1/search/genotype.txt --seed 1 --set data.noise_std=$sig
done
python scripts/replay_rules.py runs/seed1_e80 runs/seed1_lr3e3 \
    runs/gate_noise0.1_lr3e3_s1 runs/gate_noise0.2_lr3e3_s1
```

**DP2 pilot (Section 6.4)** — inclusion thinned, no correction:

```bash
for frac in 0.1 0.05 0.02; do for s in 1 2; do
  python train_final.py --name pilot_inclusion_${frac}_s${s} \
    --genotype_file runs/seed1_e80/search/genotype.txt --seed $s \
    --set data.reduce_class=inclusion --set data.reduce_fraction=$frac
done; done
```

**DP2 arms (Section 6.4)** — inclusion at 5%, three arms, 5 seeds:

```bash
SEEDS="1 2 3 4 5" bash scripts/queue_dp2_arms.sh
```

or, per seed, the three arms explicitly:

```bash
# none: no correction
python train_search.py --name dp2_none_s$s --seed $s \
  --set data.reduce_class=inclusion --set data.reduce_fraction=0.05 --set search.arch_lr=0.003
python train_final.py  --name dp2_none_s$s --genotype_file runs/dp2_none_s$s/search/genotype.txt --seed $s \
  --set data.reduce_class=inclusion --set data.reduce_fraction=0.05
# retrain-only: reuses the "none" search, oversampling at the retrain
python train_final.py  --name dp2_rtonly_s$s --genotype_file runs/dp2_none_s$s/search/genotype.txt --seed $s \
  --set data.reduce_class=inclusion --set data.reduce_fraction=0.05 --set retrain.oversample=true
# both: oversampling at search and retrain
python train_search.py --name dp2_both_s$s --seed $s \
  --set data.reduce_class=inclusion --set data.reduce_fraction=0.05 --set search.arch_lr=0.003 --set search.oversample=true
python train_final.py  --name dp2_both_s$s --genotype_file runs/dp2_both_s$s/search/genotype.txt --seed $s \
  --set data.reduce_class=inclusion --set data.reduce_fraction=0.05 --set retrain.oversample=true
```

## Repository layout

Top level:

- `train_search.py` — architecture search. Bilevel update: network weights by SGD, the alphas by the architect's own Adam.
- `train_final.py` — discretize the genotype, retrain from scratch on the full training set, evaluate once on the held-out test set.
- `configs/default.yaml` — every setting a run depends on.

`src/`:

- `model_search.py`, `cell.py`, `operations.py` — the supernet, the cells, and the eight candidate operations.
- `architect.py` — the bilevel (alpha) update.
- `model_final.py` — the discretized network used for retraining.
- `genotypes.py` — the genotype datatype.
- `dataset.py` — NEU-CLS loading, the fixed split, class reduction (DP2), random oversampling, and Gaussian input noise (DP1).
- `config.py` — YAML configuration, `--set` overrides, and the per-run snapshot.
- `runtime.py` — seeding, run folders, atomic checkpoints, JSONL logging.
- `metrics.py`, `evalutil.py` — predictions and the classification report.
- `arch_stats.py` — skip and parameter-free counts and the softmax mass per cell (the DP1 signals).
- `plotting.py` — the per-run search and retrain curves (matplotlib, Agg; drawn from the logs).

`scripts/`:

- `split_neu_cls.py`, `organize.py` — build the dataset folder.
- `queue_tonight.sh`, `queue_dp2_pilot.sh`, `queue_dp2_arms.sh`, `queue_dp2_smoke.sh` — the exact experiment batches.
- `pod_queue.sh` — the unattended-run helper (skip-if-done, per-job logs, stop the pod at the end).
- `pod_setup.sh` — one-time setup after a pod restart (installs packages, stages the data to local disk).
- `replay_rules.py` — replay the DP1 stop rules on finished search logs (no GPU needed).
- `summarize_runs.py` — collect metrics across runs.
- `recover_logs.py` — rebuild `epochs.jsonl` from checkpoints (used once after a lost log).
- `plot_run.py`, `smoke_check.py`, `where.sh` — small helpers.

## Reproducibility notes

- One global seed per run (`run.seed`) seeds Python, NumPy and PyTorch.
- The train/test split (`data.split_seed=42`) and the test-noise pattern (`data.noise_seed=1234`) are fixed and identical across seeds and arms.
- Each run writes a configuration snapshot, a per-epoch log and resumable checkpoints; a finished run is recognised by its `summary.json` / `metrics.json` and skipped.
- The thesis figures are rendered with matplotlib from these logs; every value in the data figures comes from `epochs.jsonl`, `summary.json`, `metrics.json` or `per_image.csv` written by the code here.

## Approximate runtimes (RTX PRO 4500 Blackwell)

- 50-epoch search: about 65-90 min; 80-epoch baseline search: about 132 min.
- One retrain (50 epochs): about 3-7 min.
- One DP2 arm (search + retrain) per seed: about 3 h 15 min; five seeds about 16 h.
