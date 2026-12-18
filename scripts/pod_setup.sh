#!/usr/bin/env bash
# Run once after every pod (re)start, from the repo on the persistent volume:
#   cd /workspace/darts-neu && bash scripts/pod_setup.sh
# Installs missing Python packages and puts a copy of the data on the fast local disk
# (reading the images from the network volume left the GPU idle). Both are lost when a pod stops.
cd "$(dirname "$0")/.."
python -c "import numpy, yaml, matplotlib, tqdm" 2>/dev/null || pip install numpy pyyaml tqdm matplotlib || pip install --break-system-packages numpy pyyaml tqdm matplotlib
[ -d /root/neu_data/NEU-CLS-final ] || { mkdir -p /root/neu_data && cp -r /workspace/data/NEU-CLS-final /root/neu_data/; }
mkdir -p data && rm -f data/NEU-CLS-final && ln -s /root/neu_data/NEU-CLS-final data/NEU-CLS-final
python -c "import torch; print('torch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
ls data/NEU-CLS-final
