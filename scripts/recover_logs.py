"""
Rebuild epochs.jsonl from ckpt_last.pt for every finished search and retrain
folder under a results root. On the pod volume some appended log lines were lost once; the
checkpoint holds the full list of epoch rows, so it is the reliable source.
The original file is kept as epochs_raw.jsonl when it differs from the checkpoint.

Usage:  python scripts/recover_logs.py /workspace/results
"""
import glob
import json
import os
import shutil
import sys

import torch


def main(root):
    fixed = 0
    for ck_path in sorted(glob.glob(os.path.join(root, '*', '*', 'ckpt_last.pt'))):
        d = os.path.dirname(ck_path)
        # only finished runs: a run that is still going (maybe on another pod) is left alone
        if not (os.path.exists(os.path.join(d, 'summary.json')) or os.path.exists(os.path.join(d, 'metrics.json'))):
            continue
        log = os.path.join(d, 'epochs.jsonl')
        try:
            rows = torch.load(ck_path, map_location='cpu', weights_only=False)['rows']
        except Exception as e:
            print('cannot read', ck_path, e)
            continue
        n_file = sum(1 for l in open(log) if l.strip()) if os.path.exists(log) else 0
        if n_file == len(rows):
            continue
        if os.path.exists(log):
            shutil.copyfile(log, os.path.join(d, 'epochs_raw.jsonl'))
        with open(log, 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        print(f'{d}: file had {n_file} rows, checkpoint has {len(rows)}; rewritten')
        fixed += 1
    print('folders rewritten:', fixed)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/workspace/results')
