"""
Table of the finished runs under a results root whose folder name starts with a prefix.
Arms are read from names like dp2_none_s1, dp2_rtonly_s1, dp2_both_s1 (also smoke_corr_s1).
  python scripts/summarize_runs.py /workspace/results dp2_
Differences to the control are only descriptive (no significance test).
"""
import glob
import json
import os
import re
import sys

import numpy as np


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def main(root, prefix):
    rows = []
    for d in sorted(glob.glob(os.path.join(root, prefix + '*'))):
        name = os.path.basename(d)
        m = load(os.path.join(d, 'retrain', 'metrics.json'))
        s = load(os.path.join(d, 'search', 'summary.json'))
        if m is None and s is None:
            continue
        mm = re.match(r'.*_(none|rtonly|both|corr)_s(\d+)$', name)
        r = {'name': name, 'arm': mm.group(1) if mm else '?', 'seed': int(mm.group(2)) if mm else 0}
        if s and r['arm'] != 'rtonly':
            fn = s.get('final_normal', {})
            r['skips'], r['pf'] = fn.get('skip_count'), fn.get('param_free_count')
        if m:
            cls = m['classes']
            i = cls.index('inclusion') if 'inclusion' in cls else None
            r.update(acc=m['accuracy'], err=m['errors'], mf1=m['macro_f1'], params=m['parameters'])
            if i is not None:
                r.update(inc_f1=m['f1'][i], inc_rec=m['recall'][i])
        rows.append(r)
    if not rows:
        print('no finished runs yet')
        return
    order = {'none': 0, 'rtonly': 1, 'both': 2, 'corr': 3, '?': 4}
    rows.sort(key=lambda r: (r['seed'], order[r['arm']]))
    print(f'{"run":<18}{"errors":>7}{"acc %":>8}{"incl F1":>9}{"incl rec":>9}{"macroF1":>9}{"params":>9}{"skip/pf (normal cell)":>24}')
    for r in rows:
        sp = f'{r["skips"]}/{r["pf"]}' if r.get('skips') is not None else '-'
        if 'acc' in r:
            print(f'{r["name"]:<18}{r["err"]:>7}{100 * r["acc"]:>8.2f}{r.get("inc_f1", float("nan")):>9.3f}'
                  f'{r.get("inc_rec", float("nan")):>9.3f}{r["mf1"]:>9.3f}{r["params"]:>9}{sp:>24}')
        else:
            print(f'{r["name"]:<18}{"search done, retrain pending":>50}{sp:>24}')
    print()
    by = {}
    for r in rows:
        if 'acc' in r:
            by.setdefault(r['arm'], []).append(r)
    print(f'{"arm":<8}{"n":>3}{"acc mean":>10}{"acc SD":>8}{"incl F1 mean":>14}{"incl F1 SD":>12}')
    stats = {}
    for arm in ('none', 'rtonly', 'both', 'corr'):
        rs = by.get(arm)
        if not rs:
            continue
        a = np.array([r['acc'] for r in rs]) * 100
        f = np.array([r['inc_f1'] for r in rs])
        sd = lambda x: float(x.std(ddof=1)) if len(x) > 1 else float('nan')
        stats[arm] = (a.mean(), sd(a), f.mean(), sd(f))
        print(f'{arm:<8}{len(rs):>3}{a.mean():>10.2f}{sd(a):>8.2f}{f.mean():>14.3f}{sd(f):>12.3f}')
    if 'none' in stats and len(by['none']) > 1:
        print('\ndifference to the control arm "none" (mean) and the SD of the control, descriptive only:')
        for arm in ('rtonly', 'both'):
            if arm in stats:
                print(f'  {arm}: acc {stats[arm][0] - stats["none"][0]:+.2f} points (control SD {stats["none"][1]:.2f}), '
                      f'incl F1 {stats[arm][2] - stats["none"][2]:+.3f} (control SD {stats["none"][3]:.3f})')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '/workspace/results', sys.argv[2] if len(sys.argv) > 2 else 'dp2_')
