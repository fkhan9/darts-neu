"""
Checks the mechanics of the DP2 smoke test (2-epoch searches and retrains, class inclusion at 5%).
  python scripts/smoke_check.py /workspace/results_smoke
Prints PASS or FAIL per check. It does not judge accuracy.
"""
import json
import os
import sys

root = sys.argv[1] if len(sys.argv) > 1 else '/workspace/results_smoke'
fails = 0


def load(p):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return None


def check(ok, msg):
    global fails
    print(('PASS  ' if ok else 'FAIL  ') + msg)
    fails += 0 if ok else 1


def nrows(p):
    return sum(1 for l in open(p) if l.strip()) if os.path.exists(p) else -1


for arm in ('none', 'both'):
    d = os.path.join(root, f'smoke_{arm}_s1', 'search')
    s = load(os.path.join(d, 'summary.json'))
    check(s is not None, f'{arm}: search finished (summary.json)')
    if s is None:
        continue
    di = s['data_info']
    c = di['search_train_counts']
    i = di['classes'].index('inclusion')
    others = sorted(x for k, x in enumerate(c) if k != i)
    check(c[i] < 0.2 * others[len(others) // 2], f'{arm}: inclusion thinned in the search train half {c}')
    if arm == 'both':
        a = di.get('search_train_counts_after_oversampling')
        check(a is not None and len(set(a)) == 1, f'both: search train half balanced by oversampling {a}')
    else:
        check('search_train_counts_after_oversampling' not in di, 'none: no oversampling in the search')
    check(os.path.exists(os.path.join(d, 'genotype.txt')), f'{arm}: genotype.txt written')
    check(nrows(os.path.join(d, 'epochs.jsonl')) == 2, f'{arm}: epochs.jsonl has 2 rows (after recovery)')

for arm, over in (('none', False), ('rtonly', True), ('both', True), ('corr', True)):
    d = os.path.join(root, f'smoke_{arm}_s1' if arm != 'corr' else 'smoke_corr_s1', 'retrain')
    m = load(os.path.join(d, 'metrics.json'))
    check(m is not None, f'{arm}: retrain finished (metrics.json)')
    if m is None:
        continue
    di = m['data_info']
    c = di['retrain_counts']
    i = di['classes'].index('inclusion')
    check(c[i] == 12, f'{arm}: inclusion has 12 train images in the retrain {c}')
    check(bool(m.get('oversample_retrain')) == over, f'{arm}: oversample flag is {over}')
    a = di.get('retrain_counts_after_oversampling')
    check((a is not None and len(set(a)) == 1) if over else a is None,
          f'{arm}: retrain set {"balanced " + str(a) if over else "not oversampled"}')
    check(m['classes'][i] == 'inclusion' and len(m['f1']) == 6, f'{arm}: per-class metrics present')

print('\nALL MECHANICS CHECKS PASSED' if fails == 0 else f'\n{fails} CHECK(S) FAILED')
