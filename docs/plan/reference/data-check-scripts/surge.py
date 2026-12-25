"""Surge labels per station-medicine pair: cut-offs a=25, b=85 percentiles of the pair's positive
training-month allocations (Jan 2024 - Jun 2025); zero-allocation months are not targets;
pairs need at least 6 positive training months. Variants of percentile method and edge handling are
printed so the Ch3 figures (5.1 / 45.1 / 53.2 surge; 1,075 of 1,457 pairs; 343 never supplied) can be matched."""
import io, contextlib, runpy, collections, sys
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
rules = {'Ch3 rule': dict(relabel={**g['GLI'], **g['AML']}, merge_captopril=True, window=g['W']),
         'Recommended rule': dict(relabel={**g['GLI'], **g['AML'], **g['CAP']}, window=g['W'])}
def part(k):
    return 'train' if k <= (2025, 6) else ('val' if k <= (2025, 9) else 'test')
for name, kw in rules.items():
    T = g['table'](**kw)
    series = collections.defaultdict(dict)
    for (f, k, s), r in T.items(): series[(f, s)][k] = num(r['allocation'])
    npairs = len(series)
    never = sum(1 for v in series.values() if not any((a or 0) > 0 for k, a in v.items() if part(k) == 'train'))
    for method in ('linear', 'nearest', 'lower', 'higher'):
        for edge in ('strict', 'inclusive'):
            cnt = collections.Counter(); elig = 0
            for v in series.values():
                tr = [a for k, a in v.items() if part(k) == 'train' and (a or 0) > 0]
                if len(tr) < 6: continue
                elig += 1
                lo, hi = np.percentile(tr, 25, method=method), np.percentile(tr, 85, method=method)
                for k, a in v.items():
                    if not (a or 0) > 0: continue
                    p = part(k)
                    if edge == 'strict': lab = 'surge' if a > hi else ('below' if a < lo else 'usual')
                    else: lab = 'surge' if a >= hi else ('below' if a <= lo else 'usual')
                    cnt[(p, lab)] += 1
            sh = {p: (round(100 * cnt[(p, 'surge')] / sum(cnt[(p, l)] for l in ('surge', 'below', 'usual')), 1),
                      round(100 * cnt[(p, 'below')] / sum(cnt[(p, l)] for l in ('surge', 'below', 'usual')), 1)) for p in ('train', 'val', 'test')}
            print(f'{name:17s} {method:8s} {edge:9s} pairs {npairs} eligible {elig} never-supplied-in-train {never}  (surge%, below%) {sh}')
