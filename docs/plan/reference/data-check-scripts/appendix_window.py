"""Appendix A and Ch3 figures under Yash's chosen rule (Captopril band 2 as 2025, Dec 15 2026)."""
import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
T = g['table'](relabel={**g['GLI'], **g['AML'], **g['CAP']}, window=g['W'])
d = collections.Counter()
for r in T.values():
    v = r['distributed']
    if num(v) is not None: d['numeric'] += 1
    elif v.strip() == '': d['blank'] += 1
    else: d['text:' + v.strip().lower()] += 1
print('cells', len(T), dict(d))
oos_pos = sum(1 for r in T.values() if 'stock' in r['distributed'].lower() and (num(r['allocation']) or 0) > 0)
print('out of stock with positive allocation', oos_pos)
mis = collections.Counter((k[0], k[1]) for k, r in T.items() if num(r['allocation']) is not None and num(r['distributed']) is not None and num(r['allocation']) != num(r['distributed']))
print('mismatch blocks', mis.most_common(10))
ratio = [num(r['registered']) / num(r['allocation']) for r in T.values() if (num(r['allocation']) or 0) > 0 and (num(r['registered']) or 0) > 0]
print('median registered/allocation', round(statistics.median(ratio), 2), len(ratio))
def part(k): return 'train' if k <= (2025, 6) else ('val' if k <= (2025, 9) else 'test')
series = collections.defaultdict(dict)
for (f, k, s), r in T.items(): series[(f, s)][k] = num(r['allocation'])
for m in range(4, 13):
    print('min', m, sum(1 for v in series.values() if sum(1 for k, a in v.items() if part(k) == 'train' and (a or 0) > 0) >= m))
