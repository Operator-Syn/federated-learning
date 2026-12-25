"""Share of station-medicine-months with zero allocation per station, window Jan 2024 - Dec 2025, recommended rule."""
import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
T = g['table'](relabel={**g['GLI'], **g['AML'], **g['CAP']}, window=g['W'])
z = collections.defaultdict(list)
for (f, k, s), r in T.items(): z[s].append(g['num'](r['allocation']) == 0)
sh = sorted((100 * sum(v) / len(v), s) for s, v in z.items())
for p, s in sh[:5] + sh[-5:]: print(f'{s:20s} {p:.1f}')
print('median', round(statistics.median(p for p, _ in sh), 1))
