# Dec 25 2026: class shares for Ch1 Section 1.4 under the Ch3 label rule as now written
# (Section 3.3.2, Eq 3.3-3.4): label series = registered patient count P; median of positive P in the
# preceding 12 months; surge if P > 1.5 x median, below usual if 0 < P < 0.7 x median, usual otherwise;
# no label if P = 0, P blank, or fewer than 6 positive months among the preceding 12.
# 2024 is history only (Section 3.3.3); shares are over labelled months Jan-Dec 2025.
# Window: 729 blocks / 34,263 cells (Gliclazide and Captopril second bands = 2025, Amlodipine 2026 band out).
# Run from data-check/:  python3 -I scripts/ch1_class_shares.py > out/ch1_class_shares.txt
import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=g['W'])
print('cells', len(T), 'blocks', len(T) / 47)
months = sorted({k for (_, k, _) in T}); idx = {k: i for i, k in enumerate(months)}
def part(k):
    if k < (2025, 1): return 'hist'
    return 'train' if k <= (2025, 8) else ('val' if k <= (2025, 10) else 'test')
P = collections.defaultdict(dict)
for (f, k, s), r in T.items():
    P[(f, s)][k] = num(r['registered'])
NAMES = ('below usual', 'usual', 'surge')
lab = {}; why = collections.Counter()
for key, v in P.items():
    for k in months:
        if k not in v or part(k) == 'hist': continue
        p = v[k]
        if p is None: why['blank'] += 1; continue
        if p == 0: why['zero (not supplied)'] += 1; continue
        i = idx[k]
        past = [x for x in (v.get(m) for m in months[max(0, i - 12):i]) if (x or 0) > 0]
        if len(past) < 6: why['fewer than 6 positive months'] += 1; continue
        M = statistics.median(past)
        lab[(key, k)] = 2 if p > 1.5 * M else (0 if p < 0.7 * M else 1)
c = collections.Counter((part(k), y) for (key, k), y in lab.items())
def line(name, parts):
    n = sum(c[(p, y)] for p in parts for y in range(3))
    sh = [100 * sum(c[(p, y)] for p in parts) / n for y in range(3)]
    print(f'{name:10s} n={n:6d} ' + ' '.join(f'{NAMES[y]} {sh[y]:5.1f}%' for y in range(3)))
print('\nLabelled months, 2025 (P label series, Ch3 rule)')
for p in ('train', 'val', 'test'): line(p, (p,))
line('all 2025', ('train', 'val', 'test'))
cells25 = sum(1 for key, v in P.items() for k in v if part(k) != 'hist')
print('\n2025 station-medicine months', cells25, 'labelled', len(lab), 'no label', sum(why.values()), dict(why))
stations = sorted({key[1] for key in P})
for p, parts in (('train', ('train',)), ('all 2025', ('train', 'val', 'test'))):
    per = {s: collections.Counter(y for (key, k), y in lab.items() if key[1] == s and part(k) in parts) for s in stations}
    print(f'\nPer station, {p} ({len(stations)} stations):')
    for y in (0, 2):
        v = sorted(per[s][y] for s in stations)
        print(f'  {NAMES[y]}: min {v[0]} median {statistics.median(v)} max {v[-1]}; stations with 0: {sum(x == 0 for x in v)}; with fewer than 5: {sum(x < 5 for x in v)}')
