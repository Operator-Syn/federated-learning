"""Demand levels under the ratio rule Yash chose on Dec 17 2026 (Ch3 Equation 3.1).
A supplied month (allocation > 0) of a station-medicine pair is labelled by comparing its allocation with
M = median of the pair's positive allocations in the previous 12 calendar months:
  surge if q > 1.5 M, below usual if q < 0.7 M, usual otherwise.
A month needs at least 6 supplied months among the previous 12; otherwise it has no level (inputs only).
Rule table: Gliclazide and Captopril band 2 as 2025, Amlodipine 10 mg kept as 2026, window Jan 2024 - Dec 2025.
Run from data-check:  python3 -I scripts/demand_levels.py > out/demand_levels.txt"""
import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=g['W'])
months = sorted({k for (_, k, _) in T}); idx = {k: i for i, k in enumerate(months)}
def part(k): return 'train' if k <= (2025, 6) else ('val' if k <= (2025, 9) else 'test')
ser = collections.defaultdict(dict)
for (f, k, s), r in T.items(): ser[(f, s)][k] = num(r['allocation'])
PARTS = ('train', 'val', 'test')

def label_all(hi=1.5, lo=0.7, minhist=6):
    out = {}
    for key, v in ser.items():
        for k, a in v.items():
            if not (a or 0) > 0: continue
            i = idx[k]; past = [x for x in (v.get(m) for m in months[max(0, i-12):i]) if (x or 0) > 0]
            if len(past) < minhist: continue
            r = a / statistics.median(past)
            out[(key, k)] = 'surge' if r > hi else ('below' if r < lo else 'usual')
    return out

def shares(L):
    c = collections.Counter((part(k), l) for (key, k), l in L.items())
    rows = []
    for p in PARTS + ('all',):
        n = sum(v for (pp, l), v in c.items() if p in ('all', pp))
        s = {l: sum(v for (pp, ll), v in c.items() if ll == l and p in ('all', pp)) for l in ('below', 'usual', 'surge')}
        rows.append((p, n, s))
    return rows

L = label_all()
print('Main rule: surge > 1.5 x median, below usual < 0.7 x median, >= 6 supplied months in previous 12')
for p, n, s in shares(L):
    print(f"  {p:5s} targets {n:6d}  below {s['below']:5d} ({100*s['below']/n:4.1f}%)  usual {s['usual']:6d} ({100*s['usual']/n:4.1f}%)  surge {s['surge']:5d} ({100*s['surge']/n:4.1f}%)")
supplied = sum(1 for v in ser.values() for a in v.values() if (a or 0) > 0)
print('  supplied station-months in window', supplied, '; without a level (too little history)', supplied - len(L))
first = min(k for (_, k) in L); print('  first month with a level', first)
pairs = {key for (key, k) in L}; print('  pairs with at least one labelled month', len(pairs), 'of', len(ser))
pt = {key for (key, k) in L if part(k) == 'train'}; ptest = {key for (key, k) in L if part(k) == 'test'}
print('  pairs with a labelled training month', len(pt), '; with a labelled test month', len(ptest))
print('  stations with at least one surge month', len({key[1] for (key, k), l in L.items() if l == 'surge'}))
print('  pairs with at least one surge month', len({key for (key, k), l in L.items() if l == 'surge'}))
st_test = collections.Counter(); st_n = collections.Counter()
for (key, k), l in L.items():
    if part(k) == 'test': st_n[key[1]] += 1; st_test[key[1]] += l == 'surge'
stations = sorted({key[1] for key in ser})
print('  stations with no surge in test months', sum(1 for s in stations if st_test[s] == 0), 'of', len(stations))
print('  test surge months per station: min', min(st_test[s] for s in stations), 'median', statistics.median([st_test[s] for s in stations]), 'max', max(st_test[s] for s in stations))
bt = collections.Counter()
for (key, k), l in L.items():
    if part(k) == 'test' and l == 'below': bt[key[1]] += 1
print('  stations with no below-usual month in test months', sum(1 for s in stations if bt[s] == 0), 'of', len(stations))
st_tr = collections.Counter()
for (key, k), l in L.items():
    if part(k) == 'train' and l == 'surge': st_tr[key[1]] += 1
print('  stations with no surge in training months', sum(1 for s in stations if st_tr[s] == 0))
print('  training surge months per station: min', min(st_tr[s] for s in stations), 'median', statistics.median([st_tr[s] for s in stations]))
# persistence: surge month followed by a supplied month; does allocation stay above the old median?
stay = back = tot = 0
for (key, k), l in L.items():
    if l != 'surge': continue
    i = idx[k]
    if i + 1 >= len(months): continue
    v = ser[key]; a, b = v.get(k), v.get(months[i+1])
    if not (b or 0) > 0: continue
    past = [x for x in (v.get(m) for m in months[max(0, i-12):i]) if (x or 0) > 0]
    med = statistics.median(past); tot += 1
    if b > 1.5 * med: stay += 1
    elif b <= 1.5 * med and b >= 0.7 * med: back += 1
print(f'  surges followed by a supplied month: {tot}; next month still above 1.5 x the old median: {stay} ({100*stay/tot:.0f}%); back within the usual band: {back}')
co = collections.Counter()
for ((f, s), k), l in L.items():
    if l == 'surge': co[(f, k)] += 1
print('  stations surging in the same medicine-month: median', statistics.median(co.values()), 'max', max(co.values()))
print('\nHistory minimum (supplied months among previous 12), main ratios')
for mh in (4, 5, 6, 7, 8):
    LL = label_all(minhist=mh); r = shares(LL)
    print(f"  min {mh}: targets train/val/test {r[0][1]}/{r[1][1]}/{r[2][1]}; pairs {len({key for (key, k) in LL})}; surge % {'/'.join(f'{100*x[2]['surge']/x[1]:.1f}' for x in r[:3])}")
print('\nSensitivity: surge ratio (below-usual ratio kept at 0.7)')
for hi in (1.3, 1.5, 2.0):
    r = shares(label_all(hi=hi))
    print(f"  surge > {hi}: surge % train/val/test/all {'/'.join(f'{100*x[2]['surge']/x[1]:.1f}' for x in r)}")
