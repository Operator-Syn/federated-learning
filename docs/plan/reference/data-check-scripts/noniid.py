"""Per-station differences behind the non-IID passage in Ch3 3.3 (Dec 17 2026).
Uses the demand_levels.py labels and the ch3_current_rule.py tier basis (allocation exactly 0).
Run from data-check:  python3 -I scripts/noniid.py > out/noniid.txt"""
import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/demand_levels.py')
L, part, ser, num, T = g['L'], g['part'], g['ser'], g['num'], g['T']
stations = sorted({key[1] for key in ser})
def rng(d, f=lambda x: x):
    v = sorted(d[s] for s in stations); return f(v[0]), f(statistics.median(v)), f(v[-1])
tr = collections.Counter(key[1] for (key, k) in L if part(k) == 'train')
al = collections.Counter(key[1] for (key, k) in L)
print('labelled training months per station min/median/max', rng(tr), 'total', sum(tr.values()))
print('labelled months (all parts) per station min/median/max', rng(al))
v = sorted(tr[s] for s in stations); print('largest/smallest training', round(v[-1]/v[0], 1))
z = collections.defaultdict(list)
for (f, k, s), r in T.items(): z[s].append(num(r['allocation']) == 0)
zs = {s: 100 * sum(x) / len(x) for s, x in z.items()}
print('zero-allocation share % per station min/median/max', rng(zs, lambda x: round(x, 1)))
med = collections.defaultdict(set)
for (f, s), vv in ser.items():
    if any((a or 0) > 0 for a in vv.values()): med[s].add(f)
nm = {s: len(med[s]) for s in stations}
print('medicines supplied at least once per station min/median/max', rng(nm), 'of', len({f for f, s in ser}))
lab = collections.defaultdict(set)
for ((f, s), k) in L: lab[s].add(f)
nl = {s: len(lab[s]) for s in stations}
print('medicines with a labelled month per station min/median/max', rng(nl))
su = collections.Counter(key[1] for (key, k), l in L.items() if l == 'surge')
ss = {s: 100 * su[s] / al[s] for s in stations}
print('surge share % of labelled months per station min/median/max', rng(ss, lambda x: round(x, 1)))
pk = {}
for s in stations:
    c = collections.Counter(k for (key, k), l in L.items() if l == 'surge' and key[1] == s)
    pk[s] = c.most_common(1)[0][0] if c else None
print('distinct months in which stations had most surges', len({x for x in pk.values() if x}), collections.Counter(pk.values()).most_common(5))
co = collections.Counter()
for ((f, s), k), l in L.items():
    if l == 'surge': co[(f, k)] += 1
print('surge medicine-months: count', len(co), 'with exactly one station', sum(1 for x in co.values() if x == 1), 'median stations', statistics.median(co.values()), 'max', max(co.values()))
