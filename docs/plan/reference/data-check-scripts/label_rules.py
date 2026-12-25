"""Compare demand-level labeling rules on the current Ch3 rule table (Gliclazide and Captopril band 2 as 2025,
Amlodipine 10 mg kept as 2026, window Jan 2024 - Dec 2025). Targets = months with positive allocation."""
import io, contextlib, runpy, collections, statistics
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=g['W'])
months = sorted({k for (_, k, _) in T})
idx = {k: i for i, k in enumerate(months)}
def part(k): return 'train' if k <= (2025, 6) else ('val' if k <= (2025, 9) else 'test')
ser = collections.defaultdict(dict); reg = collections.defaultdict(dict)
for (f, k, s), r in T.items():
    ser[(f, s)][k] = num(r['allocation']); reg[(f, s)][k] = num(r['registered'])
# citywide total per medicine-month for detrending
medtot = collections.Counter()
for (f, k, s), r in T.items(): medtot[(f, k)] += num(r['allocation']) or 0
def report(name, labels):
    cnt = collections.Counter();
    for (p, lab) in labels: cnt[(p, lab)] += 1
    out = []
    for p in ('train', 'val', 'test'):
        n = sum(cnt[(p, l)] for l in ('below', 'usual', 'surge'))
        out.append(f"{p} n={n:5d} below {100*cnt[(p,'below')]/max(n,1):4.1f} usual {100*cnt[(p,'usual')]/max(n,1):4.1f} surge {100*cnt[(p,'surge')]/max(n,1):4.1f}")
    print(f"\n{name}\n  " + "\n  ".join(out))
def lab(q, lo, hi, strict=True):
    return 'surge' if q > hi else ('below' if q < lo else 'usual')
# A: fixed training percentiles 25/85
L = []
for key, v in ser.items():
    tr = [a for k, a in v.items() if part(k) == 'train' and (a or 0) > 0]
    if len(tr) < 6: continue
    lo, hi = np.percentile(tr, 25), np.percentile(tr, 85)
    L += [(part(k), lab(a, lo, hi)) for k, a in v.items() if (a or 0) > 0]
report('A. Current: fixed 25th/85th percentiles of training months', L)
# B: trailing window percentiles (past 12 / 6 months, >= 6 / 4 positive months)
for W, mn in ((12, 6), (6, 4)):
    L = []
    for key, v in ser.items():
        for k, a in v.items():
            if not (a or 0) > 0: continue
            i = idx[k]; past = [v.get(m) for m in months[max(0, i-W):i]]
            past = [x for x in past if (x or 0) > 0]
            if len(past) < mn: continue
            L.append((part(k), lab(a, np.percentile(past, 25), np.percentile(past, 85))))
    report(f'B. Trailing {W}-month 25th/85th percentiles (needs {mn} supplied months before)', L)
# C: ratio to median of previous 12 supplied months
for lo_r, hi_r in ((0.8, 1.2), (0.75, 1.33), (0.67, 1.5)):
    L = []
    for key, v in ser.items():
        for k, a in v.items():
            if not (a or 0) > 0: continue
            i = idx[k]; past = [x for x in (v.get(m) for m in months[max(0, i-12):i]) if (x or 0) > 0]
            if len(past) < 6: continue
            r = a / statistics.median(past)
            L.append((part(k), 'surge' if r > hi_r else ('below' if r < lo_r else 'usual')))
    report(f'C. Ratio to median of past 12 months, below < {lo_r}, surge > {hi_r}', L)
# D: detrended share of the medicine's citywide total, fixed training percentiles
L = []
for (f, s), v in ser.items():
    sh = {k: (a / medtot[(f, k)]) for k, a in v.items() if (a or 0) > 0 and medtot[(f, k)] > 0}
    tr = [x for k, x in sh.items() if part(k) == 'train']
    if len(tr) < 6: continue
    lo, hi = np.percentile(tr, 25), np.percentile(tr, 85)
    L += [(part(k), lab(x, lo, hi)) for k, x in sh.items()]
report("D. Station's share of the medicine's citywide total, fixed training percentiles", L)
# E: registered patients instead of allocation, fixed training percentiles, on supplied months
L = []
for key, v in reg.items():
    tr = [x for k, x in v.items() if part(k) == 'train' and (x or 0) > 0]
    if len(tr) < 6: continue
    lo, hi = np.percentile(tr, 25), np.percentile(tr, 85)
    L += [(part(k), lab(x, lo, hi)) for k, x in v.items() if (x or 0) > 0]
report('E. Registered patients, fixed training percentiles', L)
# trend facts
tot = collections.Counter(); rt = collections.Counter()
for (f, k, s), r in T.items(): tot[k] += num(r['allocation']) or 0; rt[k] += num(r['registered']) or 0
for k in ((2024,1),(2024,6),(2024,12),(2025,6),(2025,9),(2025,12)): print(k, 'alloc', tot[k], 'registered', rt[k])
# how often allocation repeats month to month
same = tot2 = 0
for v in ser.values():
    for i in range(1, len(months)):
        a, b = v.get(months[i-1]), v.get(months[i])
        if (a or 0) > 0 and (b or 0) > 0: tot2 += 1; same += a == b
print('consecutive supplied months with identical allocation', same, tot2, round(100*same/tot2, 1))
# persistence: previous-month label = this label under rule A and B12
