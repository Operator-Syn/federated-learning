import io, contextlib, runpy, collections, statistics
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num = g['num']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=g['W'])
months = sorted({k for (_, k, _) in T}); idx = {k: i for i, k in enumerate(months)}
def part(k): return 'train' if k <= (2025, 6) else ('val' if k <= (2025, 9) else 'test')
ser = collections.defaultdict(dict)
for (f, k, s), r in T.items(): ser[(f, s)][k] = num(r['allocation'])
for hi_r, lo_r in ((1.5, 0.67), (1.33, 0.75)):
    surges = []; below = []
    for (f, s), v in ser.items():
        for k, a in v.items():
            if not (a or 0) > 0: continue
            i = idx[k]; past = [x for x in (v.get(m) for m in months[max(0, i-12):i]) if (x or 0) > 0]
            if len(past) < 6: continue
            med = statistics.median(past); r = a / med
            if r > hi_r: surges.append((f, s, k, med))
            if r < lo_r: below.append((f, s, k, med))
    # persistence: next supplied month still above threshold vs old median
    stay = back = nxt_none = 0
    for f, s, k, med in surges:
        i = idx[k]
        if i + 1 >= len(months): nxt_none += 1; continue
        b = ser[(f, s)].get(months[i + 1])
        if not (b or 0) > 0: nxt_none += 1
        elif b / med > hi_r: stay += 1
        else: back += 1
    # synchronisation: share of the medicine's eligible stations that surged the same month
    by_fk = collections.Counter((f, k) for f, s, k, _ in surges)
    sync = [by_fk[(f, k)] for f, s, k, _ in surges]
    print(f'ratio rule surge>{hi_r}: surges {len(surges)}, below {len(below)}; next month still high {stay}, back to usual {back}, next unsupplied/none {nxt_none}')
    print('   surges sharing their medicine-month with >=10 other stations:', sum(1 for x in sync if x >= 11), 'of', len(sync), '; median stations surging together', statistics.median(sync))
    print('   pairs with >=1 surge', len({(f, s) for f, s, k, _ in surges}), 'stations with >=1 surge', len({s for f, s, k, _ in surges}))
# rule A test surges: how many are just the pair at a new higher level that persisted
