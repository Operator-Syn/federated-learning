"""Station tiers by share of station-medicine-months with zero allocation (window only),
split 16/15/16, under the Ch3 rule and the recommended rule. Imports the rule tables from count_rules."""
import sys, statistics, collections, io, contextlib, runpy
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
table, GLI, AML, CAP, W, num = g['table'], g['GLI'], g['AML'], g['CAP'], g['W'], g['num']
for name, kw in (('Ch3 rule', dict(relabel={**GLI, **AML}, merge_captopril=True, window=W)), ('Recommended rule', dict(relabel={**GLI, **AML, **CAP}, window=W))):
    T = table(**kw); z = collections.defaultdict(list)
    for (f, k, s), r in T.items(): z[s].append(num(r['allocation']) == 0)
    share = sorted((sum(v) / len(v), s) for s, v in z.items())
    tiers = [share[:16], share[16:31], share[31:]]
    pooled = []
    for t in tiers:
        st = {s for _, s in t}; v = [x for s in st for x in z[s]]
        pooled.append(1 - sum(v) / len(v))
    print(name, 'supplied share by tier (pooled):', [round(p, 3) for p in pooled], 'zero-share ranges:', [(round(t[0][0]*100,1), round(t[-1][0]*100,1)) for t in tiers])
