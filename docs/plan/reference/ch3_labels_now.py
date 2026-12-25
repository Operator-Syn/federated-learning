# Quick check written 2026-12-20 for the implementation plan. Run: python3 -I ch3_labels_now.py /path/to/data-check
# Uses data-check/scripts/count_rules.py tables. Reference figures only; the new pipeline must reproduce them, not be tuned to them.
import io, contextlib, runpy, collections, statistics, os, sys
os.chdir(sys.argv[1]); sys.argv=[sys.argv[0]]
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num=g['num']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=g['W'])
print('cells', len(T), 'blocks', len(T)/47)
months = sorted({k for (_, k, _) in T}); idx={k:i for i,k in enumerate(months)}
def part(k):
    if k < (2025,1): return 'hist'
    return 'train' if k <= (2025,8) else ('val' if k <= (2025,10) else 'test')
P=collections.defaultdict(dict); A=collections.defaultdict(dict)
blankP=0
for (f,k,s),r in T.items():
    p=num(r['registered']); P[(f,s)][k]=p; A[(f,s)][k]=num(r['allocation'])
    if p is None: blankP+=1
print('blank/non-numeric registered cells in window', blankP)
def lab(series, minhist, zero_current):
    out={}
    for key,v in series.items():
        for k,a in v.items():
            if a is None: continue
            if a==0 and zero_current=='exclude': continue
            i=idx[k]; past=[x for x in (v.get(m) for m in months[max(0,i-12):i]) if (x or 0)>0]
            if len(past)<minhist: continue
            M=statistics.median(past); r=a/M
            out[(key,k)]=2 if r>1.5 else (0 if r<0.7 else 1)
    return out
for name,ser,mh,zc in [('registered, min1, zero labelled (Ch3 literal)',P,1,'label'),('registered, min1, zero excluded',P,1,'exclude'),('registered, min6, zero excluded',P,6,'exclude'),('allocation, min6, zero excluded (Dec 17 rule)',A,6,'exclude')]:
    L=lab(ser,mh,zc); c=collections.Counter((part(k),y) for (key,k),y in L.items())
    print('\n'+name)
    for p in ('hist','train','val','test'):
        n=sum(c[(p,y)] for y in range(3))
        if n: print(f'  {p:5s} n={n:6d} below {100*c[(p,0)]/n:5.1f}% usual {100*c[(p,1)]/n:5.1f}% surge {100*c[(p,2)]/n:5.1f}%')
    tr=collections.Counter(key[1] for (key,k) in L if part(k)=='train')
    st=sorted({key[1] for key in ser}); v=sorted(tr[s] for s in st)
    print('  train rows per station min/median/max', v[0], statistics.median(v), v[-1], 'stations with 0 train rows', sum(1 for x in v if x==0))
