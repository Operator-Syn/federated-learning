import io, contextlib, runpy, collections
import numpy as np
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/count_rules.py')
num=g['num']; W=g['W']
T = g['table'](relabel={**g['GLI'], **g['CAP']}, window=W)
print('stats', g['stats'](T))
blocks=collections.Counter(k[0] for k in T)
print('blocks per file (non 24):', {f:n//47 for f,n in blocks.items() if n//47!=24})
# tiers
z=collections.defaultdict(list)
for (f,k,s),r in T.items(): z[s].append(num(r['allocation'])==0)
share=sorted((sum(v)/len(v),s) for s,v in z.items())
tiers=[share[:16],share[16:31],share[31:]]
for t in tiers:
    st={s for _,s in t}; v=[x for s in st for x in z[s]]
    # pooled supplied share, and mean of station supplied shares
    print('tier pooled', round(1-sum(v)/len(v),3), 'mean of stations', round(np.mean([1-sum(z[s])/len(z[s]) for s in st]),3), 'range', round(t[0][0]*100,1), round(t[-1][0]*100,1), len(t))
# monthly totals
tot=collections.Counter()
for (f,k,s),r in T.items(): tot[k]+= (num(r['allocation']) or 0)
ks=sorted(tot); print('monthly total first', ks[0], tot[ks[0]], 'last', ks[-1], tot[ks[-1]], 'min', min(tot.values()), 'max', max(tot.values()))
def part(k): return 'train' if k<=(2025,6) else ('val' if k<=(2025,9) else 'test')
series=collections.defaultdict(dict)
for (f,k,s),r in T.items(): series[(f,s)][k]=num(r['allocation'])
never=sum(1 for v in series.values() if not any((a or 0)>0 for k,a in v.items() if part(k)=='train'))
print('pairs',len(series),'never in train',never)
for m in (4,6,12):
    print('min',m,sum(1 for v in series.values() if sum(1 for k,a in v.items() if part(k)=='train' and (a or 0)>0)>=m))
cnt=collections.Counter(); atp=[]; per_station_test_surge=collections.Counter(); st_test=collections.Counter()
for (f,s),v in series.items():
    tr=[a for k,a in v.items() if part(k)=='train' and (a or 0)>0]
    if len(tr)<6: continue
    lo,hi=np.percentile(tr,25),np.percentile(tr,85)
    atp.append(sum(1 for a in tr if a==hi)/len(tr))
    for k,a in v.items():
        if not (a or 0)>0: continue
        lab='surge' if a>hi else ('below' if a<lo else 'usual')
        cnt[(part(k),lab)]+=1
        if part(k)=='test': st_test[s]+=1; per_station_test_surge[s]+= lab=='surge'
for p in ('train','val','test'):
    n=sum(cnt[(p,l)] for l in ('surge','below','usual'))
    print(p,n,{l:round(100*cnt[(p,l)]/n,1) for l in ('surge','below','usual')})
print('share of train months exactly at P85 (mean over pairs)', round(np.mean(atp),3))
print('test target months per station: min', min(st_test.values()), 'max', max(st_test.values()), 'stations w/ 0 test surge', sum(1 for s in st_test if per_station_test_surge[s]==0), 'stations without test targets', 47-len(st_test))
# aspirin last month
print('aspirin months', sorted({k for (f,k,s) in T if f.startswith('Aspirin')})[-1], 'amlo10', sorted({k for (f,k,s) in T if f=='Amlodipine 10mg'})[:1])
# gliclazide jan 2025 vs dec 2024 totals
for f in ('Gliclazide 80mg','Captorpil 25mg'):
    a=sum(num(r['allocation']) or 0 for (ff,k,s),r in T.items() if ff==f and k==(2024,12)); b=sum(num(r['allocation']) or 0 for (ff,k,s),r in T.items() if ff==f and k==(2025,1))
    print(f,'dec24',a,'jan25',b)
