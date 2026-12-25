"""Floor simulation for Ch3: F3AST with no floor, the current floor on the smoothed rate (Eq 3.9),
and the proposed floor on the running share of rounds. Station shares and tiers come from the records."""
import io, contextlib, runpy, collections, os, sys, random, statistics, json
os.chdir('/mnt/project-files/data-check')
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scripts/demand_levels.py')
L, part, ser = g['L'], g['part'], g['ser']
n = collections.Counter(key[1] for (key, k) in L if part(k) == 'train')
stations = sorted({key[1] for key in ser})
ns = [n[s] for s in stations]; N = sum(ns); p = [x / N for x in ns]
# tiers 16/15/16 by share of station-medicine-months with zero allocation (same table as the labels)
zero = collections.defaultdict(list)
for (f, s), v in ser.items():
    for k, a in v.items(): zero[s].append(not (a or 0) > 0)
z = {s: sum(v) / len(v) for s, v in zero.items()}
order = sorted(stations, key=lambda s: z[s])
tier = {s: (0 if i < 16 else 1 if i < 31 else 2) for i, s in enumerate(order)}
S2 = [0.878, 0.791, 0.469]
avail = {'S0': [1.0] * 47, 'S2': [S2[tier[s]] for s in stations]}
print('N', N, 'min/median/max n_s', min(ns), statistics.median(ns), max(ns))

def run(mode, scen, K=10, rho=0.10, T=150, seed=0):
    rnd = random.Random(seed); beta = 1 / T
    r = [K / 47] * 47; m = [0] * 47; fl_slots = 0; over = 0; maxdef = 0
    traj = []  # min running share after each round
    for t in range(1, T + 1):
        V = [i for i in range(47) if rnd.random() < avail[scen][i]]
        if mode == 'none': F = []
        elif mode == 'smoothed': F = sorted([i for i in V if r[i] < rho - 1e-12], key=lambda i: r[i])
        else: F = sorted([i for i in V if m[i] < rho * t - 1e-9], key=lambda i: m[i] / t)
        if len(F) > K: over += 1
        F = F[:K]; fl_slots += len(F)
        rest = sorted([i for i in V if i not in F], key=lambda i: -(p[i] ** 2) / (r[i] ** 2))
        S = set(F + rest[:K - len(F)]) if len(V) > K else set(V)
        for i in range(47):
            r[i] = (1 - beta) * r[i] + beta * (1 if i in S else 0)
            m[i] += i in S
        traj.append(min(x / t for x in m)); maxdef = max(maxdef, max(rho * t - x for x in m))
    share = [x / T for x in m]
    # last round in which some station's running share was below rho
    last_below = max([t for t, v in enumerate(traj, 1) if v < rho - 1e-9] or [0])
    first_floor = None
    return dict(min_share=min(share), below=sum(s < rho - 1e-9 for s in share), fl=fl_slots / (K * T), last_below=last_below,
                share=share, r=r, over=over, maxdef=maxdef, enddef=max(rho*T - x for x in m))


import itertools
def summ(scen,K,rho,mode,seeds=200):
    R=[run(mode,scen,K=K,rho=rho,seed=sd) for sd in range(seeds)]
    ms=[x['min_share'] for x in R]; bl=[x['below'] for x in R]; lb=[x['last_below'] for x in R]
    return dict(scen=scen,K=K,rho=rho,mode=mode,min_mean=round(statistics.mean(ms),3),min_worst=round(min(ms),3),below_mean=round(statistics.mean(bl),2),below_max=max(bl),
      fl=round(100*statistics.mean(x['fl'] for x in R),1),last_below_med=statistics.median(lb),last_below_max=max(lb),over=max(x['over'] for x in R),
      maxdef=round(max(x['maxdef'] for x in R),2), enddef_max=round(max(x['enddef'] for x in R),2))
rows=[]
for scen in ('S0','S2'):
    for rho in (0.05,0.10):
        for mode in ('none','smoothed','running'):
            rows.append(summ(scen,10,rho,mode))
for K in (5,10,15):
    for rho in (0.05,0.10,0.15,0.20):
        if rho > K/47: continue
        rows.append(summ('S2',K,rho,'running')); rows.append(summ('S2',K,rho,'smoothed'))
for r_ in rows: print(r_)
json.dump(rows,open('/home/user/sim/rows.json','w'))
# which stations are never picked with no floor, S0 K=10
R=run('none','S0',K=10,rho=0.10,seed=0)
zeros=[ns[i] for i in range(47) if R['share'][i]==0]; print('never picked, n_s:',sorted(zeros))
lowp=sorted(ns)[:12]; print('12 smallest n_s', lowp)
# smoothed: round when never-picked station's rate falls below rho
import math
for rho in (0.05,0.10): print('rounds for start 10/47 to decay below',rho, math.log((10/47)/rho)*150)
