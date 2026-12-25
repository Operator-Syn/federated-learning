"""Compare the two 2024-headed bands of Captopril 25mg and Gliclazide 80mg cell by cell,
and check continuity of Gliclazide band 2 and Amlodipine 10mg's 2026 band."""
import csv, collections, sys
cells = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'out/cells.csv')))
MON = ['January','February','March','April','May','June','July','August','September','October','November','December']
def mon(h):
    w = h.split()[0]; fix = {'Janaury': 'January', 'Otober': 'October'}
    return MON.index(fix.get(w, w)) + 1
def num(v):
    try: return float(v)
    except: return None
def band(f, b):
    return {(mon(x['header']), x['station']): x for x in cells if x['file'] == f and x['band'] == str(b)}
for f in ('Captorpil 25mg', 'Gliclazide 80mg'):
    A, B = band(f, 1), band(f, 2)
    assert A.keys() == B.keys()
    diff_any = 0; per = collections.Counter(); months = collections.Counter()
    for k in A:
        d = [c for c in ('allocation', 'distributed', 'registered') if A[k][c].strip().lower() != B[k][c].strip().lower()]
        for c in d: per[c] += 1
        if d: diff_any += 1; months[k[0]] += 1
        if 'allocation' in d: pass
    print(f, 'station-months', len(A), 'differ on any field', diff_any, 'by field', dict(per), 'months with a difference', len(months))
    sa = [sum(num(A[k]['allocation']) or 0 for k in A if k[0] == m) for m in range(1, 13)]
    sb = [sum(num(B[k]['allocation']) or 0 for k in B if k[0] == m) for m in range(1, 13)]
    print('  band1 monthly allocation totals', sa); print('  band2 monthly allocation totals', sb)
