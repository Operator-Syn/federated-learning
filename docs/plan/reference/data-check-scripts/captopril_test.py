"""Is Captopril 25mg's second 2024 band a revision of 2024 or a mislabelled 2025?
Compares same-month agreement between the two bands with year-apart agreement
(2024 month m vs 2025 month m) in the other low-volume medicines, and checks the
December -> January join."""
import csv, sys, statistics, collections
cells = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'out/cells.csv')))
MON = ['January','February','March','April','May','June','July','August','September','October','November','December']
fix = {'Janaury': 'January', 'Otober': 'October'}
def mon(h): w = h.split()[0]; return MON.index(fix.get(w, w)) + 1
def num(v):
    try: return float(v)
    except: return None
tab = collections.defaultdict(dict)  # (file, band) -> {(m, station): row}
year = {}
for x in cells:
    tab[(x['file'], x['band'])][(mon(x['header']), x['station'])] = x
    year[(x['file'], x['band'])] = x['header'].split()[-1]
def agree(A, B, field, shift=0):
    eq = n = 0; gaps = []
    for (m, s), r in A.items():
        k = (m + shift, s)
        if k in B:
            a, b = num(r[field]), num(B[k][field])
            if a is None or b is None: continue
            n += 1; eq += a == b; gaps.append(abs(a - b))
    return eq, n, max(gaps) if gaps else None
A, B = tab[('Captorpil 25mg', '1')], tab[('Captorpil 25mg', '2')]
for fld in ('allocation', 'distributed', 'registered'):
    print('Captopril band1 vs band2 same month', fld, agree(A, B, fld))
print('Captopril within band1, month m vs m+1 allocation', agree(A, A, 'allocation', 1))
print('Captopril within band2, month m vs m+1 allocation', agree(B, B, 'allocation', 1))
# reference: year-apart agreement for low-volume medicines with correct headings
print('\nYear-apart agreement (2024 month m vs 2025 month m), allocation, files with both years labelled:')
rows = []
for f in sorted(set(k[0] for k in tab)):
    if f in ('Captorpil 25mg', 'Gliclazide 80mg', 'Amlodipine 10mg'): continue
    b24 = [k for k in tab if k[0] == f and year[k] == '2024']; b25 = [k for k in tab if k[0] == f and year[k] == '2025']
    if not b24 or not b25: continue
    T24, T25 = tab[b24[0]], tab[b25[0]]
    eq, n, mx = agree(T24, T25, 'allocation')
    eqr, nr, _ = agree(T24, T25, 'registered')
    vol = statistics.mean(num(r['allocation']) or 0 for r in T24.values()) * 47
    rows.append((vol, f, eq / n, eqr / nr))
for vol, f, a, r in sorted(rows):
    print(f'  {f:32s} mean monthly total {vol:7.0f}  alloc equal {a:.3f}  registered equal {r:.3f}')
