"""Agreement matrix for Captopril 25mg and Gliclazide 80mg: share of stations whose allocation in
band 1 month i equals band 2 month j. A revision of the same year peaks on the diagonal;
a following year matches band 1's last months best in band 2's first months."""
import csv, sys
cells = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'out/cells.csv')))
MON = ['January','February','March','April','May','June','July','August','September','October','November','December']
def mon(h): return MON.index(h.split()[0]) + 1
for f in ('Captorpil 25mg', 'Gliclazide 80mg'):
    T = {}
    for x in cells:
        if x['file'] == f: T[(x['band'], mon(x['header']), x['station'])] = x['allocation']
    st = sorted(set(k[2] for k in T))
    print(f, 'rows: band1 month i, cols: band2 month j, cell = stations equal (of 47)')
    print('      ' + ' '.join(f'{j:3d}' for j in range(1, 13)))
    for i in range(1, 13):
        print(f'b1 {i:2d} ' + ' '.join(f"{sum(T[('1',i,s)]==T[('2',j,s)] for s in st):3d}" for j in range(1, 13)))
