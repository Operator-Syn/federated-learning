"""Station-level continuity at a year join: compare December of one band with January of another.
Small gaps mean the second band plausibly follows the first in time."""
import csv, sys, statistics
cells = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'out/cells.csv')))
def get(f, b, m, field):
    return {x['station']: x[field] for x in cells if x['file'] == f and x['band'] == str(b) and x['header'].startswith(m)}
def num(v):
    try: return float(v)
    except: return None
def join(f, b_from, b_to, field):
    d = get(f, b_from, 'December', field); j = get(f, b_to, 'Jan', field)
    pairs = [(num(d[s]), num(j[s])) for s in d if num(d[s]) is not None and num(j[s]) is not None]
    same = sum(a == b for a, b in pairs)
    mad = statistics.mean(abs(a - b) for a, b in pairs)
    return f'{f} Dec(band{b_from})->Jan(band{b_to}) {field}: totals {sum(a for a,_ in pairs):.0f}->{sum(b for _,b in pairs):.0f}, equal {same}/{len(pairs)}, mean abs gap {mad:.2f}'
for f, bands in [('Captorpil 25mg', [(1, 2), (2, 1)]), ('Gliclazide 80mg', [(1, 2), (2, 1)]), ('Amlodipine 10mg', [(2, 1), (1, 2)])]:
    for a, b in bands:
        for field in ('allocation', 'registered'):
            print(join(f, a, b, field))
# reference: ordinary 2024 -> 2025 joins in other files
ref = []
for f in sorted(set(x['file'] for x in cells)):
    bands = {}
    for x in cells:
        if x['file'] == f: bands.setdefault(x['header'].split()[-1], x['band'])
    if '2024' in bands and '2025' in bands and f not in ('Captorpil 25mg', 'Gliclazide 80mg', 'Amlodipine 10mg'):
        print('  ref', join(f, bands['2024'], bands['2025'], 'allocation'))
