"""Reproducible cell counts for the 31 source (V2) workbooks.
A cell = one station x one medicine x one month block; every block lists all 47 stations,
so a block always contributes 47 cells, whether its values are numbers, zeros, text or blank.
Month is read from the header text with the two misspellings fixed ('Janaury', 'Otober');
year is read from the header unless a band is relabelled below."""
import csv, sys, collections
cells = list(csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else 'out/cells.csv')))
MON = ['January','February','March','April','May','June','July','August','September','October','November','December']
FIX = {'Janaury': 'January', 'Otober': 'October'}
def num(v):
    try: return float(v)
    except: return None
def ym(x, relabel, strict=False):
    w, y = x['header'].split()
    if strict and w not in MON: return None
    return int(relabel.get((x['file'], x['band']), y)), MON.index(FIX.get(w, w)) + 1
def table(relabel, merge_captopril=False, strict=False, window=None):
    out = {}
    for x in cells:
        k = ym(x, relabel, strict)
        if k is None: continue
        if window and not (window[0] <= k <= window[1]): continue
        key = (x['file'], k, x['station'])
        if key in out and merge_captopril and x['file'] == 'Captorpil 25mg':
            prev = out[key]; new = dict(x)
            for f in ('allocation', 'distributed', 'registered'):
                if new[f] in ('', None): new[f] = prev[f]
            out[key] = new; continue
        assert key not in out, key
        out[key] = x
    return out
def stats(T):
    alloc = [num(r['allocation']) for r in T.values()]
    both = [(num(r['allocation']), num(r['distributed'])) for r in T.values() if num(r['allocation']) is not None and num(r['distributed']) is not None]
    oos = sum(1 for r in T.values() if 'stock' in r['distributed'].lower())
    zero = [r for r in T.values() if num(r['allocation']) == 0]
    regz = sum(1 for r in zero if num(r['registered']) == 0)
    return dict(cells=len(T), blocks=len(T) / 47, alloc_numeric=sum(a is not None for a in alloc), alloc_positive=sum((a or 0) > 0 for a in alloc),
                pct_positive=round(100 * sum((a or 0) > 0 for a in alloc) / len(T), 2),
                dist_eq_alloc=f"{sum(a == d for a, d in both)}/{len(both)} ({100*sum(a == d for a, d in both)/len(both):.2f}%)",
                out_of_stock=oos, registered_zero_when_unsupplied=f'{regz}/{len(zero)}')
W = ((2024, 1), (2025, 12))
GLI = {('Gliclazide 80mg', '2'): '2025'}
AML = {('Amlodipine 10mg', '2'): '2024'}
CAP = {('Captorpil 25mg', '2'): '2025'}
print('Raw station rows by header year:', collections.Counter(x['header'].split()[-1] for x in cells), 'total', len(cells))
print('Misspelled headers:', sorted(set((x['file'], x['header']) for x in cells if x['header'].split()[0] in FIX)))
runs = [
 ('Appendix A basis: all years, Captopril merged, Gliclazide band 2 as 2025, headers as written, strict month names', dict(relabel=GLI, merge_captopril=True, strict=True)),
 ('Reviewer step: Appendix A basis, window 2024-2025, Amlodipine 10 band relabelled 2024', dict(relabel={**GLI, **AML}, merge_captopril=True, strict=True, window=W)),
 ('Ch3 rule as written: window, Captopril merged, Gliclazide->2025, Amlodipine 10->2024, misspellings fixed', dict(relabel={**GLI, **AML}, merge_captopril=True, window=W)),
 ('Recommended rule: as Ch3 but Captopril band 2 -> 2025 (no merge)', dict(relabel={**GLI, **AML, **CAP}, window=W)),
]
res = {}
for name, kw in runs:
    s = stats(table(**kw)); res[name] = s
    print('\n' + name); print('  ', s)
T = table(relabel=GLI, merge_captopril=True, strict=True)
print('\nAppendix A basis cells dated 2026:', sum(1 for k in T if k[1][0] == 2026))

# Reproduce Appendix A and the reviewer exactly: a fuzzy date parser (dateutil, fuzzy=True) reads
# 'Janaury 2025' as January 2025 by luck but 'Otober 2024' as January 2024, which then collides with
# the real January 2024 block and is dropped. So only Simvastatin 40mg October 2024 is lost.
def table_drop(drop, **kw):
    T = table(**kw)
    return {k: v for k, v in T.items() if not (v['file'] == drop[0] and v['header'] == drop[1])}
for name, drop in (('drop Simvastatin 40mg Otober 2024', ('Simvastatin 40mg', 'Otober 2024')), ('drop Losartan 100mg Janaury 2025', ('Losartan 100mg', 'Janaury 2025'))):
    A = table_drop(drop, relabel=GLI, merge_captopril=True)
    R = table_drop(drop, relabel={**GLI, **AML}, merge_captopril=True, window=W)
    print(f'\nAppendix A basis, {name}:', stats(A), '| 2026 cells', sum(1 for k in A if k[1][0] == 2026))
    print(f'Reviewer window, {name}:', stats(R))
print('\nAppendix A text says: 34,780 cells; 2,305 out of stock; allocation positive 72.4%; registered zero in 9,515 of 9,550 unsupplied cells.')
