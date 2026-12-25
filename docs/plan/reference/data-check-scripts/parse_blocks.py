"""Parse the 31 source (V2) workbooks into one row per station-month block cell.
Layout: year bands of 12 month blocks, 9 columns per block.
Block header row: month-year text in the block's first column; next row: medicine name;
next row: 'Name of BHS' column labels; then one row per station until a blank name.
Output: blocks.csv (one row per block) and cells.csv (one row per station row)."""
import openpyxl, glob, os, csv, sys
raw = sys.argv[1] if len(sys.argv) > 1 else 'raw'
outdir = sys.argv[2] if len(sys.argv) > 2 else 'out'
os.makedirs(outdir, exist_ok=True)
blocks, cells = [], []
for p in sorted(glob.glob(os.path.join(raw, '*.xlsx'))):
    fname = os.path.basename(p)[:-5]
    wb = openpyxl.load_workbook(p, data_only=True)
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        band = 0
        for i in range(len(rows) - 2):
            for j in range(0, ws.max_column, 9):
                lab = rows[i + 2][j] if j < len(rows[i + 2]) else None
                if not (isinstance(lab, str) and lab.strip().lower().startswith('name of bhs')):
                    continue
                hdr = rows[i][j]
                med = rows[i + 1][j]
                if j == 0: band += 1
                k = i + 3; n = 0
                while k < len(rows) and rows[k][j] not in (None, ''):
                    r = rows[k]
                    cells.append(dict(file=fname, band=band, row0=i, col0=j, header=str(hdr).strip(), med_label=med,
                                      station=str(r[j]).strip(), allocation=r[j + 2], distributed=r[j + 4], registered=r[j + 6]))
                    n += 1; k += 1
                blocks.append(dict(file=fname, sheet=ws.title, band=band, row0=i, col0=j, header=str(hdr).strip(), med_label=med, n_rows=n))
with open(os.path.join(outdir, 'blocks.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(blocks[0])); w.writeheader(); w.writerows(blocks)
with open(os.path.join(outdir, 'cells.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(cells[0])); w.writeheader(); w.writerows(cells)
print(len(blocks), 'blocks', len(cells), 'station rows')
