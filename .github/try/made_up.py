"""Write two made-up workbooks, with made-up stations, into the folder given."""

import sys
from pathlib import Path

sys.path.insert(0, ".")
from tests.small_dataset import MEDICINES, made_up_cell
from tests.synthetic_workbooks import write_workbook

folder = Path(sys.argv[1])
folder.mkdir()
for medicine in MEDICINES:
    write_workbook(folder / f"{medicine}.xlsx", medicine, [2024, 2025], values=made_up_cell)
