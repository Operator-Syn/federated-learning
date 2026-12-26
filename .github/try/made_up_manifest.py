"""Point the clone at the made-up workbooks: the medicine groups, and no list of partner files."""

import sys
from pathlib import Path

sys.path.insert(0, ".")
from tests.small_dataset import MEDICINES

lines = [f"{name},{name},Group {number}" for number, name in enumerate(MEDICINES, start=1)]
Path("data/raw/groups.csv").write_text("\n".join(["medicine,display_name,group", *lines, ""]))
Path("data/lrd-manifest.json").unlink()
