"""Regression against the plan's reference outputs on the partner workbooks (T-DATA-10, CP1).

Needs the 31 workbooks under ``data/raw/`` (git-ignored); skipped where they are absent, as in
CI. Builds into a temporary folder so the working copy's ``data/interim`` and ``data/processed``
are untouched.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

from ambagai.config.loader import load_config
from ambagai.data.checks import FAIL, PASS
from ambagai.data.pipeline import build

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
pytestmark = pytest.mark.skipif(
    len(list(RAW.rglob("*.xlsx"))) != 31 if RAW.is_dir() else True,
    reason="partner workbooks not in data/raw",
)

REFERENCE = ROOT / "docs" / "plan" / "reference" / "ch3_labels_now_output.txt"

# config overrides for each variant, keyed by its heading in the reference output
VARIANTS = {
    "registered, min6, zero excluded": [],
    "allocation, min6, zero excluded (Dec 17 rule)": ["labels.series=allocation"],
    "registered, min1, zero excluded": ["labels.min_positive_history=1"],
    "registered, min1, zero labelled (Ch3 literal)": [
        "labels.min_positive_history=1",
        "labels.zero_current=label",
    ],
}
SPLIT_LINE = re.compile(
    r"^\s+(hist|train|val|test)\s+n=\s*(\d+) below\s+([\d.]+)% usual\s+([\d.]+)% surge\s+([\d.]+)%"
)
STATION_LINE = re.compile(r"train rows per station min/median/max (\d+) ([\d.]+) (\d+)")


def reference_rows() -> dict[str, dict[str, object]]:
    """Parse the reference output: per variant, n and shares per split and n(s) spread."""
    rows: dict[str, dict[str, object]] = {}
    current: dict[str, object] | None = None
    for line in REFERENCE.read_text().splitlines():
        if line.strip() in VARIANTS:
            current = rows.setdefault(line.strip(), {})
        elif current is not None and (match := SPLIT_LINE.match(line)):
            split, n, *shares = match.groups()
            current[split] = (int(n), tuple(float(x) for x in shares))
        elif current is not None and (match := STATION_LINE.search(line)):
            current["n_train"] = (int(match[1]), float(match[2]), int(match[3]))
    return rows


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory):
    root = tmp_path_factory.mktemp("m1")
    overrides = [
        f"data.raw_dir={RAW}",
        f"data.medicine_groups_file={ROOT / 'data/reference/medicine_groups.csv'}",
    ]
    (root / "data").mkdir()
    (root / "data/lrd-manifest.json").write_text((ROOT / "data/lrd-manifest.json").read_text())
    return root, overrides


def test_the_reference_file_holds_all_four_variants() -> None:
    rows = reference_rows()
    assert set(rows) == set(VARIANTS)
    assert all({"hist", "train", "val", "test", "n_train"} <= set(row) for row in rows.values())


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_label_variants_reproduce_the_reference(built, variant: str) -> None:
    root, overrides = built
    expected = reference_rows()[variant]
    result = build(load_config(overrides=[*overrides, *VARIANTS[variant]]), root)
    assert not [c for c in result.log.checks if c.status == FAIL]
    names = {c.name: c for c in result.log.checks}
    assert names["window cells"].status == PASS and names["window cells"].found == 34263
    labelled = pd.read_parquet(root / "data/processed/labelled.parquet")
    lab = labelled[labelled["y"].notna()]
    for split, name in (("hist", "history"), ("train", "train"), ("val", "val"), ("test", "test")):
        n, shares = expected[split]  # type: ignore[misc]
        part = lab[lab["split"] == name]["y"]
        found = tuple(round(100 * float((part == code).mean()), 1) for code in range(3))
        assert (len(part), found) == (n, shares), (variant, split)
    assert names["training rows per station min/median/max"].found == expected["n_train"]


def test_default_build_passes_every_expected_count(built) -> None:
    root, overrides = built
    result = build(load_config(overrides=overrides), root)
    names = {c.name: c for c in result.log.checks}
    for name in (
        "raw blocks",
        "raw cells",
        "window blocks",
        "distributed Out of Stock",
        "registered positive",
        "low tier pooled supplied share",
        "stations with no below-usual month: 2025 / training months",
        "training rows per station min/median/max",
        "client datasets",
    ):
        assert names[name].status == PASS, (name, names[name])
    pooled = pd.read_parquet(root / "data/processed/clients/pooled_val.parquet")
    assert pooled["station_id"].nunique() == 47 and len(pooled) == 2058
    shares = names["train shares below/usual/surge (%)"]
    assert shares.found == (1.5, 84.8, 13.7)
