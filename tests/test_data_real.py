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
# one split line under a variant heading, for example
#   "  train n=  8009 below   1.5% usual  84.8% surge  13.7%"
# groups: split, n, below %, usual %, surge %
SPLIT_LINE = re.compile(
    r"^\s+(hist|train|val|test)\s+n=\s*(\d+) below\s+([\d.]+)% usual\s+([\d.]+)% surge\s+([\d.]+)%"
)
# the n(s) line under a variant heading, for example
#   "  train rows per station min/median/max 18 191 231 stations with 0 train rows 0"
# groups: min, median, max
STATION_LINE = re.compile(r"train rows per station min/median/max (\d+) ([\d.]+) (\d+)")
# split name in the reference output -> split name in the labelled table
SPLIT_NAMES = (("hist", "history"), ("train", "train"), ("val", "val"), ("test", "test"))

Built = tuple[Path, list[str]]


def reference_rows() -> dict[str, dict[str, object]]:
    """Parse the reference output: per variant, n and shares per split and n(s) spread.

    The file is read line by line. A line that is exactly one of the ``VARIANTS`` headings
    starts that variant's section; the split and station lines after it belong to it until the
    next heading. Lines before the first heading (the overall cell counts) are ignored.

    Returns:
        For each variant heading, a dict with one entry per split (``hist``, ``train``, ``val``,
        ``test``) holding ``(n, (below %, usual %, surge %))``, and ``n_train`` holding the
        ``(min, median, max)`` training rows per station.
    """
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


def _class_shares(y: pd.Series) -> tuple[float, ...]:
    """Give the below, usual and surge shares of a label column, in percent to one decimal.

    The labels are coded 0 (below), 1 (usual) and 2 (surge), and each share is::

        share(k) = 100 x (rows with y = k) / (all rows)

    so 15 below-usual rows out of 1,000 give 100 x 15 / 1000 = 1.5, which is how the reference
    output prints it.

    Args:
        y: The labels of one split, with no missing values.

    Returns:
        The three shares, rounded to one decimal place.
    """
    return tuple(round(100 * float((y == code).mean()), 1) for code in range(3))


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Built:
    """Set up one temporary project root, shared by every test in this module.

    The overrides point at the real workbooks and the committed medicine groups. The committed
    ``data/lrd-manifest.json`` is copied in so the workbook hash check runs instead of being
    skipped. Sharing the root lets later builds skip the stages an earlier build already wrote.

    Args:
        tmp_path_factory: pytest's factory for module-scoped temporary folders.

    Returns:
        The project root and the config overrides for :func:`build`.
    """
    root = tmp_path_factory.mktemp("m1")
    overrides = [
        f"data.raw_dir={RAW}",
        f"data.medicine_groups_file={ROOT / 'data/reference/medicine_groups.csv'}",
    ]
    (root / "data").mkdir()
    (root / "data/lrd-manifest.json").write_text((ROOT / "data/lrd-manifest.json").read_text())
    return root, overrides


def test_the_reference_file_holds_all_four_variants() -> None:
    """The parser finds all four variants, each with every split and the n(s) line (T-DATA-10).

    Guards the regression test below: if the reference file's layout changed and the parser
    missed a section, the variant test would fail with a confusing KeyError instead.
    """
    rows = reference_rows()
    assert set(rows) == set(VARIANTS)
    assert all({"hist", "train", "val", "test", "n_train"} <= set(row) for row in rows.values())


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_label_variants_reproduce_the_reference(built: Built, variant: str) -> None:
    """Each label variant reproduces its reference row exactly (T-DATA-10, CP1).

    CP1 asks that the default variant gives train 8,009, val 2,058 and test 2,066 and the
    allocation variant gives 8,013 / 2,094 / 2,068. For every variant and split the labelled
    count and the three class shares must equal the reference, and so must the n(s)
    min/median/max. The build itself must pass every check and see the 34,263 window cells.
    """
    root, overrides = built
    expected = reference_rows()[variant]
    result = build(load_config(overrides=[*overrides, *VARIANTS[variant]]), root)
    assert not [c for c in result.log.checks if c.status == FAIL]
    names = {c.name: c for c in result.log.checks}
    assert names["window cells"].status == PASS and names["window cells"].found == 34263
    labelled = pd.read_parquet(root / "data/processed/labelled.parquet")
    lab = labelled[labelled["y"].notna()]  # labelled targets only; excluded months have no y
    for split, name in SPLIT_NAMES:
        n, shares = expected[split]  # type: ignore[misc]
        part = lab[lab["split"] == name]["y"]
        found = _class_shares(part)
        assert (len(part), found) == (n, shares), (variant, split)
    assert names["training rows per station min/median/max"].found == expected["n_train"]


def test_default_build_passes_every_expected_count(built: Built) -> None:
    """The default build passes every expected count in plan 05 (T-DATA-07, CP1).

    Names the plan 05 count checks one by one, so a check that silently went missing from the
    log fails here with a KeyError. Also checks the CP1 items that pooled validation keeps
    ``station_id`` for all 47 stations with 2,058 rows, and that the training class shares are
    1.5 / 84.8 / 13.7 percent as in the reference output.
    """
    root, overrides = built
    result = build(load_config(overrides=overrides), root)
    names = {c.name: c for c in result.log.checks}
    for name in (
        "raw blocks",
        "raw cells",
        "window blocks",
        "distributed Out of Stock",
        "registered positive",
        *(f"{tier} tier stations and range (%)" for tier in ("high", "medium", "low")),
        *(f"{tier} tier pooled supplied share" for tier in ("high", "medium", "low")),
        "stations with no below-usual month: 2025 / training months",
        "training rows per station min/median/max",
        "client datasets",
    ):
        assert names[name].status == PASS, (name, names[name])
    pooled = pd.read_parquet(root / "data/processed/clients/pooled_val.parquet")
    assert pooled["station_id"].nunique() == 47 and len(pooled) == 2058
    shares = names["train shares below/usual/surge (%)"]
    assert shares.found == (1.5, 84.8, 13.7)
