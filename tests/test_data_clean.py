"""Cleaning, year relabels and the window (T-DATA-03 to T-DATA-06)."""

from __future__ import annotations

import pandas as pd
import pytest

from ambagai.config.schema import DataConfig
from ambagai.data.clean import clean, flag_artefacts, parse_field, station_ids
from ambagai.data.relabel import RelabelError, parse_header, relabel, relabel_table
from ambagai.data.window import DuplicateCellError, apply_window, months_between


def cells(**columns: list[object]) -> pd.DataFrame:
    """Build a small cells table in the shape ``ingest`` returns, for the cleaning tests.

    Every column gets a plain default (one January 2025 block of medicine ``Med``, raw values
    "1"); the keyword arguments replace whole columns. The row count comes from the first column
    given, or is 1 when none is given. Station names carry spaces on both sides so every test also
    goes through the trimming rule (plan 05 section 2).

    Args:
        **columns: Column name to list of values; all lists must have the same length.

    Returns:
        The cells table, one row per list entry.
    """
    n = len(next(iter(columns.values()))) if columns else 1
    base: dict[str, list[object]] = {
        "file": ["f.xlsx"] * n,
        "medicine": ["Med"] * n,
        "sheet": ["Sheet1"] * n,
        "band": [1] * n,
        "position": [0] * n,
        "row0": [0] * n,
        "col0": [0] * n,
        "header": ["January 2025"] * n,
        "med_label": ["Med"] * n,
        "station_raw": [f" Station {i:02d} " for i in range(n)],
        "allocation_raw": ["1"] * n,
        "distributed_raw": ["1"] * n,
        "registered_raw": ["1"] * n,
        "stock_balance_raw": [None] * n,
    }
    base.update(columns)
    return pd.DataFrame(base)


def test_blank_zero_and_text_stay_apart() -> None:
    """A zero, a blank, an empty string, a padded number and a text note parse to distinct flags.

    Plan 05 section 2 (Ch3 3.3): blank and zero are kept apart for every numeric field, because a
    blank is missing data and a zero is a real "none supplied" (T-DATA-03). Both None and "" count
    as blank; " 4 " parses to 4.0 after trimming.
    """
    parsed = parse_field(pd.Series(["0", None, "", " 4 ", "Out of Stock"]))
    assert parsed["is_zero"].tolist() == [True, False, False, False, False]
    assert parsed["is_blank"].tolist() == [False, True, True, False, False]
    assert parsed["is_text"].tolist() == [False, False, False, False, True]
    # the zero keeps its value 0.0; only the two blanks have no value
    assert parsed["value"].iloc[3] == 4.0 and parsed["value"].iloc[:3].isna().tolist() == [
        False,
        True,
        True,
    ]


def test_out_of_stock_and_refused_are_flagged_with_text_kept() -> None:
    """Out-of-stock and refused notes in distributed set their flags and keep the original text.

    Plan 05 section 2 (T-DATA-03): "Out of Stock" matches as a substring and "Refuse" or
    "Refused" as a whole value, both ignoring case. The text is kept in
    ``distributed_text``, and the numeric ``distributed`` value is missing for every text cell.
    """
    frame = clean(cells(distributed_raw=["OUT OF STOCK", "Refuse", "Refused", "2"]), DataConfig())
    assert frame["out_of_stock"].tolist() == [True, False, False, False]
    assert frame["refused"].tolist() == [False, True, True, False]
    assert frame["distributed_text"].iloc[0] == "OUT OF STOCK"
    assert frame["distributed"].isna().tolist() == [True, True, True, False]


def test_station_ids_are_sorted_trimmed_and_stable() -> None:
    """Station ids are given to trimmed, de-duplicated names in case-insensitive order.

    Plan 05 section 2 (T-DATA-03): names are trimmed and mapped to a stable ``station_id``. Here
    "  beta" and "beta" are one station, and "beta" sorts between "Alpha" and "Gamma" because
    the order ignores case. ``clean`` builds the same map when none is passed.
    """
    ids = station_ids(["  beta", "Alpha ", "beta", "Gamma"])
    assert ids["station"].tolist() == ["Alpha", "beta", "Gamma"]
    assert ids["station_id"].tolist() == ["BHS01", "BHS02", "BHS03"]
    frame = clean(cells(), DataConfig())
    assert frame["station"].iloc[0] == "Station 00" and frame["station_id"].iloc[0] == "BHS01"


def test_unknown_station_names_are_an_error() -> None:
    """A station name missing from the id map raises instead of getting a blank id.

    A silent blank id would drop or merge a station's rows later (plan 05 section 2, T-DATA-03).
    """
    ids = pd.DataFrame({"station_id": ["BHS01"], "station": ["Station 00"]})
    with pytest.raises(ValueError, match="no station_id"):
        clean(cells(station_raw=["Station 00", "Station 99"]), DataConfig(), ids)


@pytest.mark.parametrize(
    ("header", "expected"),
    [("January 2025", (2025, 1)), ("Janaury 2025", (2025, 1)), ("Otober 2024", (2024, 10))],
)
def test_headers_parse_with_the_misspelling_map(header: str, expected: tuple[int, int]) -> None:
    """Headers parse to (year, month), including the two misspellings in the partner files.

    Plan 05 section 3 lists "Janaury 2025" and "Otober 2024"; the default config's misspelling
    map must cover both (T-DATA-05).
    """
    assert parse_header(header, DataConfig().month_misspellings) == expected


@pytest.mark.parametrize("header", ["", "2025", "Smarch 2025", "May twenty"])
def test_unreadable_headers_raise(header: str) -> None:
    """Headers with no month, an unknown month word or no year raise ``RelabelError``.

    An unreadable header must stop the build rather than give a guessed year (T-DATA-05).
    """
    with pytest.raises(RelabelError):
        parse_header(header, {})


def test_relabel_table_includes_the_amlodipine_switch() -> None:
    """The relabel table holds the plan 05 section 3 rows, with Amlodipine 10mg band 2 from config.

    By default Amlodipine 10mg band 2 keeps its written 2026; switching
    ``amlodipine10_band2_year`` changes only that entry. Captorpil 25mg band 2 is always 2025
    (T-DATA-05).
    """
    assert relabel_table(DataConfig())["Amlodipine 10mg"] == {2: 2026}
    switched = DataConfig(amlodipine10_band2_year=2024)
    assert relabel_table(switched)["Amlodipine 10mg"] == {2: 2024}
    assert relabel_table(DataConfig())["Captorpil 25mg"] == {2: 2025}


def test_relabel_applies_the_band_year_and_position_month() -> None:
    """Periods take the relabelled band year and the month from block position, with flags set.

    Row by row (plan 05 sections 1 and 3, T-DATA-05):

    - Captorpil band 1, position 11, "December 2024": no relabel, so 2024-12.
    - Captorpil band 2, position 0, "January 2024": band 2 is relabelled to 2025, so 2025-01.
    - Other band 2, position 4, "June 2024": no relabel; position 4 is May, so 2024-05, and the
      header month (June) disagrees, which sets ``month_header_mismatch``.

    With ``month_from_block_position`` off, the third row takes its month from the header (June).
    """
    frame = cells(
        medicine=["Captorpil 25mg", "Captorpil 25mg", "Other"],
        band=[1, 2, 2],
        position=[11, 0, 4],
        header=["December 2024", "January 2024", "June 2024"],
    )
    out = relabel(clean(frame, DataConfig()), DataConfig())
    assert out["period"].tolist() == ["2024-12", "2025-01", "2024-05"]
    assert out["year_relabelled"].tolist() == [False, True, False]
    assert out["month_header_mismatch"].tolist() == [False, False, True]
    by_header = relabel(clean(frame, DataConfig()), DataConfig(month_from_block_position=False))
    assert by_header["period"].iloc[2] == "2024-06"


def test_metformin_may_2025_block_is_flagged() -> None:
    """Only the Metformin 500mg May 2025 block gets the distributed-copy artefact flag.

    Plan 05 section 2 (T-DATA-04): in that block distributed equals registered at about 40
    stations, a spreadsheet artefact. The next month must stay unflagged.
    """
    frame = pd.DataFrame(
        {"medicine": ["Metformin 500mg", "Metformin 500mg"], "period": ["2025-05", "2025-06"]}
    )
    assert flag_artefacts(frame, DataConfig())["artefact_distributed_copy"].tolist() == [
        True,
        False,
    ]


def test_window_keeps_both_ends_and_rejects_duplicates() -> None:
    """The window keeps January 2024 to December 2025 inclusive and rejects duplicate cells.

    T-DATA-06: the month just before (2023-12) and just after (2026-01) are dropped, both ends
    are kept, a repeated (station, medicine, month) raises ``DuplicateCellError``, and the window
    spans 12 + 12 = 24 months.
    """
    frame = pd.DataFrame(
        {
            "medicine": ["M"] * 4,
            "station_id": ["BHS01"] * 4,
            "period": ["2023-12", "2024-01", "2025-12", "2026-01"],
        }
    )
    assert apply_window(frame, ("2024-01", "2025-12"))["period"].tolist() == [
        "2024-01",
        "2025-12",
    ]
    with pytest.raises(DuplicateCellError):
        apply_window(pd.concat([frame, frame]), ("2024-01", "2025-12"))
    assert len(months_between("2024-01", "2025-12")) == 24
