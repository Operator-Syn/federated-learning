"""Apply the year relabel table and month misspelling map (plan chapter 05, stage 3).

Month: from the block's position in its band when ``data.month_from_block_position`` is true
(position 0 = January), otherwise from the header text. Either way the header month is parsed
with the misspelling map ("Janaury", "Otober") and every block whose header month disagrees with
its position is flagged, so a disagreement is visible in the cleaning log.

Year: from the header, unless the (medicine, band) pair is in the relabel table. The table is
``data.year_relabel`` plus the Amlodipine 10 mg second band, whose year is
``data.amlodipine10_band2_year`` (2026 as written, which falls outside the window).
``data/reference/year_rules.yaml`` records the same table with the reasons from Appendix A, and a
test keeps the two equal.
"""

from __future__ import annotations

import pandas as pd

from ambagai.config.schema import DataConfig

MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
AMLODIPINE_10 = "Amlodipine 10mg"


class RelabelError(ValueError):
    """A header could not be read as a month and year."""


def relabel_table(config: DataConfig) -> dict[str, dict[int, int]]:
    """Build the effective (medicine -> band -> year) relabel table.

    Args:
        config: the ``data`` config section.

    Returns:
        A fresh copy of ``data.year_relabel`` with the Amlodipine 10 mg band 2 entry set to
        ``data.amlodipine10_band2_year`` (plan 05 "Year relabel table").
    """
    table = {medicine: dict(bands) for medicine, bands in config.year_relabel.items()}
    table.setdefault(AMLODIPINE_10, {})[2] = config.amlodipine10_band2_year
    return table


def parse_header(header: str, misspellings: dict[str, str]) -> tuple[int, int]:
    """Read a "<Month> <year>" header as (year, month), with month misspellings fixed.

    Args:
        header: the block's header text, for example "Janaury 2025".
        misspellings: misspelled month word -> correct month name (``data.month_misspellings``).

    Returns:
        The year and the 1-based month number: "Janaury 2025" gives (2025, 1).

    Raises:
        RelabelError: when the header is not exactly two words, the first a month name (after the
            misspelling map) and the second all digits.
    """
    parts = header.split()
    if len(parts) != 2:
        raise RelabelError(f"header {header!r} is not '<Month> <year>'")
    word, year = parts
    word = misspellings.get(word, word)
    if word not in MONTHS or not year.isdigit():
        raise RelabelError(f"header {header!r} is not '<Month> <year>'")
    return int(year), MONTHS.index(word) + 1


def _add_header_fields(out: pd.DataFrame, config: DataConfig) -> None:
    """Add ``header_year``, ``header_month`` and ``header_misspelled`` to ``out`` (in place).

    Each distinct header is parsed once and the result mapped back to every row. A missing header
    reads as "" and so raises.

    Raises:
        RelabelError: when a header cannot be read (see :func:`parse_header`).
    """
    headers = out["header"].astype("string").fillna("")
    parsed = {h: parse_header(h, config.month_misspellings) for h in headers.unique()}
    out["header_year"] = headers.map(lambda h: parsed[h][0]).astype("int64")
    out["header_month"] = headers.map(lambda h: parsed[h][1]).astype("int64")
    # Every header parsed above, so each has a first word to look up.
    out["header_misspelled"] = [
        str(h).split()[0] in config.month_misspellings for h in headers.tolist()
    ]


def _add_month(out: pd.DataFrame, config: DataConfig) -> None:
    """Add ``month_header_mismatch`` and ``month`` to ``out`` (in place).

    The position month is the block's place in its band plus one (position 0 = January). It is
    the month used when ``data.month_from_block_position`` is true, otherwise the header month is.
    Either way a block whose header month differs from its position month is flagged.
    """
    position_month = out["position"] + 1
    out["month_header_mismatch"] = (out["header_month"] != position_month).astype(bool)
    out["month"] = position_month if config.month_from_block_position else out["header_month"]
    out["month"] = out["month"].astype("int64")


def _add_year(out: pd.DataFrame, config: DataConfig) -> None:
    """Add ``year`` and ``year_relabelled`` to ``out`` (in place).

    The year is the header year, replaced by the table year for every (medicine, band) pair in
    :func:`relabel_table`. ``year_relabelled`` is true only where that changed the year, so the
    Amlodipine 10 mg band kept at 2026 as written is not flagged.
    """
    year = out["header_year"].copy()
    relabelled = pd.Series(False, index=out.index)
    for medicine, bands in relabel_table(config).items():
        for band, new_year in bands.items():
            mask = (out["medicine"] == medicine) & (out["band"] == band)
            year[mask] = new_year
            relabelled |= mask & (out["header_year"] != new_year)
    out["year"] = year.astype("int64")
    out["year_relabelled"] = relabelled.astype(bool)


def _add_period(out: pd.DataFrame) -> None:
    """Add ``period`` as "YYYY-MM" text from ``year`` and ``month`` (in place).

    Both parts are zero-padded so the text sorts in time order: 2025 and 3 give "2025-03".
    """
    out["period"] = out["year"].map("{:04d}".format) + "-" + out["month"].map("{:02d}".format)


def relabel(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Add the header, month, year and period columns of plan 05 stage 3.

    Args:
        frame: the cleaned table (from :func:`ambagai.data.clean.clean`).
        config: the ``data`` config section.

    Returns:
        A copy of ``frame`` with, in this order: ``header_year``, ``header_month``,
        ``header_misspelled``, ``month_header_mismatch``, ``month``, ``year``,
        ``year_relabelled`` and ``period``.

    Raises:
        RelabelError: when a header cannot be read as "<Month> <year>".
    """
    out = frame.copy()
    _add_header_fields(out, config)
    _add_month(out, config)
    _add_year(out, config)
    _add_period(out)
    return out
