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
    """The effective (medicine -> band -> year) table."""
    table = {medicine: dict(bands) for medicine, bands in config.year_relabel.items()}
    table.setdefault(AMLODIPINE_10, {})[2] = config.amlodipine10_band2_year
    return table


def parse_header(header: str, misspellings: dict[str, str]) -> tuple[int, int]:
    """Read "<Month> <year>" (misspellings fixed) as (year, month)."""
    parts = header.split()
    if len(parts) != 2:
        raise RelabelError(f"header {header!r} is not '<Month> <year>'")
    word, year = parts
    word = misspellings.get(word, word)
    if word not in MONTHS or not year.isdigit():
        raise RelabelError(f"header {header!r} is not '<Month> <year>'")
    return int(year), MONTHS.index(word) + 1


def relabel(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Add ``header_year``, ``header_month``, ``year``, ``month``, ``period`` and flags."""
    out = frame.copy()
    headers = out["header"].astype("string").fillna("")
    parsed = {h: parse_header(h, config.month_misspellings) for h in headers.unique()}
    out["header_year"] = headers.map(lambda h: parsed[h][0]).astype("int64")
    out["header_month"] = headers.map(lambda h: parsed[h][1]).astype("int64")
    out["header_misspelled"] = [
        str(h).split()[0] in config.month_misspellings for h in headers.tolist()
    ]
    position_month = out["position"] + 1
    out["month_header_mismatch"] = (out["header_month"] != position_month).astype(bool)
    out["month"] = position_month if config.month_from_block_position else out["header_month"]
    out["month"] = out["month"].astype("int64")

    table = relabel_table(config)
    year = out["header_year"].copy()
    relabelled = pd.Series(False, index=out.index)
    for medicine, bands in table.items():
        for band, new_year in bands.items():
            mask = (out["medicine"] == medicine) & (out["band"] == band)
            year[mask] = new_year
            relabelled |= mask & (out["header_year"] != new_year)
    out["year"] = year.astype("int64")
    out["year_relabelled"] = relabelled.astype(bool)
    out["period"] = out["year"].map("{:04d}".format) + "-" + out["month"].map("{:02d}".format)
    return out
