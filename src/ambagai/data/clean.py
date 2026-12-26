"""Normalise cell values: refused, out-of-stock, blank versus zero (plan chapter 05, stage 2).

Every numeric field keeps three states apart: a number (zero included), a blank cell and a text
cell. Blank is never read as zero (Ch3 3.3). The distributed cell can hold "Out of Stock" or
"Refused"; both are flagged and the original text is kept.

Station names are trimmed and mapped to a stable ``station_id``. The plan puts that map in a
committed ``data/reference/station_ids.csv``; the repository rule in ``AGENTS.md`` keeps station
names out of commits, so the map is built from the workbooks at ``data build`` time and written
to the git-ignored ``data/interim/station_ids.csv`` instead (see ``docs/decisions.md``). Ids are
``BHS01`` to ``BHS47`` in case-insensitive alphabetical order of the trimmed names, so they do
not depend on the order in which a workbook lists its stations.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ambagai.config.schema import DataConfig

NUMERIC_FIELDS = ("allocation", "distributed", "registered", "stock_balance")

# (medicine, period) of the two spreadsheet artefacts that plan 05 "Cleaning rules" names.
METFORMIN_ARTEFACT = ("Metformin 500mg", "2025-05")
TELMISARTAN_ARTEFACT = ("Telmisartan 40mg", "2025-10")


def parse_field(raw: pd.Series) -> pd.DataFrame:
    """Split one raw text column into value, blank, text and zero indicators.

    A cell is blank when it is missing or only spaces, text when it is not blank but does not read
    as a number, and zero when it reads as the number 0. Blank and zero stay apart (Ch3 3.3).

    Args:
        raw: one ``*_raw`` column of the cell table.

    Returns:
        A frame on ``raw``'s index with ``value`` (float64, NaN unless numeric) and the boolean
        columns ``is_blank``, ``is_text`` and ``is_zero``.
    """
    text = raw.astype("string").str.strip()
    blank = raw.isna() | (text == "")
    # Parse only non-blank cells; text that is not a number becomes NaN through errors="coerce".
    value = pd.to_numeric(text.where(~blank), errors="coerce").astype("float64")
    numeric = value.notna()
    return pd.DataFrame(
        {
            "value": value,
            "is_blank": blank.fillna(True).astype(bool),
            "is_text": (~blank.fillna(True) & ~numeric).astype(bool),
            "is_zero": (value == 0).fillna(False).astype(bool),
        },
        index=raw.index,
    )


def station_ids(names: Iterable[str]) -> pd.DataFrame:
    """Give the trimmed station names stable ids ``BHS01``, ``BHS02``, ... in alphabetical order.

    Names are sorted case-insensitively (ties broken by the exact text), so the ids do not depend
    on the order in which a workbook lists its stations. The number is zero-padded to at least two
    digits: 47 stations give ``BHS01`` to ``BHS47``.

    Args:
        names: station names, repeats and surrounding spaces allowed.

    Returns:
        A frame with columns ``station_id`` and ``station``, one row per distinct trimmed name.
    """
    unique = sorted({name.strip() for name in names}, key=lambda name: (name.casefold(), name))
    width = max(2, len(str(len(unique))))
    return pd.DataFrame(
        {
            "station_id": [f"BHS{i + 1:0{width}d}" for i in range(len(unique))],
            "station": unique,
        }
    )


def _add_station_ids(frame: pd.DataFrame, ids: pd.DataFrame | None) -> None:
    """Add the trimmed ``station`` name and its ``station_id`` to ``frame`` (in place).

    Args:
        frame: the cell table copy being cleaned; needs ``station_raw``.
        ids: station id map from :func:`station_ids`; built from ``frame`` when None.

    Raises:
        ValueError: when a station name has no id in ``ids``.
    """
    frame["station"] = frame["station_raw"].astype("string").str.strip()
    if ids is None:
        ids = station_ids(frame["station"].dropna())
    mapping = dict(zip(ids["station"], ids["station_id"], strict=True))
    frame["station_id"] = frame["station"].map(mapping)
    if frame["station_id"].isna().any():
        missing = sorted(frame.loc[frame["station_id"].isna(), "station"].dropna().unique())
        raise ValueError(f"{len(missing)} station names have no station_id")


def _add_numeric_fields(frame: pd.DataFrame) -> None:
    """Add the typed value and its blank, text and zero flags for every numeric field (in place).

    For each field in ``NUMERIC_FIELDS`` the columns come in the order ``<field>``,
    ``is_blank_<field>``, ``is_text_<field>``, ``is_zero_<field>``.
    """
    for field in NUMERIC_FIELDS:
        parsed = parse_field(frame[f"{field}_raw"])
        frame[field] = parsed["value"]
        frame[f"is_blank_{field}"] = parsed["is_blank"]
        frame[f"is_text_{field}"] = parsed["is_text"]
        frame[f"is_zero_{field}"] = parsed["is_zero"]


def _add_distributed_flags(frame: pd.DataFrame, config: DataConfig) -> None:
    """Add ``distributed_text``, ``out_of_stock`` and ``refused`` to ``frame`` (in place).

    Needs ``is_text_distributed`` from :func:`_add_numeric_fields`. Only text cells keep their
    trimmed text; numbers and blanks get a missing value. ``out_of_stock`` is a case-insensitive
    substring match of ``config.out_of_stock_match``; ``refused`` is a case-insensitive exact match
    against ``config.refused_values`` (plan 05 "Cleaning rules").
    """
    dist_text = frame["distributed_raw"].astype("string").str.strip()
    dist_text = dist_text.where(frame["is_text_distributed"])
    frame["distributed_text"] = dist_text
    match = config.out_of_stock_match.casefold()
    out_of_stock = dist_text.str.casefold().str.contains(match, regex=False).fillna(False)
    refused = {value.casefold() for value in config.refused_values}
    frame["out_of_stock"] = out_of_stock.astype(bool)
    frame["refused"] = dist_text.str.casefold().isin(refused).fillna(False).astype(bool)


def clean(cells: pd.DataFrame, config: DataConfig, ids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Type the cell table and add the flags of plan 05 "Cleaning rules".

    Args:
        cells: output of :func:`ambagai.data.ingest.ingest`.
        config: the ``data`` config section.
        ids: station id map; built from ``cells`` when omitted.

    Returns:
        A copy of ``cells`` with, in this order: ``station`` and ``station_id``; the typed value
        and flags of each numeric field; ``distributed_text``, ``out_of_stock`` and ``refused``.

    Raises:
        ValueError: when a station name has no id in ``ids``.
    """
    frame = cells.copy()
    _add_station_ids(frame, ids)
    _add_numeric_fields(frame)
    _add_distributed_flags(frame, config)
    return frame


def _block_mask(frame: pd.DataFrame, block: tuple[str, str]) -> pd.Series:
    """Return a boolean mask of the rows of one (medicine, period) block."""
    medicine, period = block
    return (frame["medicine"] == medicine) & (frame["period"] == period)


def flag_artefacts(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Flag the spreadsheet artefacts named in plan 05 (needs ``period`` from relabelling).

    ``artefact_distributed_copy``: the Metformin 500 mg May 2025 block, where distributed repeats
    registered at about 40 stations. Distributed is not used for labels or features, so the flag
    only documents it. ``data.flag_metformin_2025_05_distributed = false`` turns it off.

    ``artefact_registered_blank``: the Telmisartan 40 mg October 2025 block, whose registered
    counts are blank. Blank stays missing, never zero; every other blank registered cell is marked
    by ``is_blank_registered`` and listed in the cleaning log.

    Args:
        frame: the relabelled table (from :func:`ambagai.data.relabel.relabel`).
        config: the ``data`` config section.

    Returns:
        A copy of ``frame`` with the two boolean artefact columns added.
    """
    out = frame.copy()
    metformin = _block_mask(out, METFORMIN_ARTEFACT)
    out["artefact_distributed_copy"] = metformin & bool(config.flag_metformin_2025_05_distributed)
    out["artefact_registered_blank"] = _block_mask(out, TELMISARTAN_ARTEFACT)
    return out


def distributed_equals_registered(frame: pd.DataFrame) -> pd.DataFrame:
    """List blocks where a positive registered count is repeated as distributed, most first.

    Used to find artefacts like the Metformin May 2025 block. A row counts when both values are
    numeric, registered is above zero and the two are equal (``np.isclose``). A block is listed
    only when more than one of its stations matches, since one equal pair can happen by chance.

    Args:
        frame: a cleaned table with ``period`` (after relabelling).

    Returns:
        Columns ``medicine``, ``period`` and ``stations`` (matching rows), sorted by ``stations``
        from most to fewest.
    """
    both = frame["distributed"].notna() & frame["registered"].notna()
    # The fill values -1 and -2 differ, so a missing pair never counts as equal.
    same = (
        both
        & (frame["registered"] > 0)
        & np.isclose(frame["distributed"].fillna(-1), frame["registered"].fillna(-2))
    )
    counts = frame.loc[same].groupby(["medicine", "period"]).size().rename("stations")
    return counts[counts > 1].sort_values(ascending=False).reset_index()
