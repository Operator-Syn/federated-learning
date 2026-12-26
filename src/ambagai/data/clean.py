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

METFORMIN_ARTEFACT = ("Metformin 500mg", "2025-05")
TELMISARTAN_ARTEFACT = ("Telmisartan 40mg", "2025-10")


def parse_field(raw: pd.Series) -> pd.DataFrame:
    """Split one raw text column into value, blank, text and zero indicators."""
    text = raw.astype("string").str.strip()
    blank = raw.isna() | (text == "")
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
    """Stable ids for the trimmed station names: ``BHS01``.. in alphabetical order."""
    unique = sorted({name.strip() for name in names}, key=lambda name: (name.casefold(), name))
    width = max(2, len(str(len(unique))))
    return pd.DataFrame(
        {
            "station_id": [f"BHS{i + 1:0{width}d}" for i in range(len(unique))],
            "station": unique,
        }
    )


def clean(cells: pd.DataFrame, config: DataConfig, ids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Type the cell table and add the flags of plan 05 "Cleaning rules".

    Args:
        cells: output of :func:`ambagai.data.ingest.ingest`.
        config: the ``data`` config section.
        ids: station id map; built from ``cells`` when omitted.
    """
    frame = cells.copy()
    frame["station"] = frame["station_raw"].astype("string").str.strip()
    if ids is None:
        ids = station_ids(frame["station"].dropna())
    mapping = dict(zip(ids["station"], ids["station_id"], strict=True))
    frame["station_id"] = frame["station"].map(mapping)
    if frame["station_id"].isna().any():
        missing = sorted(frame.loc[frame["station_id"].isna(), "station"].dropna().unique())
        raise ValueError(f"{len(missing)} station names have no station_id")

    for field in NUMERIC_FIELDS:
        parsed = parse_field(frame[f"{field}_raw"])
        frame[field] = parsed["value"]
        frame[f"is_blank_{field}"] = parsed["is_blank"]
        frame[f"is_text_{field}"] = parsed["is_text"]
        frame[f"is_zero_{field}"] = parsed["is_zero"]

    dist_text = frame["distributed_raw"].astype("string").str.strip()
    dist_text = dist_text.where(frame["is_text_distributed"])
    frame["distributed_text"] = dist_text
    match = config.out_of_stock_match.casefold()
    frame["out_of_stock"] = dist_text.str.casefold().str.contains(match, regex=False).fillna(False)
    refused = {value.casefold() for value in config.refused_values}
    frame["refused"] = dist_text.str.casefold().isin(refused).fillna(False)
    frame["out_of_stock"] = frame["out_of_stock"].astype(bool)
    frame["refused"] = frame["refused"].astype(bool)
    return frame


def flag_artefacts(frame: pd.DataFrame, config: DataConfig) -> pd.DataFrame:
    """Flag the spreadsheet artefacts named in plan 05 (needs ``period`` from relabelling).

    ``artefact_distributed_copy``: the Metformin 500 mg May 2025 block, where distributed repeats
    registered at about 40 stations. Distributed is not used for labels or features, so the flag
    only documents it.

    ``artefact_registered_blank``: the Telmisartan 40 mg October 2025 block, whose registered
    counts are blank. Blank stays missing, never zero; every other blank registered cell is marked
    by ``is_blank_registered`` and listed in the cleaning log.
    """
    out = frame.copy()
    medicine, period = METFORMIN_ARTEFACT
    flag = (out["medicine"] == medicine) & (out["period"] == period)
    out["artefact_distributed_copy"] = flag & bool(config.flag_metformin_2025_05_distributed)
    medicine, period = TELMISARTAN_ARTEFACT
    out["artefact_registered_blank"] = (out["medicine"] == medicine) & (out["period"] == period)
    return out


def distributed_equals_registered(frame: pd.DataFrame) -> pd.DataFrame:
    """Blocks where a positive registered count is repeated as distributed, most first."""
    both = frame["distributed"].notna() & frame["registered"].notna()
    same = both & (frame["registered"] > 0) & np.isclose(
        frame["distributed"].fillna(-1), frame["registered"].fillna(-2)
    )
    counts = frame.loc[same].groupby(["medicine", "period"]).size().rename("stations")
    return counts[counts > 1].sort_values(ascending=False).reset_index()
