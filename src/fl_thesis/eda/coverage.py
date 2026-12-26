"""What the records hold before any demand level is assigned.

Every function takes the labelled table from :func:`fl_thesis.eda.load.read_labelled` and returns a
small table. Counts keep blank and zero apart, as the pipeline does.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from dateutil import parser as date_parser

COUNT_FIELDS = ("allocation", "distributed", "registered")
MONTHS_PER_BAND = 12


def window_steps(
    raw_by_year: Mapping[str, int], labelled: pd.DataFrame, stations: int
) -> pd.DataFrame:
    """Show how the raw cells become the study window.

    Args:
        raw_by_year: raw cells per heading year, from the cleaning log.
        labelled: the window table.
        stations: stations listed in every month block.

    Returns:
        One row per step with its blocks and cells. The last row is the reading that is not used:
        the Amlodipine 10mg band headed 2026 taken as 2024, which adds one 12-month band.
    """
    raw = sum(raw_by_year.values())
    outside = raw - len(labelled)
    alternative = len(labelled) + MONTHS_PER_BAND * stations
    steps = [
        ("all month blocks, headings as written", raw),
        ("minus blocks dated outside January 2024 to December 2025", -outside),
        ("study window", len(labelled)),
        ("not used: Amlodipine 10mg 2026 band read as 2024", alternative),
    ]
    return pd.DataFrame(
        [{"step": name, "blocks": cells // stations, "cells": cells} for name, cells in steps]
    )


def compare_years(labelled: pd.DataFrame, medicine: str) -> dict[str, object]:
    """Compare the 2024 and 2025 records of one medicine, station-month by station-month.

    This is the evidence for reading a second band headed 2024 as 2025: two copies of one year
    would be identical in every field.
    """
    fields = ["allocation_raw", "distributed_raw", "registered_raw"]
    rows = labelled[labelled["medicine"] == medicine].set_index(["station_id", "month"])
    first = rows[rows["year"] == 2024]
    second = rows[rows["year"] == 2025].reindex(first.index)
    differs = first[fields].fillna("") != second[fields].fillna("")
    allocation_gap = (second["allocation"] - first["allocation"]).abs()
    return {
        "medicine": medicine,
        "station-months compared": len(first),
        "differ in any field": int(differs.any(axis=1).sum()),
        "differ in allocation": int((allocation_gap > 0).sum()),
        "largest allocation difference (boxes)": float(allocation_gap.max()),
    }


def parse_heading(heading: str, *, fuzzy: bool) -> str:
    """Read a month heading as ``YYYY-MM`` with a fuzzy or a strict parser; ``lost`` if it fails."""
    try:
        if fuzzy:
            # A fuzzy parser fills an unreadable month from the default date, here January.
            default = pd.Timestamp("2000-01-01").to_pydatetime()
            return date_parser.parse(heading, fuzzy=True, default=default).strftime("%Y-%m")
        return pd.to_datetime(heading, format="%B %Y").strftime("%Y-%m")
    except ValueError:
        return "lost"


def misspelled_headings(labelled: pd.DataFrame) -> pd.DataFrame:
    """Compare the month taken from block position with what two date parsers would read."""
    rows = labelled.loc[labelled["header_misspelled"], ["medicine", "header", "period"]]
    table = rows.drop_duplicates().rename(columns={"period": "from block position"})
    return table.assign(
        **{
            "fuzzy parser": [parse_heading(h, fuzzy=True) for h in table["header"]],
            "strict format": [parse_heading(h, fuzzy=False) for h in table["header"]],
        }
    )


def field_presence(labelled: pd.DataFrame) -> pd.DataFrame:
    """Count number, zero, text and blank cells for each count field."""
    rows = []
    for field in COUNT_FIELDS:
        numeric = labelled[field].notna()
        rows.append(
            {
                "field": field,
                "numeric": int(numeric.sum()),
                "above zero": int((labelled[field] > 0).sum()),
                "zero": int(labelled[f"is_zero_{field}"].sum()),
                "text": int(labelled[f"is_text_{field}"].sum()),
                "blank": int(labelled[f"is_blank_{field}"].sum()),
                "above zero %": 100 * float((labelled[field] > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def text_entries(labelled: pd.DataFrame) -> pd.DataFrame:
    """Count each text entry found in the distributed column, as typed after trimming."""
    counts = labelled["distributed_text"].dropna().value_counts()
    return counts.rename_axis("text").reset_index(name="cells")


def integrity_counts(labelled: pd.DataFrame) -> pd.DataFrame:
    """Count duplicate keys and negative values; zeros are listed because they are findings too."""
    key = ["medicine", "station_id", "period"]
    checks = {"duplicate station-medicine-months": int(labelled.duplicated(key).sum())}
    for field in COUNT_FIELDS:
        checks[f"negative {field}"] = int((labelled[field] < 0).sum())
    return pd.DataFrame({"check": list(checks), "rows": list(checks.values())})


def flagged_blocks(labelled: pd.DataFrame) -> pd.DataFrame:
    """List the blocks the pipeline flags, with the cells each flag covers."""
    copied = labelled["artefact_distributed_copy"] & (
        labelled["distributed"] == labelled["registered"]
    )
    flags = {
        "registered count is blank": labelled["is_blank_registered"],
        "distributed repeats registered": copied,
        "distributed says refused": labelled["refused"],
    }
    parts = [
        labelled[mask]
        .groupby(["medicine", "period"])
        .size()
        .rename("cells")
        .reset_index()
        .assign(flag=name)
        for name, mask in flags.items()
    ]
    return pd.concat(parts, ignore_index=True)[["flag", "medicine", "period", "cells"]]


def medicine_coverage(labelled: pd.DataFrame) -> pd.DataFrame:
    """Per medicine: group, first and last month, months, stations and total allocation."""
    grouped = labelled.groupby(["therapeutic_group", "medicine"])
    table = grouped.agg(
        first=("period", "min"),
        last=("period", "max"),
        months=("period", "nunique"),
        stations=("station_id", "nunique"),
        boxes_allocated=("allocation", "sum"),
        registered_median=("registered", "median"),
    )
    return table.reset_index()


def group_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    """Per therapeutic group: medicines, records, supplied share and boxes allocated."""
    grouped = labelled.groupby("therapeutic_group")
    table = grouped.agg(
        medicines=("medicine", "nunique"),
        records=("medicine", "size"),
        boxes_allocated=("allocation", "sum"),
    )
    supplied = labelled["allocation"].gt(0).groupby(labelled["therapeutic_group"]).mean()
    return table.assign(**{"supplied %": 100 * supplied}).reset_index()


def monthly_totals(labelled: pd.DataFrame) -> pd.DataFrame:
    """Per month: boxes allocated, patients registered and medicines recorded."""
    table = labelled.groupby("period").agg(
        allocation=("allocation", "sum"),
        registered=("registered", "sum"),
        medicines=("medicine", "nunique"),
    )
    return table.reset_index()


def distribution_table(labelled: pd.DataFrame, fields: tuple[str, ...]) -> pd.DataFrame:
    """Quantiles and skew of each field over its values above zero."""
    rows = []
    for field in fields:
        values = labelled.loc[labelled[field] > 0, field]
        quantiles = values.quantile([0.25, 0.5, 0.75]).tolist()
        rows.append(
            {
                "field": field,
                "n": len(values),
                "min": values.min(),
                "q1": quantiles[0],
                "median": quantiles[1],
                "q3": quantiles[2],
                "max": values.max(),
                "skew": float(values.astype("float64").skew()),  # type: ignore[arg-type]
                "1 or 2 (%)": 100 * float((values <= 2).mean()),
            }
        )
    return pd.DataFrame(rows)


def paired_counts(labelled: pd.DataFrame) -> pd.DataFrame:
    """Keep the records where both the allocation and the registered count are above zero."""
    return labelled[(labelled["allocation"] > 0) & (labelled["registered"] > 0)]


def association(labelled: pd.DataFrame) -> dict[str, float]:
    """Spearman correlation and patients per box where both counts are above zero."""
    paired = paired_counts(labelled)
    ratio = paired["registered"] / paired["allocation"]
    # Spearman is Pearson on ranks; ranking here keeps scipy out of the call.
    rho = paired["allocation"].rank().corr(paired["registered"].rank())
    return {
        "records": float(len(paired)),
        "spearman": float(rho),
        "patients per box, q1": float(ratio.quantile(0.25)),
        "patients per box, median": float(ratio.median()),
        "patients per box, q3": float(ratio.quantile(0.75)),
    }


def allocation_gap(labelled: pd.DataFrame) -> pd.Series:
    """The allocation gap G = P - A (Eq 3.1 and 3.2) for every record with both counts."""
    return (labelled["registered"] - labelled["allocation"]).dropna().rename("gap")


def gap_summary(labelled: pd.DataFrame) -> pd.DataFrame:
    """Count records whose gap is above, equal to and below zero."""
    gap = allocation_gap(labelled)
    counts = {
        "allocation below the requirement (gap above 0)": int((gap > 0).sum()),
        "allocation equals the requirement (gap 0)": int((gap == 0).sum()),
        "allocation above the requirement (gap below 0)": int((gap < 0).sum()),
    }
    table = pd.DataFrame({"gap": list(counts), "records": list(counts.values())})
    return table.assign(**{"share %": 100 * table["records"] / len(gap)})
