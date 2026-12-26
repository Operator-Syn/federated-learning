"""What the records hold before any demand level is assigned.

Every function takes the labelled table from :func:`ambagai_eda.eda.load.read_labelled` and returns
a small table. Counts keep blank and zero apart, as the pipeline does.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
from dateutil import parser as date_parser

COUNT_FIELDS = ("allocation", "distributed", "registered")
MONTHS_PER_BAND = 12


def describe_scope(labelled: pd.DataFrame) -> dict[str, object]:
    """Count what the table covers, so the text never has to state it."""
    return {
        "records": len(labelled),
        "stations": labelled["station_id"].nunique(),
        "medicines": labelled["medicine"].nunique(),
        "months": labelled["period"].nunique(),
        "first month": labelled["period"].min(),
        "last month": labelled["period"].max(),
    }


def window_steps(raw_by_year: Mapping[str, int], labelled: pd.DataFrame) -> pd.DataFrame:
    """Show how the raw cells become the study window.

    Args:
        raw_by_year: raw cells per heading year, from the cleaning log.
        labelled: the window table.

    Returns:
        One row per step with its cells and month blocks. A block lists every station once, so
        blocks are cells divided by stations.
    """
    raw = sum(raw_by_year.values())
    steps = {
        "all month blocks in the workbooks": raw,
        "minus blocks dated outside the window": len(labelled) - raw,
        "study window": len(labelled),
    }
    stations = labelled["station_id"].nunique()
    return pd.DataFrame(
        [{"step": n, "blocks": int(c / stations), "cells": c} for n, c in steps.items()]
    )


def unused_reading(labelled: pd.DataFrame, band_year: int) -> pd.DataFrame:
    """Size of the window if the band dated ``band_year`` were read as a year inside it.

    The config keeps the Amlodipine 10mg band at the year written in the workbook. When that year
    is outside the window, this shows what the other reading would add: one band of 12 months. The
    table is empty when the band is inside the window, because nothing is left out then.
    """
    years = set(labelled["year"])
    columns = ["reading", "blocks", "cells"]
    if band_year in years:
        return pd.DataFrame(columns=columns)
    stations = labelled["station_id"].nunique()
    cells = len(labelled) + MONTHS_PER_BAND * stations
    reading = f"Amlodipine 10mg band headed {band_year} read as {min(years)}"
    return pd.DataFrame([[reading, int(cells / stations), cells]], columns=columns)


def compare_bands(labelled: pd.DataFrame, medicine: str) -> dict[str, object]:
    """Compare a relabelled band with the band that has the same heading year.

    This is the evidence for the relabelling: two copies of one year would be identical in every
    field, station-month by station-month.
    """
    fields = ["allocation_raw", "distributed_raw", "registered_raw"]
    rows = labelled[labelled["medicine"] == medicine].set_index(["station_id", "month"])
    second = rows[rows["year_relabelled"]]
    heading_year = second["header_year"].iloc[0]
    first = rows[~rows["year_relabelled"] & (rows["header_year"] == heading_year)]
    second = second.reindex(first.index)
    differs = first[fields].fillna("") != second[fields].fillna("")
    allocation_gap = (second["allocation"] - first["allocation"]).abs()
    return {
        "medicine": medicine,
        "both headed": str(heading_year),  # text, so it is not shown as 2,024
        "station-months compared": len(first),
        "differ in any field": int(differs.any(axis=1).sum()),
        "differ in allocation": int((allocation_gap > 0).sum()),
        "largest allocation difference (boxes)": float(allocation_gap.max()),
    }


def relabelled_bands(labelled: pd.DataFrame) -> pd.DataFrame:
    """Compare every relabelled band in the data; empty when no band was relabelled."""
    names = sorted(labelled.loc[labelled["year_relabelled"], "medicine"].unique())
    return pd.DataFrame([compare_bands(labelled, name) for name in names])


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
    """List the blocks the pipeline flags, with the cells each flag covers.

    A repeat counts only where the registered count is above zero, as in the pipeline's own log:
    0 = 0 says nothing about a copied column.
    """
    copied = (
        labelled["artefact_distributed_copy"]
        & (labelled["registered"] > 0)
        & (labelled["distributed"] == labelled["registered"])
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


def incomplete_medicines(coverage: pd.DataFrame) -> pd.DataFrame:
    """Medicines that miss months or stations, from the :func:`medicine_coverage` table."""
    full_months, full_stations = coverage["months"].max(), coverage["stations"].max()
    short = (coverage["months"] < full_months) | (coverage["stations"] < full_stations)
    return coverage.loc[short, ["medicine", "first", "last", "months", "stations"]]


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
