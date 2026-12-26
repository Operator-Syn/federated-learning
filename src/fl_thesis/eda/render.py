"""Turn results into Markdown: tables, worked arithmetic examples and the list of findings.

The worked examples take their numbers from the data at run time. Two things follow: an example
always matches the code, and no figure derived from partner records is typed into the notebook.
Each ``example_*`` function returns one Markdown string for one formula.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from ambagai.config.schema import LabelsConfig
from ambagai.data.labels import BELOW_USUAL, SURGE, USUAL
from fl_thesis.eda.levels import balanced_accuracy, labelled_only, series_matrix

LEVEL_WORDS = {BELOW_USUAL: "below usual", USUAL: "usual", SURGE: "surge"}


# ---------------------------------------------------------------------------------- tables
def markdown_table(frame: pd.DataFrame, decimals: int = 1) -> str:
    """Render a table as Markdown, counts with thousands separators and floats rounded."""
    text = frame.map(lambda value: format_value(value, decimals)).to_markdown(
        index=False, disable_numparse=True
    )
    return clamp_separators(text)


def clamp_separators(table: str, widest: int = 40) -> str:
    """Shorten the dashes under the header of a Markdown table to ``widest`` per column.

    Pandoc sizes PDF columns from these dashes, so one very long cell would otherwise squeeze
    every other column in the ``make eda`` snapshot.
    """
    header, separator, *body = table.split("\n")
    columns = [f":{'-' * min(max(len(c) - 1, 3), widest)}" for c in separator.strip("|").split("|")]
    return "\n".join([header, "|" + "|".join(columns) + "|", *body])


def format_value(value: object, decimals: int = 1) -> str:
    """Format one cell: integers with separators, floats rounded, missing values as a blank."""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if pd.isna(value):
            return ""
        return f"{value:,.0f}" if value.is_integer() else f"{value:,.{decimals}f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def key_values(values: Mapping[str, object], decimals: int = 2) -> str:
    """Render a mapping as a two-column Markdown table."""
    table = pd.DataFrame({"measure": list(values), "value": list(values.values())}, dtype=object)
    return markdown_table(table, decimals)


# -------------------------------------------------------------------------- example records
def describe_record(row: pd.Series) -> str:
    """Name a record without naming the station: medicine, station id and month."""
    return f"{row['medicine']} at {row['station_id']} in {row['period']}"


def level_example(frame: pd.DataFrame, level: int) -> pd.Series:
    """Pick the first labelled record of a level whose median is a whole number of 10 or more.

    A whole median of that size keeps the division easy to follow by hand.
    """
    lab = labelled_only(frame)
    easy = (lab["m12"] >= 10) & (lab["m12"] % 1 == 0)
    return lab[(lab["y"] == level) & easy].iloc[0]


def earlier_months(frame: pd.DataFrame, row: pd.Series, lookback: int) -> list[float]:
    """The label series of the ``lookback`` months before a record, oldest first."""
    wide = series_matrix(frame, "x")
    months = wide.columns.tolist()
    position = months.index(row["period"])
    values = wide.loc[(row["medicine"], row["station_id"])].tolist()
    return values[max(0, position - lookback) : position]


# -------------------------------------------------------------------------- worked examples
def example_gap(frame: pd.DataFrame) -> str:
    """Equations 3.1 and 3.2 on the first record whose allocation is below the patient count."""
    row = frame[(frame["allocation"] > 0) & (frame["registered"] > frame["allocation"])].iloc[0]
    patients, boxes = row["registered"], row["allocation"]
    return (
        f"**Worked example.** {describe_record(row)}: {patients:.0f} patients are registered, so "
        f"the requirement is {patients:.0f} boxes. The station was allocated {boxes:.0f} boxes.\n\n"
        f"{patients:.0f} - {boxes:.0f} = {patients - boxes:.0f} boxes short."
    )


def example_median(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """Equation 3.3 on the first labelled record with a zero among its previous 12 months."""
    lab = labelled_only(frame)
    full_year = lab["period"] >= sorted(frame["period"].unique())[labels.lookback_months]
    # A median of 10 or more keeps the twelve values from being all ones and twos.
    candidates = lab[full_year & (lab["n_positive"] < labels.lookback_months) & (lab["m12"] >= 10)]
    for _, row in candidates.iterrows():
        past = earlier_months(frame, row, labels.lookback_months)
        # Skip pairs with missing months, so the example shows a zero being left out and no more.
        if 0 in past and not pd.isna(past).any():
            break
    else:
        raise ValueError("no labelled record has a zero among 12 complete previous months")
    kept = sorted(value for value in past if value > 0)
    middle = len(kept) // 2
    # An even number of values has two middle ones, and the median is their average.
    if len(kept) % 2:
        step = f"There are {len(kept)} values, so the middle one is number {middle + 1}: "
        step += f"M = {row['m12']:g}."
    else:
        low, high = kept[middle - 1], kept[middle]
        step = f"There are {len(kept)} values, so take the two middle ones and average them: "
        step += f"({low:g} + {high:g}) / 2 = {row['m12']:g}."
    return (
        f"**Worked example.** {describe_record(row)}.\n\n"
        f"1. The 12 months before it hold: {_join(past)}.\n"
        f"2. Leave out every month that is zero, and sort the rest: {_join(kept)}.\n"
        f"3. {step}"
    )


def example_history(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """The minimum-history check on one month that passes and one that fails."""
    needed = labels.min_positive_history
    passes = labelled_only(frame).iloc[0]
    fails = frame[(frame["label_reason"] == "no_history") & (frame["n_positive"] > 0)].iloc[0]
    return (
        f"**Worked example.** {describe_record(passes)} has {passes['n_positive']} earlier months "
        f"above zero. {passes['n_positive']} is at least {needed}, so it gets a level.\n\n"
        f"{describe_record(fails)} has {fails['n_positive']}. {fails['n_positive']} is less than "
        f"{needed}, so it gets none."
    )


def example_levels(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """Equation 3.4 on one record of each level."""
    lines = []
    for level in (SURGE, USUAL, BELOW_USUAL):
        row = level_example(frame, level)
        ratio = row["x"] / row["m12"]
        lines.append(
            f"- {describe_record(row)}: {row['x']:g} / {row['m12']:g} = {ratio:.2f}, "
            f"{_ratio_verdict(level, labels)}, so the month is **{LEVEL_WORDS[level]}**."
        )
    return "**Worked example.** Divide the count by its median, then compare.\n\n" + "\n".join(
        lines
    )


def example_share(name: str, part: float, whole: float, decimals: int = 1) -> str:
    """One share worked by hand: part divided by whole, then times 100."""
    share = part / whole
    return (
        f"**Worked example.** {name}: {part:,.0f} / {whole:,.0f} = {share:.3f}, and "
        f"{share:.3f} x 100 = {100 * share:.{decimals}f} percent."
    )


def example_balanced_accuracy(recalls: pd.DataFrame, split: str) -> str:
    """Recall of each level and their average, worked by hand."""
    lines = [
        f"- {row['level'].replace('_', ' ')}: {row['correct']:,} / {row['months']:,} = "
        f"{row['recall']:.3f}"
        for _, row in recalls.iterrows()
    ]
    parts = " + ".join(f"{value:.3f}" for value in recalls["recall"])
    return (
        f"**Worked example ({split}).**\n\n" + "\n".join(lines) + "\n\n"
        f"({parts}) / {len(recalls)} = {balanced_accuracy(recalls):.3f}"
    )


# -------------------------------------------------------------------------------- findings
def numbered(findings: list[str]) -> str:
    """Render the findings as a numbered Markdown list."""
    return "\n".join(f"{i}. {text}" for i, text in enumerate(findings, start=1))


def finding_stations(tiers: pd.DataFrame) -> str:
    """Q1: the spread of the zero-allocation share."""
    share = 100 * tiers["zero_share"]
    return (
        f"Stations differ widely in how often they get nothing: from {share.min():.1f} to "
        f"{share.max():.1f} percent of records, with a median of {share.median():.1f} "
        "(section 5, Figure 1)."
    )


def finding_small_counts(distribution: pd.DataFrame) -> str:
    """Q2: how many positive counts are 1 or 2."""
    small = distribution.set_index("field")["1 or 2 (%)"]
    return (
        f"{small['allocation']:.1f} percent of the allocations above zero are 1 or 2 boxes, and "
        f"{small['registered']:.1f} percent of the patient counts above zero are 1 or 2 "
        "(section 6, Figure 2)."
    )


def finding_splits(shares: pd.DataFrame) -> str:
    """Q3: the surge and below-usual shares across the target splits."""
    targets = shares[shares["split"] != "history"]
    surge, below = 100 * targets["surge_share"], 100 * targets["below_usual_share"]
    return (
        f"The levels are spread evenly over train, val and test: surge is {surge.min():.1f} to "
        f"{surge.max():.1f} percent and below usual is {below.min():.1f} to {below.max():.1f} "
        "percent (section 8, Figure 4)."
    )


def finding_missing_levels(missing: pd.DataFrame) -> str:
    """Q4: stations with no surge or no below-usual month in the test split."""
    test = missing[missing["split"] == "test"].set_index("level")["stations without it"]
    return (
        f"In the test months, {test['surge']} stations have no surge and {test['below_usual']} "
        "have no below-usual month (section 11)."
    )


def finding_persistence(persistence: Mapping[str, float], together: pd.Series) -> str:
    """Q5: whether surges last, and how many stations share them."""
    return (
        f"Surges are mostly lasting step-ups: in {100 * persistence['share']:.0f} percent of them "
        f"the next month is still above the surge line. In a medicine and month with a surge, the "
        f"median number of stations surging is {together.median():g} and the most is "
        f"{together.max()} (section 10, Figure 6)."
    )


def finding_medians(bins: pd.DataFrame) -> str:
    """Q5: how much of the surge class sits on very small medians."""
    first = bins.iloc[0]
    share = 100 * first["surge"] / bins["surge"].sum()
    return (
        f"{share:.1f} percent of all surges are judged against a 12-month median of 2 patients or "
        "fewer, where one or two patients decide the level (section 9, Figure 5)."
    )


def finding_reference(references: Mapping[str, pd.DataFrame]) -> str:
    """Q6: balanced accuracy of the previous-month reference per split."""
    scores = " and ".join(
        f"{balanced_accuracy(recalls):.3f} on {split}" for split, recalls in references.items()
    )
    return (
        f"Repeating the previous month's level gives a balanced accuracy of {scores} (section 12)."
    )


# --------------------------------------------------------------------------------- helpers
def _join(values: list[float]) -> str:
    """List values with commas."""
    return ", ".join(f"{value:g}" for value in values)


def _ratio_verdict(level: int, labels: LabelsConfig) -> str:
    """Say in words where a ratio of this level falls against the two cut-offs."""
    verdicts = {
        SURGE: f"which is above {labels.upper_ratio:g}",
        USUAL: f"which is between {labels.lower_ratio:g} and {labels.upper_ratio:g}",
        BELOW_USUAL: f"which is below {labels.lower_ratio:g}",
    }
    return verdicts[level]
