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
from ambagai.data.splits import TARGET_SPLITS
from ambagai_eda.eda.levels import balanced_accuracy, labelled_only, series_matrix

LEVEL_WORDS = {BELOW_USUAL: "below usual", USUAL: "usual", SURGE: "surge"}


# ---------------------------------------------------------------------------------- tables
def markdown_table(frame: pd.DataFrame, decimals: int = 1) -> str:
    """Render a table as Markdown, counts with thousands separators and floats rounded."""
    text = frame.map(lambda value: format_value(value, decimals))
    header, _, *body = text.to_markdown(index=False, disable_numparse=True).split("\n")
    return "\n".join([header, separator_row(text), *body])


def separator_row(text: pd.DataFrame) -> str:
    """Build the dashes under the header of a Markdown table of strings.

    Pandoc sizes PDF columns from these dashes, so each column gets the width its content needs.
    """
    widths = [column_width(str(name), text.iloc[:, i]) for i, name in enumerate(text.columns)]
    return "|" + "|".join(f":{'-' * width}" for width in widths) + "|"


def column_width(name: str, cells: pd.Series, widest: int = 40) -> int:
    """Return the dashes a column needs: its longest cell, or the longest part of its name.

    A name may break at a space or after an underscore, so a long one doesn't take room from the
    other columns. ``widest`` keeps one very long cell from squeezing them.
    """
    parts = name.replace("_", "_ ").split()
    longest = max((len(piece) for piece in [*parts, *cells]), default=0)
    return min(max(longest, 3), widest)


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
    if isinstance(value, Mapping | list | tuple):
        return describe_nested(value)
    return str(value)


def describe_nested(value: object) -> str:
    """Write a mapping or a list as plain words, as some log entries hold several counts.

    Parts inside parts are put in brackets, so a reader sees which count belongs to what.
    """
    if isinstance(value, Mapping):
        parts = [
            f"{str(key).replace('_', ' ')}: {nested_part(item)}" for key, item in value.items()
        ]
    elif isinstance(value, list | tuple):
        parts = [nested_part(item) for item in value]
    else:
        return format_value(value)
    return ", ".join(parts) if parts else "none"


def nested_part(item: object) -> str:
    """Write one part of a nested value, in brackets when it holds parts of its own."""
    text = describe_nested(item)
    return f"({text})" if isinstance(item, Mapping | list | tuple) else text


def key_values(values: Mapping[str, object], decimals: int = 2) -> str:
    """Render a mapping as a two-column Markdown table."""
    table = pd.DataFrame({"measure": list(values), "value": list(values.values())}, dtype=object)
    return markdown_table(table, decimals)


# -------------------------------------------------------------------------- example records
def first_row(frame: pd.DataFrame) -> pd.Series | None:
    """The first row of a selection, or None when nothing was selected."""
    return None if frame.empty else frame.iloc[0]


def no_example(what: str) -> str:
    """Say that the data holds no record for an example, so the run can go on without it."""
    return f"**Worked example.** The data has no {what}, so there is nothing to work out here."


def describe_record(row: pd.Series) -> str:
    """Name a record without naming the station: medicine, station id and month."""
    return f"{row['medicine']} at {row['station_id']} in {row['period']}"


def level_example(frame: pd.DataFrame, level: int) -> pd.Series | None:
    """Pick the first record of a level, with a whole-number median of 10 or more if there is one.

    A whole median of that size keeps the division easy to follow by hand.
    """
    of_level = frame[frame["y"] == level]
    easy = (of_level["m12"] >= 10) & (of_level["m12"] % 1 == 0)
    return first_row(of_level[easy] if easy.any() else of_level)


def earlier_months(frame: pd.DataFrame, row: pd.Series, lookback: int) -> list[float]:
    """The label series of the ``lookback`` months before a record, oldest first."""
    wide = series_matrix(frame, "x")
    months = wide.columns.tolist()
    position = months.index(row["period"])
    values = wide.loc[(row["medicine"], row["station_id"])].tolist()
    return values[max(0, position - lookback) : position]


def median_example(frame: pd.DataFrame, lookback: int) -> tuple[pd.Series, list[float]] | None:
    """Pick a labelled record with a zero among its earlier months, and return those months.

    Records with a missing month are passed over, so the example shows a zero being left out and
    nothing else.
    """
    lab = labelled_only(frame)
    # A median of 10 or more keeps the earlier values from being all ones and twos.
    candidates = lab[(lab["n_positive"] < lookback) & (lab["m12"] >= 10)]
    for _, row in candidates.iterrows():
        past = earlier_months(frame, row, lookback)
        if len(past) == lookback and 0 in past and not pd.isna(past).any():
            return row, past
    return None


# -------------------------------------------------------------------------- worked examples
def example_gap(frame: pd.DataFrame) -> str:
    """Equations 3.1 and 3.2 on the first record whose allocation is below the patient count."""
    short = (frame["allocation"] > 0) & (frame["registered"] > frame["allocation"])
    row = first_row(frame[short])
    if row is None:
        return no_example("supplied record with fewer boxes than patients")
    patients, boxes = row["registered"], row["allocation"]
    return (
        f"**Worked example.** {describe_record(row)}: {patients:.0f} patients are registered, so "
        f"the requirement is {patients:.0f} boxes. The station was allocated {boxes:.0f} boxes.\n\n"
        f"{patients:.0f} - {boxes:.0f} = {patients - boxes:.0f} boxes short."
    )


def median_step(kept: list[float], median: float) -> str:
    """Say how the middle of the sorted values ``kept`` gives ``median``."""
    middle = len(kept) // 2
    if len(kept) % 2:
        return (
            f"There are {len(kept)} values, so the middle one is number {middle + 1}: "
            f"M = {median:g}."
        )
    # An even number of values has two middle ones, and the median is their average.
    low, high = kept[middle - 1], kept[middle]
    return (
        f"There are {len(kept)} values, so take the two middle ones and average them: "
        f"({low:g} + {high:g}) / 2 = {median:g}."
    )


def example_median(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """Equation 3.3 on a labelled record with a zero among its earlier months."""
    found = median_example(frame, labels.lookback_months)
    if found is None:
        return no_example("labelled month with a zero in a complete set of earlier months")
    row, past = found
    kept = sorted(value for value in past if value > 0)
    return (
        f"**Worked example.** {describe_record(row)}.\n\n"
        f"1. The {len(past)} months before it hold: {_join(past)}.\n"
        f"2. Leave out every month that is zero, and sort the rest: {_join(kept)}.\n"
        f"3. {median_step(kept, row['m12'])}"
    )


def example_history(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """The minimum-history check on one month that passes and one that fails."""
    needed = labels.min_positive_history
    short = (frame["label_reason"] == "no_history") & (frame["n_positive"] > 0)
    passes, fails = first_row(labelled_only(frame)), first_row(frame[short])
    if passes is None or fails is None:
        return no_example("pair of months where one has enough history and one does not")
    return (
        f"**Worked example.** {describe_record(passes)} has {passes['n_positive']} earlier months "
        f"above zero. {passes['n_positive']} is at least {needed}, so it gets a level.\n\n"
        f"{describe_record(fails)} has {fails['n_positive']}. {fails['n_positive']} is less than "
        f"{needed}, so it gets none."
    )


def level_line(row: pd.Series, level: int, labels: LabelsConfig) -> str:
    """Work out one record's ratio and level on one line."""
    return (
        f"- {describe_record(row)}: {row['x']:g} / {row['m12']:g} = {row['x'] / row['m12']:.2f}, "
        f"{_ratio_verdict(level, labels)}, so the month is **{LEVEL_WORDS[level]}**."
    )


def example_levels(frame: pd.DataFrame, labels: LabelsConfig) -> str:
    """Equation 3.4 on one record of each level that occurs in the data."""
    picks = {level: level_example(frame, level) for level in (SURGE, USUAL, BELOW_USUAL)}
    lines = [level_line(row, level, labels) for level, row in picks.items() if row is not None]
    if not lines:
        return no_example("month with a level")
    return "**Worked example.** Divide the count by its median, then compare.\n\n" + "\n".join(
        lines
    )


def example_share(name: str, part: float, whole: float, decimals: int = 1) -> str:
    """One share worked by hand: part divided by whole, then times 100."""
    if not whole:
        return no_example(f"record to count for this share ({name})")
    share = part / whole
    return (
        f"**Worked example.** {name}: {part:,.0f} / {whole:,.0f} = {share:.3f}, and "
        f"{share:.3f} x 100 = {100 * share:.{decimals}f} percent."
    )


def example_balanced_accuracy(recalls: pd.DataFrame, split: str) -> str:
    """Recall of each level and their average, worked by hand.

    A level that never occurs in the split has no recall, so it is left out of the average.
    """
    recalls = recalls[recalls["months"] > 0]
    if recalls.empty:
        return no_example(f"month in {split} whose previous month has a level")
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
        f"**Q1, supply.** The share of records with no allocation runs from {share.min():.1f} "
        f"percent at the best supplied station to {share.max():.1f} percent at the least supplied "
        f"one, with a median of {share.median():.1f} (Section 5, Figure 1)."
    )


def finding_small_counts(distribution: pd.DataFrame) -> str:
    """Q2: how many positive counts are 1 or 2."""
    small = distribution.set_index("field")["1 or 2 (%)"]
    return (
        f"**Q2, small counts.** {small['allocation']:.1f} percent of the allocations above zero "
        f"are 1 or 2 boxes, and {small['registered']:.1f} percent of the patient counts above "
        "zero are 1 or 2 (Section 6, Figure 2)."
    )


def finding_splits(shares: pd.DataFrame) -> str:
    """Q3: the surge and below-usual shares across the target splits."""
    targets = shares[shares["split"].isin(TARGET_SPLITS)]
    surge, below = 100 * targets["surge_share"], 100 * targets["below_usual_share"]
    return (
        f"**Q3, splits.** Across train, val and test, the surge share runs from {surge.min():.1f} "
        f"to {surge.max():.1f} percent and the below-usual share from {below.min():.1f} to "
        f"{below.max():.1f} percent (Section 8, Figure 4)."
    )


def finding_missing_levels(missing: pd.DataFrame) -> str:
    """Q4: stations with no surge or no below-usual month in the test split."""
    test = missing[missing["split"] == "test"].set_index("level")["stations without it"]
    return (
        f"**Q4, missing levels.** In the test months, the number of stations without a surge is "
        f"{test['surge']} and the number without a below-usual month is {test['below_usual']} "
        "(Section 11)."
    )


def finding_persistence(persistence: Mapping[str, float], together: pd.Series) -> str:
    """Q5: whether surges last, and how many stations share them."""
    return (
        f"**Q5, shape of surges.** In {100 * persistence['share']:.0f} percent of the surges with "
        "a next month to look at, that month is still above the surge line. Where a medicine has a "
        f"surge in a month, the median number of stations in surge is {together.median():g} and "
        f"the most is {together.max():g} (Section 10, Figure 6)."
    )


def finding_medians(bins: pd.DataFrame) -> str:
    """Q5: how much of the surge class sits on the smallest medians."""
    smallest = bins.iloc[0]
    share = 100 * smallest["surge"] / bins["surge"].sum()
    return (
        f"**Q5, small medians.** {share:.1f} percent of all surges are compared with a 12-month "
        f"median of {smallest['12-month median']} patients (Section 9, Figure 5)."
    )


def finding_reference(references: Mapping[str, pd.DataFrame]) -> str:
    """Q6: balanced accuracy of the previous-month reference per split."""
    scores = " and ".join(
        f"{balanced_accuracy(recalls):.3f} on {split}" for split, recalls in references.items()
    )
    return (
        "**Q6, previous month.** Repeating the previous month's level gives a balanced accuracy of "
        f"{scores} (Section 12)."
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
