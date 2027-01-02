"""The rows of the robustness tables: the main run beside every sensitivity variant (Ch3 3.5.5).

``T-sens`` has one row per scenario and measure: the difference between the two approaches in the
main run and in each variant, and whether its direction holds. ``T-sens-verdict`` has the outperform
verdict of every scenario. ``T-sens-flips`` lists every finding that goes another way somewhere, for
the discussion chapter.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from ambagai.reporting.exp3_compared import Compared
from ambagai.reporting.exp3_tables import EXPERIMENT, verdict_word
from ambagai.reporting.interval_cells import Row, cell_text
from ambagai.stats.ci import MeanInterval
from ambagai.stats.compare import CANNOT_DECIDE, HIGHER, LOWER, NO_DIFFERENCE, PairedResult
from ambagai.stats.measures import MEASURES
from ambagai.stats.outperform import Verdict
from ambagai.stats.robustness import (
    Direction,
    Finding,
    Robustness,
    SameVerdict,
    SetOfResults,
    direction_of,
    leaves_out_zero,
)

MAIN = "Main run"
# Beside the numbers of the two tested measures. The others were not tested, so they have no word.
_TESTED_WORDS = {
    HIGHER: "significant",
    LOWER: "significant",
    NO_DIFFERENCE: "not significant",
    CANNOT_DECIDE: "cannot decide",
}
_POINTS = {HIGHER: Direction.up, LOWER: Direction.down}


class Progress(StrEnum):
    """Whether a set of runs has numbers, in the words that stand in its column when it has none."""

    compared = "compared"
    unfinished = "not finished"
    unusable = "cannot be used"


@dataclass(frozen=True)
class RunSet:
    """Experiment 3 or one variant of it: one column of the tables.

    Attributes:
        name: the heading of its column.
        progress: whether it has numbers.
        compared: both approaches in every scenario; None when nothing could be read.
        why_open: why it has no numbers; empty when it has.
        same_as_main: the scenario and measure of every finding in which a variant has the values of
            the main run in every seed, so that it cannot disagree.
    """

    name: str
    progress: Progress
    compared: Compared | None = None
    why_open: str = ""
    same_as_main: frozenset[tuple[str, str]] = frozenset()

    @property
    def results(self) -> SetOfResults:
        """What it found; nothing while it has no numbers that count."""
        if self.compared is None or self.progress is not Progress.compared:
            return SetOfResults()
        return SetOfResults(self.compared.results, self.compared.judged)


# ------------------------------------------------------------------------- one difference in a cell
def _why_empty(one: RunSet, result: PairedResult | None) -> str:
    """Say why a cell has no number."""
    if one.progress is not Progress.compared:
        return one.progress.value
    return "no tau" if result is None else "no pair has a value"


def _tested_text(result: PairedResult) -> str:
    """Say what the test found; nothing for a measure that was not tested."""
    word = _TESTED_WORDS.get(result.outcome, "")
    wanted = _POINTS.get(result.outcome)
    # The test looks at ranks. One seed that is far off can pull the mean to the other side, and the
    # cell would contradict itself without a remark.
    if wanted is not None and wanted is not direction_of(result.difference):
        return f"{word} the other way, by ranks"
    return word


def _about_zero(difference: MeanInterval) -> str:
    """Say that an interval includes zero, which no reader should have to work out 320 times."""
    if difference.low is None or leaves_out_zero(difference):
        return ""
    return "zero inside"


def _signed_text(difference: MeanInterval) -> str:
    """Write a difference with its sign, also when it is a plus: ``+0.050 ± 0.010``."""
    sign = "+" if direction_of(difference) is Direction.up else ""
    return f"{sign}{cell_text(difference)}"


def _text_of(one: RunSet, result: PairedResult | None) -> str:
    """Write a difference for a reader: ``+0.050 ± 0.010, significant``."""
    if result is None or result.difference is None:
        return _why_empty(one, result)
    left_out = len(result.dropped_seeds)
    pairs = f"{result.n_pairs} of {result.n_pairs + left_out} pairs" if left_out else ""
    parts = [
        _signed_text(result.difference),
        _about_zero(result.difference),
        _tested_text(result),
        pairs,
    ]
    return ", ".join(part for part in parts if part)


def _numbers_of(one: RunSet, result: PairedResult | None) -> Row:
    """Spread a difference over the columns of the CSV."""
    found = None if result is None else result.difference
    direction = direction_of(found)
    return {
        f"{one.name}: sign": direction.value if direction else None,
        f"{one.name}: difference": found.mean if found else None,
        f"{one.name}: 95% low": found.low if found else None,
        f"{one.name}: 95% high": found.high if found else None,
        f"{one.name}: pairs": result.n_pairs if result else None,
        f"{one.name}: corrected p": result.p_corrected if result else None,
        f"{one.name}: result": (
            result.outcome if result is not None and found else _why_empty(one, result)
        ),
    }


# ----------------------------------------------------------------------------------------- T-sens
def _listed(variants: Sequence[str]) -> str:
    """Write the names of some variants; empty for none."""
    return ", ".join(variants)


def _reason(parts: Sequence[tuple[str, Sequence[str]]]) -> str:
    """Write what keeps an answer from being yes: ``flips in surge13; no number in surge20``."""
    return "; ".join(f"{what} {_listed(variants)}" for what, variants in parts if variants)


def _in_each_set(
    finding: Finding, sets: Sequence[RunSet]
) -> list[tuple[RunSet, PairedResult | None]]:
    """Give what every set of runs found, the main run first."""
    return list(zip(sets, [finding.main, *finding.variants.values()], strict=True))


def _names(finding: Finding) -> Row:
    """Say which finding a row is about."""
    return {"Scenario": finding.scenario, "Measure": MEASURES[finding.metric].label}


def _same_numbers_in(finding: Finding, sets: Sequence[RunSet]) -> str:
    """Name the variants that agree by themselves, because they have the main run's numbers."""
    key = (finding.scenario, finding.metric)
    return _listed([one.name for one in sets if key in one.same_as_main])


def finding_rows_to_read(found: Robustness, sets: Sequence[RunSet]) -> list[Row]:
    """Build T-sens for a reader, one cell for each set of runs.

    Args:
        found: every finding.
        sets: the main run and then the variants, in the order of the findings.

    Returns:
        One row per scenario and measure.
    """
    return [
        {
            **_names(one),
            "Robust": one.robust.value,
            "Because": _reason(
                [("flips in", one.flips), ("zero in", one.lost), ("no number in", one.open)]
            ),
            "Same numbers in": _same_numbers_in(one, sets),
            **{column.name: _text_of(column, result) for column, result in _in_each_set(one, sets)},
            "Same verdict here": found.verdict_of(one.scenario).same.value,
        }
        for one in found.findings
    ]


def finding_rows_to_use(found: Robustness, sets: Sequence[RunSet]) -> list[Row]:
    """Build T-sens for the CSV, with every digit and a column for each part of a cell.

    Args:
        found: every finding.
        sets: the main run and then the variants, in the order of the findings.

    Returns:
        The same rows as :func:`finding_rows_to_read`.
    """
    rows: list[Row] = []
    for one in found.findings:
        row: Row = {
            **_names(one),
            "Robust": one.robust.value,
            "Flips in": _listed(one.flips),
            "Zero in": _listed(one.lost),
            "No number in": _listed(one.open),
            "Same numbers in": _same_numbers_in(one, sets),
            "Same verdict here": found.verdict_of(one.scenario).same.value,
        }
        for column, result in _in_each_set(one, sets):
            row |= _numbers_of(column, result)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------- T-sens-verdict
def _verdict_text(one: RunSet, verdict: Verdict | None) -> str:
    """Write a verdict, or why there is none."""
    return verdict_word(verdict) if one.progress is Progress.compared else one.progress.value


def same_tests_in(sets: Sequence[RunSet], scenarios: Sequence[str]) -> list[str]:
    """Name the variants in which every tested value is that of the main run.

    Their verdicts are then the same by themselves. All scenarios count, because the tests of a set
    of runs are corrected together.

    Args:
        sets: the main run and then the variants.
        scenarios: the scenarios that are judged.

    Returns:
        The names of the variants.
    """
    tested = {
        (scenario, metric)
        for one in sets[:1]
        if one.compared
        for metric in one.compared.config.stats.tested.get(EXPERIMENT, [])
        for scenario in scenarios
    }
    return [one.name for one in sets[1:] if tested and tested <= one.same_as_main]


def verdict_rows(found: Robustness, sets: Sequence[RunSet]) -> list[Row]:
    """Build T-sens-verdict.

    Args:
        found: every verdict.
        sets: the main run and then the variants, in the order of the verdicts.

    Returns:
        One row per scenario: does the mechanism outperform the baseline in each set of runs.
    """
    same_in = same_tests_in(sets, [one.scenario for one in found.verdicts])

    def row(one: SameVerdict) -> Row:
        """Build the row of one scenario."""
        verdicts = zip(sets, [one.main, *one.variants.values()], strict=True)
        return {
            "Scenario": one.scenario,
            "Same verdict": one.same.value,
            "Because": _reason([("changes in", one.changes), ("open in", one.open)]),
            "Same numbers in": _listed(same_in),
            **{column.name: _verdict_text(column, verdict) for column, verdict in verdicts},
        }

    return [row(one) for one in found.verdicts]


# ----------------------------------------------------------------------------------- T-sens-flips
def _flip_rows(finding: Finding, variants: Sequence[str], what: str) -> list[Row]:
    """Build a row for each variant in which a finding goes another way."""
    return [
        {
            **_names(finding),
            "Variant": name,
            "What happens": what,
            f"{MAIN}, difference": finding.main.difference if finding.main else None,
            "Variant, difference": other.difference if (other := finding.variants[name]) else None,
            "Both intervals leave out zero": "yes" if finding.both_leave_out_zero(name) else "no",
        }
        for name in variants
    ]


def flip_rows(found: Robustness) -> list[Row]:
    """Build T-sens-flips.

    Args:
        found: every finding.

    Returns:
        One row for each finding and variant that do not agree, first those whose intervals leave
        out zero. Empty when there is none.
    """
    rows = [
        row
        for one in found.findings
        for row in (*_flip_rows(one, one.flips, "flips"), *_flip_rows(one, one.lost, "is zero"))
    ]
    return sorted(rows, key=lambda row: row["Both intervals leave out zero"] == "no")


def flip_rows_to_read(rows: Sequence[Row]) -> list[Row]:
    """Write the differences of T-sens-flips for a reader, each with its sign.

    Args:
        rows: the list of flips.

    Returns:
        The same rows, with text in place of the intervals.
    """
    return [
        {
            name: _signed_text(cell) if isinstance(cell, MeanInterval) else cell
            for name, cell in row.items()
        }
        for row in rows
    ]
