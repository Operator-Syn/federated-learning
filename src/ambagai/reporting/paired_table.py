"""The table of paired comparisons: difference, p, corrected p and what they say (Ch3 3.5.5).

One row per scenario and measure. Experiments 1 and 3 share it, so a p value looks the same and has
the same explanation in both.
"""

from __future__ import annotations

from collections.abc import Sequence

from ambagai.config.schema import StatsConfig
from ambagai.reporting.interval_cells import PValue, Row
from ambagai.stats.compare import CANNOT_DECIDE, NOT_TESTED, PairedResult
from ambagai.stats.measures import MEASURES


def _paired_row(result: PairedResult) -> Row:
    """Build the row of one comparison."""
    return {
        "Scenario": result.scenario,
        "Measure": MEASURES[result.metric].label,
        "Pairs": result.n_pairs,
        "Equal pairs": result.n_equal,
        "Difference": result.difference,
        "p": None if result.p is None else PValue(result.p),
        "Corrected p": None if result.p_corrected is None else PValue(result.p_corrected),
        "Tests corrected together": result.family_size or None,
        "Result": result.outcome,
    }


def paired_rows(results: Sequence[PairedResult]) -> list[Row]:
    """Build the table.

    Args:
        results: from :func:`ambagai.stats.compare.compare_pairs`.

    Returns:
        One row per comparison.
    """
    return [_paired_row(result) for result in results]


def _about_dropped(results: Sequence[PairedResult]) -> list[str]:
    """Say which pairs are missing, because a run has no value."""
    texts = [
        f"{one.scenario}, {MEASURES[one.metric].label}: {len(one.dropped_seeds)}"
        for one in results
        if one.dropped_seeds
    ]
    return [f"Pairs left out because a run has no value: {'; '.join(texts)}."] if texts else []


def _about_equal(results: Sequence[PairedResult]) -> list[str]:
    """Explain the equal pairs of the tests, when there are any."""
    if not any(one.n_equal for one in results if one.outcome != NOT_TESTED):
        return []
    return [
        "An equal pair has the same value on both sides. It favours neither, so the test leaves it "
        "out. With many of them the result is not significant: under most seeds the two are the "
        "same."
    ]


def _about_reach(results: Sequence[PairedResult], alpha: float) -> list[str]:
    """Explain "cannot decide" where it stands in the table."""
    hopeless = sum(one.outcome == CANNOT_DECIDE for one in results)
    if not hopeless:
        return []
    return [
        f"**Warning:** {hopeless} of the tests cannot decide: they could not have reached "
        f"{alpha:g} even if every seed agreed. There are too few pairs with a value for so many "
        "tests. This is not the same as finding no difference."
    ]


def about_paired(results: Sequence[PairedResult], settings: StatsConfig) -> list[str]:
    """Explain the table to its reader.

    Args:
        results: the comparisons in it.
        settings: the ``stats`` section of the config.

    Returns:
        The notes below the table.
    """
    notes = [
        f"p is from the exact two-sided Wilcoxon signed-rank test on the differences per seed. The "
        f"corrected p has Holm's correction for all tests made together, and a result is "
        f"significant when it is at most {settings.alpha:g}. No significant difference does not "
        "mean that the two are equal: the interval shows what is still possible."
    ]
    if any(one.outcome == NOT_TESTED for one in results):
        notes.append("A measure that is not tested has its difference and interval only.")
    return [
        *notes,
        *_about_equal(results),
        *_about_dropped(results),
        *_about_reach(results, settings.alpha),
    ]
