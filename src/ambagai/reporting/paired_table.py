"""The table of paired comparisons: difference, p, corrected p and what they say (Ch3 3.5.5).

One row per scenario and measure. Experiments 1 and 3 share it, so a p value looks the same and has
the same explanation in both.
"""

from __future__ import annotations

from collections.abc import Sequence

from ambagai.config.schema import StatsConfig
from ambagai.reporting.interval_cells import PValue, Row
from ambagai.stats.compare import NOT_TESTED, PairedResult
from ambagai.stats.measures import MEASURES


def _paired_row(result: PairedResult) -> Row:
    """Build the row of one comparison."""
    return {
        "Scenario": result.scenario,
        "Measure": MEASURES[result.metric].label,
        "Pairs": result.n_pairs,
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


def _about_reach(results: Sequence[PairedResult], alpha: float) -> list[str]:
    """Warn when tests could not have been significant, however clear the runs are."""
    hopeless = sum(
        one.smallest_corrected is not None and one.smallest_corrected > alpha for one in results
    )
    if not hopeless:
        return []
    return [
        f"**Warning:** {hopeless} of the tests could not have reached {alpha:g}, whatever the runs "
        "show: there are too few seeds for so many tests. Their result says nothing."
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
    return [*notes, *_about_dropped(results), *_about_reach(results, settings.alpha)]
