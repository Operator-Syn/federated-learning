"""Compare two approaches on every measure and scenario of an experiment (Ch3 3.5.5).

The steps, each in a module of its own: pair by seed (:mod:`~ambagai.stats.pairs`), test the
differences (:mod:`~ambagai.stats.wilcoxon`), correct the p values of a family together
(:mod:`~ambagai.stats.families`, :mod:`~ambagai.stats.holm`). This module puts them in order and
says for each comparison whether the first side is higher, lower or not told apart.

All comparisons of an experiment have to come in one call. Holm's correction depends on how many
tests there are, so two calls with half of them each would give p values that are too small.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

from ambagai.config.schema import StatsConfig
from ambagai.stats.ci import MeanInterval, mean_interval
from ambagai.stats.events import log_comparison, log_family
from ambagai.stats.families import sort_into_families
from ambagai.stats.holm import adjust
from ambagai.stats.pairs import Comparison, PairError, Pairs, pair_by_seed
from ambagai.stats.wilcoxon import SignedRank, signed_rank

HIGHER, LOWER = "higher", "lower"
NO_DIFFERENCE = "no significant difference"
# With so few pairs or so many tests, no runs at all could have given a significant result. The test
# found nothing then, not even "no difference". Pairs that turn out equal are not a reason: that is
# something the runs did show.
CANNOT_DECIDE = "cannot decide"
NOT_TESTED = "not tested"


@dataclass(frozen=True)
class PairedResult:
    """What one comparison found. Every difference is the first side minus the second.

    Attributes:
        scenario: the scenario's label.
        metric: the measure's name.
        n_pairs: how many seeds were compared.
        dropped_seeds: seeds that were left out because a run has no value, such as one that never
            reached tau.
        difference: the mean difference with its 95% interval; None without any pair.
        outcome: whether the first side is significantly ``higher`` or ``lower``, or shows ``no
            significant difference``; ``cannot decide`` when even the clearest result of so many
            pairs could not have been significant; ``not tested`` for a measure outside
            ``stats.tested``.
        p: the p value of the test alone; None when not tested.
        p_corrected: the same after Holm's correction. This one is held against ``stats.alpha``.
        family: the family of tests it was corrected with.
        family_size: how many tests are in it.
        smallest_corrected: the smallest corrected p that this test could have had, if all pairs
            of the whole family had differed the same way. It follows from the number of pairs and
            tests alone. Above ``stats.alpha``, the test cannot decide.
        note: anything odd about the test, such as how many pairs are equal.
        n_equal: how many pairs have the same value on both sides. They favour neither side.
    """

    scenario: str
    metric: str
    n_pairs: int
    dropped_seeds: list[int]
    difference: MeanInterval | None
    outcome: str = NOT_TESTED
    p: float | None = None
    p_corrected: float | None = None
    family: str | None = None
    family_size: int = 0
    smallest_corrected: float | None = None
    note: str = ""
    n_equal: int = 0


def _describe(comparison: Comparison, pairs: Pairs, method: str) -> PairedResult:
    """Give the mean difference and its interval, without a test."""
    return PairedResult(
        scenario=comparison.scenario,
        metric=comparison.metric,
        n_pairs=len(pairs.seeds),
        dropped_seeds=pairs.dropped,
        difference=mean_interval(pairs.differences, method) if pairs.seeds else None,
        n_equal=pairs.differences.count(0.0),
    )


def _outcome(test: SignedRank, p_corrected: float, smallest: float, alpha: float) -> str:
    """Say what a test found: which side is higher, no difference, or that it cannot decide.

    The side comes from the ranks, which is what was tested. The mean can point the other way when
    one seed is far off.
    """
    if smallest > alpha:
        return CANNOT_DECIDE
    if p_corrected > alpha:
        return NO_DIFFERENCE
    return HIGHER if test.w_plus > test.w_minus else LOWER


def _judge_family(
    family: str,
    described: Sequence[PairedResult],
    tests: Sequence[SignedRank],
    alpha: float,
) -> list[PairedResult]:
    """Correct the tests of one family together and say what each found.

    Args:
        family: its name.
        described: its comparisons.
        tests: the outcome of each test, in the same order.
        alpha: ``stats.alpha``.

    Returns:
        The comparisons with their p values and outcomes.
    """
    corrected = adjust([test.p for test in tests])
    # A corrected p never falls when another p rises: the best case is every test at its smallest.
    best = adjust([test.smallest_p for test in tests])
    log_family(family, corrected, best, alpha)
    return [
        replace(
            one,
            outcome=_outcome(test, p_corrected, smallest, alpha),
            p=test.p,
            p_corrected=p_corrected,
            family=family,
            family_size=len(tests),
            smallest_corrected=smallest,
            note=test.note,
        )
        for one, test, p_corrected, smallest in zip(described, tests, corrected, best, strict=True)
    ]


def _check_once(comparisons: Sequence[Comparison]) -> None:
    """Stop when a comparison is there twice, because each would be corrected for the other.

    Raises:
        PairError: naming it.
    """
    names = [comparison.name for comparison in comparisons]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise PairError(f"compared more than once: {'; '.join(twice)}")


def _check_all_metrics(comparisons: Sequence[Comparison], tested: Sequence[str]) -> None:
    """Stop when a scenario lacks a measure that the settings want tested.

    Without this, a forgotten measure makes the family smaller and every other p value better.

    Raises:
        PairError: naming the scenario and the measures.
    """
    there = {(one.scenario, one.metric) for one in comparisons}
    for scenario in dict.fromkeys(one.scenario for one in comparisons):
        missing = [metric for metric in tested if (scenario, metric) not in there]
        if missing:
            raise PairError(f"{scenario}: stats.tested asks for {', '.join(missing)}, not given")


def _tested_metrics(experiment: str, settings: StatsConfig) -> Sequence[str]:
    """Look up which measures of an experiment get a p value.

    Raises:
        PairError: when the settings do not name the experiment. An empty list there says on
            purpose that nothing is tested; a name that is spelled wrong must not.
    """
    if experiment not in settings.tested:
        raise PairError(f"stats.tested has no line for {experiment}; it has {[*settings.tested]}")
    return settings.tested[experiment]


def compare_pairs(
    experiment: str,
    comparisons: Sequence[Comparison],
    seeds: Sequence[int],
    settings: StatsConfig,
) -> list[PairedResult]:
    """Compare two approaches on everything an experiment measures.

    Args:
        experiment: the experiment's name, a key of ``stats.tested``.
        comparisons: every scenario and measure of the experiment, all in this one call.
        seeds: the planned seeds, ``exp.seeds``. Both sides of every comparison must have them.
        settings: the ``stats`` section of the config.

    Returns:
        One result per comparison, in the same order. A measure that ``stats.tested`` does not list
        has its mean difference and interval, and no p value.

    Raises:
        PairError: when runs cannot be paired, or a comparison is missing or there twice, or
            the experiment is not in ``stats.tested``.
    """
    tested = _tested_metrics(experiment, settings)
    _check_once(comparisons)
    _check_all_metrics(comparisons, tested)
    pairs = [pair_by_seed(comparison, seeds) for comparison in comparisons]
    results = [
        _describe(comparison, pair, settings.ci)
        for comparison, pair in zip(comparisons, pairs, strict=True)
    ]
    # Only the measures of the settings are tested. The positions lead back to the full list.
    places = [place for place, one in enumerate(comparisons) if one.metric in tested]
    tests = {place: signed_rank(pairs[place].differences) for place in places}
    metrics = [comparisons[place].metric for place in places]
    for family, members in sort_into_families(experiment, metrics, settings.holm_family).items():
        inside = [places[member] for member in members]
        judged = _judge_family(
            family, [results[i] for i in inside], [tests[i] for i in inside], settings.alpha
        )
        for place, result in zip(inside, judged, strict=True):
            results[place] = result
    for place, result in enumerate(results):
        log_comparison(comparisons[place], pairs[place], tests.get(place), result)
    return results
