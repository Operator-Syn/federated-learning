"""Where a sensitivity variant has the same numbers as the main run in every seed.

Some changes cannot reach some measures. Without noise the server waits for every station that it
can reach, so another deadline sets only how long a round counts: the models and the participation
stay the same. No mechanism looks at the labels, so other labels change neither the participation
nor the round duration. In such a place the variant agrees with the main run by itself, and that
says nothing about robustness. It is found in the values and not assumed from the settings.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

from ambagai.reporting.exp3_compared import Compared
from ambagai.reporting.exp3_tables import compared_measures, measured_values
from ambagai.reporting.robustness_tables import RunSet
from ambagai.stats.measures import MEASURES

# Another processor can add up in another order, which leaves a difference in the last digits.
_RELATIVE, _ABSOLUTE = 1e-9, 1e-12
_WHY = (
    "Without noise the server waits for every station that it can reach, so another deadline sets "
    "only how long a round counts. And no mechanism looks at the labels, so other labels change "
    "neither the participation nor the round duration. In S0 every station is online in every "
    "round, whatever its tier."
)


def _are_same(one: Mapping[int, float | None], other: Mapping[int, float | None]) -> bool:
    """Whether two approaches have the same value under every seed, and a value at all."""
    if one.keys() != other.keys() or all(value is None for value in one.values()):
        return False
    return all(
        mine is theirs is None
        if mine is None or theirs is None
        else math.isclose(mine, theirs, rel_tol=_RELATIVE, abs_tol=_ABSOLUTE)
        for mine, theirs in ((value, other[seed]) for seed, value in one.items())
    )


def same_numbers(main: Compared, variant: Compared) -> frozenset[tuple[str, str]]:
    """Find the findings in which both approaches have the values of the main run.

    Args:
        main: Experiment 3.
        variant: a variant of it.

    Returns:
        The scenario and the measure of each.
    """
    measures = set(compared_measures(main.config, main.tau)) & set(
        compared_measures(variant.config, variant.tau)
    )
    by_scenario = {pair.scenario: pair for pair in variant.pairs}
    return frozenset(
        (pair.scenario, metric)
        for pair in main.pairs
        if (other := by_scenario.get(pair.scenario))
        for metric in measures
        if _are_same(
            measured_values(pair.baseline, metric, main.tau),
            measured_values(other.baseline, metric, variant.tau),
        )
        and _are_same(
            measured_values(pair.adapted, metric, main.tau),
            measured_values(other.adapted, metric, variant.tau),
        )
    )


def _measures_of(variant: RunSet, n_scenarios: int) -> str:
    """List the measures with the main run's numbers, and in how many scenarios if not in all."""
    count = Counter(metric for _, metric in variant.same_as_main)
    texts = {
        name: f" in {count[name]} of {n_scenarios} scenarios" if count[name] < n_scenarios else ""
        for name in MEASURES
        if count[name]
    }
    return "; ".join(f"{MEASURES[name].label}{where}" for name, where in texts.items())


def about_same_numbers(variants: Sequence[RunSet], n_scenarios: int) -> list[str]:
    """Say below T-sens which agreement is no sign of robustness.

    Args:
        variants: the columns of the variants.
        n_scenarios: how many scenarios there are.

    Returns:
        One note; nothing when every variant has numbers of its own.
    """
    found = [
        f"- {one.name}: {_measures_of(one, n_scenarios)}" for one in variants if one.same_as_main
    ]
    if not found:
        return []
    return [
        "**Agreement that says nothing.** These variants have the values of the main run in every "
        "seed:\n\n" + "\n".join(found),
        "A variant with the same numbers cannot disagree, so it is no sign that a finding holds. "
        f"{_WHY} With few seeds, equal values can also be chance. Whether such a finding holds "
        'rests on the other variants alone. The column "Same numbers in" names those that say '
        "nothing.",
    ]


def about_same_verdicts(names: Sequence[str]) -> list[str]:
    """Say below T-sens-verdict which verdicts could not have changed.

    Args:
        names: the variants in which every tested value is that of the main run.

    Returns:
        One paragraph; nothing when there is no such variant.
    """
    if not names:
        return []
    return [
        f"**Agreement that says nothing.** In {', '.join(names)} both tested measures have the "
        "values of the main run in every seed, so the verdict there is the same by itself. "
        "Whether it holds rests on the other variants alone."
    ]
