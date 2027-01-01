"""T-exp1-paired: every scenario of Experiment 1 against S0, seed by seed (RQ3).

Under one seed, S0 and S2 have the same first model, speeds and stations. Only who is online
differs, so the difference between the two runs is what intermittent connectivity does. The choice
to compare with S0 is an ``ASSUMPTION`` (plan 15, Q10): Ch3 names the paired test for the two
approaches, and Experiment 1 has one.
"""

from __future__ import annotations

from collections.abc import Sequence

from ambagai.config.schema import ResolvedConfig
from ambagai.reporting.run_groups import RunGroup
from ambagai.stats.compare import PairedResult, compare_pairs
from ambagai.stats.measures import MEASURES
from ambagai.stats.pairs import Comparison

# The scenario in which every station is always online.
REFERENCE = "S0"
# The name that stats.tested has for this experiment.
EXPERIMENT = "exp1"


def why_not_compared(groups: Sequence[RunGroup], config: ResolvedConfig) -> list[str]:
    """List what is missing before the scenarios can be compared.

    A part of the comparisons is never made: fewer tests are corrected less, so the p values of a
    half-finished experiment would look better than those of the finished one.

    Args:
        groups: the runs of each scenario.
        config: the experiment's config, with its scenarios and seeds.

    Returns:
        One reason per line; empty when every comparison can be made.
    """
    scenarios, metrics = config.exp3.scenarios, config.stats.tested.get(EXPERIMENT)
    if not metrics:
        return [f"stats.tested names no measure for {EXPERIMENT}"]
    if REFERENCE not in scenarios or len(scenarios) < 2:
        return [f"the comparison needs {REFERENCE} and at least one other scenario"]
    seeds_of = {group.label: {run.seed for run in group.runs} for group in groups}
    return [
        f"{label} lacks the runs of seeds {missing}"
        for label in scenarios
        if (missing := sorted(set(config.exp.seeds) - seeds_of.get(label, set())))
    ]


def _values(group: RunGroup, metric: str) -> dict[int, float]:
    """Take one measure of every run, by seed."""
    return {run.seed: float(MEASURES[metric].read(run.summary)) for run in group.runs}


def compare_with_s0(groups: Sequence[RunGroup], config: ResolvedConfig) -> list[PairedResult]:
    """Compare every other scenario with S0 on the measures of ``stats.tested.exp1``.

    Args:
        groups: the runs of each scenario, complete by :func:`why_not_compared`.
        config: the experiment's config.

    Returns:
        One result per scenario and measure. A difference is the scenario minus S0.
    """
    [reference] = [group for group in groups if group.label == REFERENCE]
    comparisons = [
        Comparison(group.label, metric, _values(group, metric), _values(reference, metric))
        for group in groups
        if group is not reference
        for metric in config.stats.tested[EXPERIMENT]
    ]
    return compare_pairs(EXPERIMENT, comparisons, config.exp.seeds, config.stats)
