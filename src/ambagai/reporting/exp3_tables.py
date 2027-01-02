"""The rows of Experiment 3's tables: the adapted mechanism beside the baseline (RQ5).

``T-exp3`` has one row per scenario and measure with both means, their difference and the test.
``T-exp3-verdict`` has one row per scenario with the outperform rule. ``T-exp3-measures`` and
``T-exp3-tiers`` have what Experiment 1's two tables have, once for each approach.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.finished_run import FinishedRun
from ambagai.metrics.threshold import ThresholdTime
from ambagai.reporting.exp1_tables import scenario_rows, tier_rows
from ambagai.reporting.interval_cells import Row
from ambagai.reporting.looks import approach_name
from ambagai.reporting.paired_table import paired_rows
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.run_pairs import PairedGroup
from ambagai.reporting.tau_times import TIME, TauTimes
from ambagai.stats.ci import MeanInterval, mean_interval
from ambagai.stats.compare import CANNOT_DECIDE, PairedResult, compare_pairs
from ambagai.stats.measures import MEASURES
from ambagai.stats.outperform import ACCURACY, PARTICIPATION, Verdict, outperform
from ambagai.stats.pairs import Comparison

# The name that stats.tested has for this experiment.
EXPERIMENT = "exp3"
# What Ch3 3.5 compares, the two measures of the outperform rule first. Which of them get a p value
# is in the settings, stats.tested.
COMPARED = (PARTICIPATION, ACCURACY, "low_tier_mean_ba", TIME, "mean_round_duration")


# --------------------------------------------------------------------------- one approach at a time
def _mean_time(times: Sequence[ThresholdTime], method: str) -> MeanInterval | None:
    """Average the times of the runs that reached tau, or return None when none did."""
    reached = [time.time for time in times if time.time is not None]
    return mean_interval(reached, method) if reached else None


def _tau_cells(runs: Sequence[FinishedRun], tau: TauTimes, method: str) -> Row:
    """Say how long the runs took to reach tau and how many did; no cells without tau."""
    if tau.tau is None:
        return {}
    times = [tau.of(run) for run in runs]
    reached = sum(time.reached for time in times)
    return {
        "Time to tau": _mean_time(times, method),
        "Runs that reached tau": f"{reached} of {len(times)}",
    }


def _floor_cells(runs: Sequence[FinishedRun], method: str) -> Row:
    """Say what the floor did; empty cells for an approach without one."""
    fields = {
        "Places given by the floor": "floor_slot_share",
        "Stations with u below the floor": "n_below_rho",
    }
    values = {name: [run.summary[field] for run in runs] for name, field in fields.items()}
    return {
        name: None if None in found else mean_interval(found, method)
        for name, found in values.items()
    }


def _of_both(pairs: Sequence[PairedGroup], rows: Callable[[RunGroup], list[Row]]) -> list[Row]:
    """Build the rows of the baseline and of the adapted mechanism in every scenario.

    Args:
        pairs: the scenarios.
        rows: builds the rows of one approach in one scenario.

    Returns:
        The rows with the scenario and the approach in front.
    """
    return [
        {"Scenario": pair.scenario, "Approach": _name(group)}
        | {name: cell for name, cell in row.items() if name != "Scenario"}
        for pair in pairs
        for group in (pair.baseline, pair.adapted)
        for row in rows(group)
    ]


def _name(group: RunGroup) -> str:
    """Name the approach of some runs for a reader."""
    return approach_name(group.runs[0].config.selection.mechanism)


def measure_rows(pairs: Sequence[PairedGroup], config: ResolvedConfig, tau: TauTimes) -> list[Row]:
    """Build T-exp3-measures.

    Args:
        pairs: both approaches in each scenario.
        config: the experiment's config.
        tau: when each run reached tau.

    Returns:
        Two rows per scenario.
    """
    target, method = config.exp2.participation_target, config.stats.ci

    def rows(group: RunGroup) -> list[Row]:
        """Add the time to tau and the floor to the row that Experiment 1 has."""
        [row] = scenario_rows([group], target, method)
        return [row | _tau_cells(group.runs, tau, method) | _floor_cells(group.runs, method)]

    return _of_both(pairs, rows)


def both_tier_rows(pairs: Sequence[PairedGroup], method: str) -> list[Row]:
    """Build T-exp3-tiers.

    Args:
        pairs: both approaches in each scenario.
        method: ``stats.ci``.

    Returns:
        Six rows per scenario: three tiers for each approach.
    """
    return _of_both(pairs, lambda group: tier_rows([group], method))


# ----------------------------------------------------------------------------- one beside the other
def compared_measures(config: ResolvedConfig, tau: TauTimes) -> list[str]:
    """List what is compared, with everything that the settings want tested.

    Args:
        config: the experiment's config.
        tau: without it there is no time to compare.

    Returns:
        Names of :data:`ambagai.stats.measures.MEASURES`.
    """
    wanted = dict.fromkeys([*COMPARED, *config.stats.tested.get(EXPERIMENT, [])])
    return [name for name in wanted if name != TIME or tau.tau is not None]


def why_not_compared(
    pairs: Sequence[PairedGroup], config: ResolvedConfig, tau: TauTimes
) -> list[str]:
    """List what is missing before the approaches can be compared.

    A part of the comparisons is never tested: fewer tests are corrected less, so the p values of a
    half-finished experiment would look better than those of the finished one.

    Args:
        pairs: both approaches in each scenario.
        config: the experiment's config, with its scenarios and seeds.
        tau: when each run reached tau.

    Returns:
        One reason per line; empty when every comparison can be made.
    """
    seeds_of = {pair.scenario: {run.seed for run in pair.baseline.runs} for pair in pairs}
    missing = [
        f"{scenario} lacks a run of the baseline or of the mechanism for seeds {lacking}"
        for scenario in config.exp3.scenarios
        if (lacking := sorted(set(config.exp.seeds) - seeds_of.get(scenario, set())))
    ]
    if EXPERIMENT not in config.stats.tested:
        missing.append(f"stats.tested has no line for {EXPERIMENT}")
    elif TIME in config.stats.tested[EXPERIMENT] and tau.tau is None:
        missing.append(f"stats.tested asks for the time to tau, and {tau.why_open}")
    return missing


def measured_values(group: RunGroup, metric: str, tau: TauTimes) -> dict[int, float | None]:
    """Take one measure of every run.

    Args:
        group: the runs of one approach in one scenario.
        metric: the measure.
        tau: when each run reached tau.

    Returns:
        Its value by seed. A run that never reached tau has no time.
    """
    if metric == TIME:
        return {run.seed: tau.of(run).time for run in group.runs}
    return {run.seed: float(MEASURES[metric].read(run.summary)) for run in group.runs}


def compare_approaches(
    pairs: Sequence[PairedGroup], config: ResolvedConfig, tau: TauTimes
) -> list[PairedResult]:
    """Compare the adapted mechanism with the baseline on every measure in every scenario.

    Args:
        pairs: both approaches, complete by :func:`why_not_compared`.
        config: the experiment's config.
        tau: when each run reached tau.

    Returns:
        One result per scenario and measure. A difference is the mechanism minus the baseline.
    """
    comparisons = [
        Comparison(
            pair.scenario,
            metric,
            measured_values(pair.adapted, metric, tau),
            measured_values(pair.baseline, metric, tau),
        )
        for pair in pairs
        for metric in compared_measures(config, tau)
    ]
    # All in one call, because Holm's correction counts the tests of the whole experiment.
    return compare_pairs(EXPERIMENT, comparisons, config.exp.seeds, config.stats)


def verdicts(results: Sequence[PairedResult], config: ResolvedConfig) -> dict[str, Verdict]:
    """Judge every scenario with the outperform rule.

    Args:
        results: the comparisons.
        config: the experiment's config.

    Returns:
        A verdict per scenario; empty when ``stats.tested`` leaves out a measure of the rule.
    """
    if not {PARTICIPATION, ACCURACY} <= set(config.stats.tested[EXPERIMENT]):
        return {}
    scenarios = dict.fromkeys(one.scenario for one in results)
    return {scenario: outperform(scenario, results) for scenario in scenarios}


def verdict_word(verdict: Verdict | None) -> str:
    """Write a verdict for a reader. Too few seeds are no "no"."""
    if verdict is None:
        return "not tested"
    if not verdict.decidable:
        return CANNOT_DECIDE
    return "yes" if verdict.outperforms else "no"


def _side(group: RunGroup, metric: str, tau: TauTimes, method: str) -> MeanInterval | None:
    """Average one measure of one approach over the seeds that have it."""
    found = [value for value in measured_values(group, metric, tau).values() if value is not None]
    return mean_interval(found, method) if found else None


def comparison_rows(
    pairs: Sequence[PairedGroup],
    results: Sequence[PairedResult],
    judged: dict[str, Verdict],
    tau: TauTimes,
    method: str,
) -> list[Row]:
    """Build T-exp3.

    Args:
        pairs: both approaches in each scenario.
        results: the comparisons.
        judged: the verdict of every scenario.
        tau: when each run reached tau.
        method: ``stats.ci``.

    Returns:
        One row per comparison: both means, then what the test says, then the scenario's verdict.
    """
    by_scenario = {pair.scenario: pair for pair in pairs}
    rows: list[Row] = []
    for result, tested in zip(results, paired_rows(results), strict=True):
        pair = by_scenario[result.scenario]
        rows.append(
            {
                "Scenario": tested.pop("Scenario"),
                "Measure": tested.pop("Measure"),
                _name(pair.baseline): _side(pair.baseline, result.metric, tau, method),
                _name(pair.adapted): _side(pair.adapted, result.metric, tau, method),
                **tested,
                "Outperforms the baseline here": verdict_word(judged.get(result.scenario)),
            }
        )
    return rows


def verdict_rows(results: Sequence[PairedResult], judged: dict[str, Verdict]) -> list[Row]:
    """Build T-exp3-verdict.

    Args:
        results: the comparisons.
        judged: the verdict of every scenario.

    Returns:
        One row per scenario: the two halves of the rule and what follows.
    """
    found = {(one.scenario, one.metric): one for one in results}
    return [
        {
            "Scenario": scenario,
            "Lowest u, difference": found[scenario, PARTICIPATION].difference,
            "Lowest u": found[scenario, PARTICIPATION].outcome,
            "Test BA, difference": found[scenario, ACCURACY].difference,
            "Test BA": found[scenario, ACCURACY].outcome,
            "Outperforms the baseline": verdict_word(verdict),
        }
        for scenario, verdict in judged.items()
    ]


def sweep_sentence(judged: dict[str, Verdict]) -> str:
    """Say at which levels of S4 the two approaches come apart (Ch3 3.5, Experiment 3).

    Args:
        judged: the verdict of every scenario.

    Returns:
        One sentence; empty when no level of S4 was judged.
    """
    levels = {name.partition("@")[2]: one for name, one in judged.items() if "@" in name}
    if not levels:
        return ""
    if not all(one.decidable for one in levels.values()):
        return "Where the approaches come apart in S4 cannot be told from these runs."
    apart = [level for level, one in levels.items() if one.outperforms]
    where = f"at {', '.join(apart)}" if apart else "at none of them"
    return (
        f"In S4 the low tier is online in a share of {', '.join(levels)} of the rounds. The "
        f"mechanism outperforms the baseline {where}."
    )
