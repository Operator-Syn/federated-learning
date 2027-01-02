"""Put the two approaches of Experiment 3 side by side, from the runs to the verdict (RQ5).

Everything that Experiment 3's tables say comes from here: the pairs, the time to tau, the paired
tests and the verdict of every scenario. The sensitivity runs repeat Experiment 3 with one change
(Ch3 3.5.5), so they go through the same function, and a number means the same in both.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ambagai.config.schema import AdaptedConfig, ResolvedConfig
from ambagai.experiments.adapted_setup import AdaptedSetup, setup_of
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.exp3 import BASELINE, condition_label
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.catalog import ReportInput
from ambagai.reporting.exp1_tables import check_fields
from ambagai.reporting.exp3_tables import (
    EXPERIMENT,
    compare_approaches,
    verdicts,
    why_not_compared,
)
from ambagai.reporting.run_groups import group_runs
from ambagai.reporting.run_pairs import PairedGroup, pair_groups
from ambagai.reporting.tau_times import TauTimes, find_tau_times
from ambagai.reporting.trial import reasons_for_trial
from ambagai.stats.compare import PairedResult
from ambagai.stats.outperform import Verdict


@dataclass(frozen=True)
class Compared:
    """Both approaches in every scenario, and what the comparison says.

    Attributes:
        setup: the adapted mechanism with its K and floor.
        config: the experiment's config with the settings that the user gave.
        pairs: both approaches in each scenario that has a pair.
        tau: when each run reached tau.
        why_trial: why the numbers are not results; empty when they are.
        missing: why nothing was compared; empty when it was.
        results: one result per scenario and measure, the mechanism minus the baseline. Empty while
            something is missing: a part of the comparisons is never tested.
        judged: the verdict of each scenario; empty as well, or when a measure of the rule is not
            tested.
    """

    setup: AdaptedSetup
    config: ResolvedConfig
    pairs: list[PairedGroup]
    tau: TauTimes
    why_trial: list[str]
    missing: list[str]
    results: list[PairedResult] = field(default_factory=list)
    judged: dict[str, Verdict] = field(default_factory=dict)

    @property
    def runs(self) -> list[FinishedRun]:
        """Every run that is in a pair."""
        return [run for pair in self.pairs for run in pair.runs]


def setup_behind(data: ReportInput) -> AdaptedSetup:
    """Say what the baseline is compared with, and which part of it was given by hand.

    Args:
        data: the settings and the runs.

    Returns:
        The mechanism with its K and floor.
    """
    given = data.config.exp3.adapted
    chosen = {key.rpartition(".")[2]: value for key, value in data.from_before.items()}
    complete = AdaptedConfig.model_validate(given.model_dump(exclude_none=True) | chosen)
    return setup_of(given, complete)


def compare_runs(data: ReportInput, experiment: str = EXPERIMENT) -> Compared:
    """Compare the adapted mechanism with the baseline in every scenario.

    Args:
        data: the settings and the finished runs.
        experiment: the experiment they belong to, which can have reasons of its own for a trial.

    Returns:
        The comparison. While runs are missing it has the pairs that are there, and no test.

    Raises:
        GroupError: when no run fits, or two runs of a pair did not meet the same conditions.
        FinishedRunError: when a run lacks a value that is needed.
        PairError: when the runs of a comparison cannot be paired.
    """
    config, setup = data.config, setup_behind(data)
    groups = group_runs(data.conditions, config.exp.seeds, data.runs)
    check_fields(groups)
    why_trial = [
        *reasons_for_trial(data.own, config, list(data.conditions), groups),
        *find_experiment(experiment).why_trial(config),
        *data.not_passed,
    ]
    scenarios = config.exp3.scenarios
    names = [
        (condition_label(one, BASELINE), condition_label(one, setup.mechanism)) for one in scenarios
    ]
    pairs = pair_groups(scenarios, names, groups)
    # Every run that fits, also one without its partner: tau can come from such a run.
    runs = [run for group in groups for run in group.runs]
    tau = find_tau_times(data.results, pairs[0].baseline.runs[0].config, runs)
    missing = why_not_compared(pairs, config, tau)
    if missing:
        return Compared(setup, config, pairs, tau, why_trial, missing)
    results = compare_approaches(pairs, config, tau)
    return Compared(
        setup, config, pairs, tau, why_trial, missing, results, verdicts(results, config)
    )
