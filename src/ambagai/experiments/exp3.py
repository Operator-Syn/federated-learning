"""Experiment 3: the adapted mechanism against the baseline (RQ5, SO4(c); T-EXP-10).

Both approaches run in every scenario of ``exp3.scenarios`` with every seed: 8 x 2 x 10 = 160 runs.
The adapted mechanism is the one Experiment 2 chose, or the one given by hand
(:mod:`ambagai.experiments.adapted_setup`). The baseline selects the same number of stations, K, and
nothing else differs between the two (Ch3 3.4.2 and 3.5).

Experiment 1 has already done the baseline's 80 runs at its own K, 10. They count here when that K
is the chosen one and every other setting is the same too. With any other K the baseline runs again.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.adapted_setup import (
    RUN_KEYS,
    AdaptedSetup,
    choice_for,
    given_as_run_setting,
    setup_of,
)
from ambagai.experiments.bandwidth import require_bandwidth
from ambagai.experiments.catalog import Conclusion, Experiment, Results
from ambagai.experiments.exp1 import REPORTED_MEASURES, scenario_condition
from ambagai.experiments.planner import Condition
from ambagai.logging.finished_run import open_run

BASELINE = "baseline_fedavg"
# The experiment whose baseline runs can be used again.
_FIRST = "exp1"


def condition_label(scenario: str, mechanism: str) -> str:
    """Name a condition for a reader: ``S4@0.3, rbcs_f`` or ``S4@0.3, baseline``."""
    return f"{scenario}, {'baseline' if mechanism == BASELINE else mechanism}"


def condition_of(scenario: str, mechanism: str, setup: AdaptedSetup, used_again: str) -> Condition:
    """Describe one approach in one scenario.

    Args:
        scenario: as in ``exp3.scenarios``.
        mechanism: the mechanism of the setup, or the baseline.
        setup: the K and the floor of both. The baseline has no floor and ignores that one.
        used_again: the experiment whose finished runs count, or nothing.

    Returns:
        The condition.
    """
    settings = {
        **scenario_condition(scenario).settings,
        RUN_KEYS["mechanism"]: mechanism,
        RUN_KEYS["K"]: setup.K,
        RUN_KEYS["rho"]: setup.rho,
    }
    return Condition(condition_label(scenario, mechanism), settings, used_again)


def baseline_source(setup: AdaptedSetup) -> str:
    """Say which other experiment has baseline runs that can count here.

    Args:
        setup: the setup of Experiment 3.

    Returns:
        ``exp1`` when its K is the chosen one, otherwise nothing. Whether the other settings are the
        same too is seen from the config hash of each run.
    """
    return _FIRST if setup.K == load_config(_FIRST).fl.K else ""


def compared_conditions(
    scenarios: Sequence[str], setup: AdaptedSetup, baseline_from: str | None = None
) -> list[Condition]:
    """List both approaches in every scenario, the baseline first.

    Args:
        scenarios: the scenarios.
        setup: the adapted mechanism with its K and floor.
        baseline_from: another experiment whose finished baseline runs count, or an empty text for
            none. By default :func:`baseline_source` decides.

    Returns:
        Two conditions per scenario.
    """
    source = baseline_source(setup) if baseline_from is None else baseline_from
    return [
        condition
        for scenario in scenarios
        for condition in (
            condition_of(scenario, BASELINE, setup, source),
            condition_of(scenario, setup.mechanism, setup, ""),
        )
    ]


class Experiment3(Experiment):
    """The adapted mechanism and the baseline in all eight scenario conditions."""

    # Also its folder of runs and results, its YAML and its report. A sensitivity run has its own.
    name = "exp3"
    leaves_open = "RQ5: whether the adapted mechanism outperforms the baseline"
    other_names = tuple(RUN_KEYS.values())

    def as_meant(self, given: Mapping[str, object]) -> Mapping[str, object]:
        """Take a mechanism, K or floor under its usual name as one of ``exp3.adapted``."""
        return given_as_run_setting(given)

    def settings_from_before(self, config: ResolvedConfig, root: Path) -> Mapping[str, object]:
        """Take what the user left open in ``exp3.adapted`` from Experiment 2."""
        return choice_for(config, root)

    def why_trial(self, config: ResolvedConfig) -> list[str]:
        """Say when the adapted mechanism is not the choice of Experiment 2."""
        given = config.exp3.adapted.model_dump(exclude_none=True)
        return [f"exp3.adapted.{part} = {value} was given by hand" for part, value in given.items()]

    def trial_name(self, config: ResolvedConfig) -> str:
        """Name the mechanism with its K and floor, so trials of several stay apart."""
        return setup_of(config.exp3.adapted, config.exp3.adapted).name

    def needed_measures(self, config: ResolvedConfig) -> tuple[str, ...]:
        """Name what the tables and figures read, with what the floor did where there is one."""
        with_a_floor = ("floor_slot_share", "n_below_rho") if config.effective_rho else ()
        return (*REPORTED_MEASURES, *with_a_floor)

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List both approaches in every scenario."""
        require_bandwidth(config)
        setup = setup_of(config.exp3.adapted, config.exp3.adapted)
        return compared_conditions(config.exp3.scenarios, setup)

    def conclude(self, results: Results) -> Conclusion:
        """Write the report, so that one command leads from the plan to the tables and figures."""
        # Imported here because the report asks this module which conditions there are.
        from ambagai.reporting.catalog import ReportInput, write_report

        again = sum(job.experiment != self.name for job in results.jobs)
        data = ReportInput(
            own=load_config(self.name),
            config=results.config,
            conditions={job.condition.label: job.config for job in results.jobs},
            runs=[open_run(job.folder) for job in results.jobs],
            from_before=results.from_before,
            results=results.shared_folder,
        )
        return Conclusion(
            lines=[
                f"{len(results.jobs)} runs are finished"
                + (f", {again} of them from Experiment 1" if again else "")
            ],
            files=write_report(self.name, results.shared_folder / self.name, data),
        )
