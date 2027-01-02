"""Experiment 1: the baseline under intermittent connectivity (RQ3, SO4(a); T-EXP-08).

The availability-blind baseline runs under every scenario of ``exp3.scenarios``, S0 to S4 with four
low-tier values, K = 10 and ten seeds: 8 conditions, 80 runs. Only the scenario differs (Ch3 3.5).

Its S0 runs give the reference threshold of the study (Eq 3.19), which every later experiment reads
from ``results/tau.json``::

    tau = 0.9 x (mean final validation balanced accuracy of the S0 runs)

With a mean of 0.70, tau is 0.9 x 0.70 = 0.63.
"""

from __future__ import annotations

import logging

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.bandwidth import require_bandwidth
from ambagai.experiments.catalog import Conclusion, Experiment, Results
from ambagai.experiments.planner import Condition
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import open_run
from ambagai.metrics.tau_file import TAU_FILE, tau_from_runs, write_tau

_LOG = logging.getLogger(__name__)

# The scenario in which every station is always online.
_FULL_AVAILABILITY = "S0"

# The fields of summary.json that the tables and figures of Experiments 1 and 3 read.
REPORTED_MEASURES = (
    "u", "min_u", "n_below_target", "tier_mean_u", "overall_test_ba", "station_test_ba",
    "station_ba_flags", "tier_mean_ba", "tier_gap_ba", "lowest10_mean_ba", "tier_n_flagged",
    "tier_recall", "mean_round_duration",
)  # fmt: skip


def scenario_condition(label: str) -> Condition:
    """Turn a scenario label into settings.

    Args:
        label: ``S2``, or ``S4@0.3`` for S4 with a low-tier chance of 0.3.

    Returns:
        The condition.
    """
    scenario, _, low_tier = label.partition("@")
    settings: dict[str, object] = {"availability.scenario": scenario}
    if low_tier:
        settings["availability.S4_low_tier_p"] = float(low_tier)
    return Condition(label, settings)


class Experiment1(Experiment):
    """The baseline under all eight scenario conditions."""

    hands_on = TAU_FILE
    leaves_open = "RQ3, tau, and with it every time to tau in Experiment 3"

    def needed_measures(self, config: ResolvedConfig) -> tuple[str, ...]:
        """Name what the tables and figures read."""
        return REPORTED_MEASURES

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List the scenarios."""
        require_bandwidth(config)
        return [scenario_condition(label) for label in config.exp3.scenarios]

    def conclude(self, results: Results) -> Conclusion:
        """Write the threshold tau from the S0 runs, unless this is a trial.

        Every later experiment is measured against tau, so it comes from the full set only.
        """
        if results.why_trial:
            log_event(
                _LOG,
                "tau_skipped",
                "a trial gives no tau: " + "; ".join(results.why_trial),
                why_trial=list(results.why_trial),
            )
            return Conclusion(lines=["no tau: this is a trial, and tau needs the full set of runs"])
        reference = [
            open_run(job.folder)
            for job in results.jobs
            if job.condition.label == _FULL_AVAILABILITY
        ]
        config = results.config
        tau = tau_from_runs(reference, config.metrics.threshold_fraction, planned=config.exp.seeds)
        # Beside the experiments' own folders, because every one of them reads it.
        path = results.folder.parent / TAU_FILE
        write_tau(path, tau)
        return Conclusion(
            lines=[
                f"tau: {tau.tau:.4f} = {tau.fraction:g} x {tau.ba_base:.4f}, the mean of "
                f"{len(tau.seeds)} runs under {_FULL_AVAILABILITY}"
            ],
            files=[path],
        )
