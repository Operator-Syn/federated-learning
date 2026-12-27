"""The T pilot: are 150 rounds enough? (Ch3 3.4.10, T-EXP-03).

Ch3: "Pilot runs under scenario S0 ... confirm this value, and T is raised if validation balanced
accuracy is still rising at round 150." The baseline runs with the tuned settings and ten seeds. The
score of every round is averaged over the seeds, and ``exp.pilot_rule`` (``ASSUMPTION``) compares
the end of that curve with a stretch shortly before it::

    rise = mean(rounds T - 9 to T) - mean(rounds T - 24 to T - 15)

With T = 150 these are rounds 141 to 150 against rounds 126 to 135. If the first mean is 0.712 and
the second 0.704, the rise is 0.008, which is more than 0.005: the score still rises and the pilot
runs again with the next T of the list.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.config.schema import PilotRule, ResolvedConfig
from ambagai.experiments.bandwidth import require_bandwidth
from ambagai.experiments.catalog import Conclusion, Experiment, Results
from ambagai.experiments.planner import Condition, Job
from ambagai.experiments.scores import score_curve
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import open_run
from ambagai.reporting.tables import write_table

_LOG = logging.getLogger(__name__)

_DIGITS = 12


@dataclass(frozen=True)
class Rise:
    """How the validation score moved at the end of the runs with one T.

    Attributes:
        rounds: T.
        earlier: the mean score over the earlier stretch, averaged over the seeds.
        last: the mean score over the last rounds.
        by_seed: ``last - earlier`` of every single seed, for information.
        min_rise: the largest difference that does not count as rising.
    """

    rounds: int
    earlier: float
    last: float
    by_seed: dict[int, float]
    min_rise: float

    @property
    def rise(self) -> float:
        """How much higher the end is."""
        return self.last - self.earlier

    @property
    def still_rising(self) -> bool:
        """What the rule says."""
        # Rounded, because 0.505 - 0.5 is a little more than 0.005 for a computer.
        return round(self.rise, _DIGITS) > self.min_rise


def end_means(curve: NDArray[np.float64], rule: PilotRule) -> tuple[float, float]:
    """Average a curve over the two stretches that the rule compares.

    Args:
        curve: one score per round.
        rule: ``exp.pilot_rule``.

    Returns:
        The mean of the earlier stretch and the mean of the last rounds.
    """
    n, apart = rule.averaged_rounds, rule.rounds_apart
    end = len(curve)
    return (
        float(np.nanmean(curve[end - apart - n : end - apart])),
        float(np.nanmean(curve[end - n : end])),
    )


def measure_rise(jobs: Sequence[Job], rule: PilotRule) -> Rise:
    """Apply the rule to the runs with one T.

    Args:
        jobs: the runs, one per seed, all finished.
        rule: ``exp.pilot_rule``.

    Returns:
        The rise at the end of their mean curve.
    """
    means = {job.seed: end_means(score_curve(job.folder), rule) for job in jobs}
    # The mean over seeds of each stretch is the same as the stretch's mean on the mean curve.
    earlier, last = np.mean(list(means.values()), axis=0).tolist()
    by_seed = {seed: end - before for seed, (before, end) in means.items()}
    return Rise(jobs[0].config.fl.T, earlier, last, by_seed, rule.min_rise)


def _by_rounds(jobs: Sequence[Job]) -> dict[int, list[Job]]:
    """Group the runs by their T, the smallest first."""
    groups: dict[int, list[Job]] = {}
    for job in sorted(jobs, key=lambda job: (job.config.fl.T, job.seed)):
        groups.setdefault(job.config.fl.T, []).append(job)
    return groups


def _log_rise(measured: Rise) -> None:
    """Log what the rule compared and what it says."""
    verdict = "still rising" if measured.still_rising else "no longer rising"
    log_event(
        _LOG,
        "rise_measured",
        f"T = {measured.rounds}: the validation score is {verdict} at the end ({measured.rise:+.4f}"
        f", a rise is more than {measured.min_rise:g})",
        rounds=measured.rounds,
        earlier_mean=measured.earlier,
        last_mean=measured.last,
        rise=measured.rise,
        min_rise=measured.min_rise,
        still_rising=measured.still_rising,
        rise_by_seed={str(seed): value for seed, value in measured.by_seed.items()},
    )


def _rounds_condition(rounds: int) -> Condition:
    """Describe the baseline under S0 with a number of rounds."""
    return Condition(f"T {rounds}", {"fl.T": rounds})


def rise_table(measured: Sequence[Rise]) -> pd.DataFrame:
    """Lay out T-pilot: one row per T.

    Args:
        measured: the rises, the smallest T first.

    Returns:
        The table.
    """
    return pd.DataFrame(
        {
            "T": one.rounds,
            "val_ba_earlier": one.earlier,
            "val_ba_last": one.last,
            "rise": one.rise,
            "seeds_that_rise": sum(value > one.min_rise for value in one.by_seed.values()),
            "seeds": len(one.by_seed),
            "still_rising": one.still_rising,
        }
        for one in measured
    )


class RoundsPilot(Experiment):
    """The baseline under S0 with ten seeds, with more rounds as long as its score rises."""

    decision_title = "Number of training rounds confirmed by the T pilot"

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """Start with the first T of the list."""
        require_bandwidth(config)
        return [_rounds_condition(config.exp.pilot_rule.rounds_to_try[0])]

    def follow_up(self, config: ResolvedConfig, jobs: Sequence[Job]) -> list[Condition]:
        """Go on with the next T while the score still rises and there is a next one."""
        rule = config.exp.pilot_rule
        rounds, last_jobs = list(_by_rounds(jobs).items())[-1]
        measured = measure_rise(last_jobs, rule)
        _log_rise(measured)
        longer = [t for t in rule.rounds_to_try if t > rounds]
        return [_rounds_condition(longer[0])] if measured.still_rising and longer else []

    def conclude(self, results: Results) -> Conclusion:
        """Write T-pilot and fix the first T whose score no longer rises."""
        jobs, rule = results.jobs, results.config.exp.pilot_rule
        measured = [measure_rise(group, rule) for group in _by_rounds(jobs).values()]
        table = write_table(
            results.tables,
            "T-pilot",
            rise_table(measured),
            title="T pilot: validation balanced accuracy at the end of the baseline's runs, S0",
            runs=[open_run(job.folder) for job in jobs],
            why_trial=results.why_trial,
        )
        return _conclusion(measured, len(jobs), [table])


def _conclusion(measured: Sequence[Rise], runs: int, files: list[Path]) -> Conclusion:
    """Say which T follows from the pilot, or that none does.

    Args:
        measured: the rise at every T that was tried.
        runs: how many runs there were.
        files: the written tables.

    Returns:
        The conclusion; it fixes no T when the score still rises at the last one.
    """
    last = measured[-1]
    lines = [
        f"T = {one.rounds}: {one.earlier:.4f} before, {one.last:.4f} at the end, "
        f"{one.rise:+.4f}: {'still rising' if one.still_rising else 'no longer rising'}"
        for one in measured
    ]
    if last.still_rising:
        lines.append(f"no T is chosen: the score still rises at the last one tried, {last.rounds}")
        return Conclusion(lines, files=files)
    evidence = [
        f"- **Rule:** raise T while the mean validation score of the last rounds is more than "
        f"{last.min_rise:g} above that of the stretch before (`exp.pilot_rule`, an assumption; Ch3 "
        "3.4.10 asks whether the score is still rising).",
        *[f"- **Measured:** {line}." for line in lines],
        "- **Decided by:** the rule above",
        f"- **Supporting runs:** `ambagai exp pilot`, {runs} runs of the baseline under S0; table "
        "T-pilot",
    ]
    return Conclusion(lines, {"fl.T": last.rounds}, evidence, files)
