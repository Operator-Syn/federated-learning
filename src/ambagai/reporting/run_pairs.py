"""Check that two approaches met the same conditions, before anything is paired (Ch3 3.4.2, 3.5.5).

A pair is one scenario and one seed, once with the adapted mechanism and once with the baseline. The
difference between the two is due to the mechanism only when everything else was the same: K, every
other setting, who was online in which round, how fast every station was, and the first model. The
plan makes sure of that, and here it is read again from what the runs left behind.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ambagai.availability.files import AVAILABILITY_FILE
from ambagai.config.changes import hash_differences
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.shared_conditions import first_model_hash
from ambagai.reporting.run_groups import GroupError, RunGroup
from ambagai.timing.round_noise_files import ROUND_TIMES_FILE
from ambagai.timing.timing_file import TIMING_FILENAME

_LOG = logging.getLogger(__name__)

# The only settings that may differ: which mechanism selects, and the values it has.
_MAY_DIFFER = "selection."


@dataclass(frozen=True)
class PairedGroup:
    """One scenario with both approaches, one run of each per seed.

    Attributes:
        scenario: its short name.
        baseline: the baseline's runs.
        adapted: the adapted mechanism's runs, in the same order of seeds.
    """

    scenario: str
    baseline: RunGroup
    adapted: RunGroup

    @property
    def runs(self) -> list[FinishedRun]:
        """Every run of the scenario."""
        return [*self.baseline.runs, *self.adapted.runs]


# ----------------------------------------------------------------------------- what one pair shares
def _setting_that_differs(one: FinishedRun, other: FinishedRun) -> str:
    """Name a setting beside the selection that is not the same, K among them, or nothing."""
    for key, (left, right) in hash_differences(one.config, other.config).items():
        if not key.startswith(_MAY_DIFFER):
            return f"{key} is {left} and {right}"
    return ""


def _availability_that_differs(one: FinishedRun, other: FinishedRun) -> str:
    """Say so when other stations were online, or nothing."""
    left, right = (
        np.load(run.folder / AVAILABILITY_FILE, allow_pickle=False) for run in (one, other)
    )
    return "" if np.array_equal(left, right) else "other stations were online"


def _timing_that_differs(one: FinishedRun, other: FinishedRun) -> str:
    """Name a time that is not the same: speeds, bandwidths, station times or the deadline."""
    left, right = (
        json.loads((run.folder / TIMING_FILENAME).read_text(encoding="utf-8"))
        for run in (one, other)
    )
    differing = [name for name in left if left[name] != right.get(name)]
    return f"the station times differ ({', '.join(differing)})" if differing else ""


def _round_times_that_differ(one: FinishedRun, other: FinishedRun) -> str:
    """Say so when the stations were slow in other rounds, or nothing.

    Only the two sensitivity runs with changing speeds have times for every round. With fixed speeds
    the station times say it all.
    """
    left, right = (run.folder / ROUND_TIMES_FILE for run in (one, other))
    if not (left.is_file() or right.is_file()):
        return ""
    same = (
        left.is_file()
        and right.is_file()
        and np.array_equal(np.load(left, allow_pickle=False), np.load(right, allow_pickle=False))
    )
    return "" if same else "the stations were slow in other rounds"


def _first_model_that_differs(one: FinishedRun, other: FinishedRun) -> str:
    """Say so when the two runs started from other weights, or nothing."""
    left, right = first_model_hash(one.folder), first_model_hash(other.folder)
    # Without a log the seed and the settings, which were compared, still fix the first weights.
    return "they started from different models" if left and right and left != right else ""


_COMPARED = (
    _setting_that_differs,
    _availability_that_differs,
    _timing_that_differs,
    _round_times_that_differ,
    _first_model_that_differs,
)


def _check_pair(scenario: str, baseline: FinishedRun, adapted: FinishedRun) -> None:
    """Stop when two runs of one seed did not meet the same conditions.

    Args:
        scenario: the scenario's name.
        baseline: the baseline's run.
        adapted: the other one.

    Raises:
        GroupError: naming what differs.
    """
    for compare in _COMPARED:
        problem = compare(baseline, adapted)
        if problem:
            raise GroupError(
                f"{scenario}, seed {baseline.seed}: the baseline and {adapted.condition_id} cannot "
                f"be compared, {problem}"
            )


# ------------------------------------------------------------------------------------ all the pairs
def _only(group: RunGroup, seeds: Sequence[int]) -> RunGroup:
    """Keep the runs of some seeds; the others count as missing."""
    runs = [run for run in group.runs if run.seed in seeds]
    left_out = [run.seed for run in group.runs if run.seed not in seeds]
    return RunGroup(group.label, runs, sorted([*group.missing_seeds, *left_out]))


def _pair(scenario: str, baseline: RunGroup, adapted: RunGroup) -> PairedGroup | None:
    """Pair one scenario by seed.

    Args:
        scenario: its name.
        baseline: the baseline's runs.
        adapted: the adapted mechanism's.

    Returns:
        The runs of the seeds that both have, or None when there is no such seed.
    """
    seeds = [run.seed for run in baseline.runs if run.seed in {r.seed for r in adapted.runs}]
    if not seeds:
        return None
    pair = PairedGroup(scenario, _only(baseline, seeds), _only(adapted, seeds))
    for one, other in zip(pair.baseline.runs, pair.adapted.runs, strict=True):
        _check_pair(scenario, one, other)
    return pair


def pair_groups(
    scenarios: Sequence[str], names: Sequence[tuple[str, str]], groups: Sequence[RunGroup]
) -> list[PairedGroup]:
    """Pair every scenario of an experiment.

    Args:
        scenarios: the scenarios' names.
        names: for each scenario the labels of the baseline's group and the adapted mechanism's.
        groups: the groups that have a run.

    Returns:
        The scenarios in which at least one seed has both runs.

    Raises:
        GroupError: when a pair did not meet the same conditions, or there is no pair at all.
    """
    by_label = {group.label: group for group in groups}
    empty = RunGroup("", [], [])
    found = {
        scenario: _pair(scenario, by_label.get(first, empty), by_label.get(second, empty))
        for scenario, (first, second) in zip(scenarios, names, strict=True)
    }
    pairs = [pair for pair in found.values() if pair is not None]
    if not pairs:
        raise GroupError("no seed has both a finished run of the baseline and of the mechanism")
    without = [scenario for scenario, pair in found.items() if pair is None]
    log_event(
        _LOG,
        "pairs_checked",
        f"{sum(len(pair.baseline.runs) for pair in pairs)} pairs met the same conditions: K and "
        "the other settings, who was online, the station times and the first model"
        + (f"; no pair in {', '.join(without)}" if without else ""),
        level=logging.WARNING if without else logging.INFO,
        seeds={pair.scenario: [run.seed for run in pair.baseline.runs] for pair in pairs},
        without_a_pair=without,
    )
    return pairs
