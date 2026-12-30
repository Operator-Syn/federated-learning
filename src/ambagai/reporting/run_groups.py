"""Sort finished runs by what they tried, so that only runs that belong together are averaged.

A group is one line of a table or one panel of a figure: the same settings, one run per seed. Every
run is put where its config hash says. A run with other settings or another seed is left out, and
the log names it.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ambagai.config.changes import hash_differences
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun

_LOG = logging.getLogger(__name__)


class GroupError(ValueError):
    """The runs cannot be put side by side. The message says why and what to do."""


@dataclass(frozen=True)
class RunGroup:
    """The runs of one condition.

    Attributes:
        label: its short name, for example ``S4@0.3``.
        runs: its runs in the order of the seeds, at least one.
        missing_seeds: the seeds that have no finished run yet.
    """

    label: str
    runs: list[FinishedRun]
    missing_seeds: list[int]


def _name(run: FinishedRun) -> str:
    """Name a run by its condition and seed."""
    return f"{run.condition_id}/seed_{run.seed}"


def pick_runs(
    label: str, config: ResolvedConfig, seeds: Sequence[int], runs: Sequence[FinishedRun]
) -> RunGroup:
    """Take the runs with the wanted settings, one per seed.

    Args:
        label: the group's name.
        config: its settings.
        seeds: the seeds it should have.
        runs: every finished run.

    Returns:
        The group; its list of runs can still be empty.
    """
    wanted = config.config_hash()
    by_seed = {run.seed: run for run in runs if run.config_hash == wanted}
    return RunGroup(
        label=label,
        runs=[by_seed[seed] for seed in seeds if seed in by_seed],
        missing_seeds=[seed for seed in seeds if seed not in by_seed],
    )


def _nothing_fits(expected: Mapping[str, ResolvedConfig], runs: Sequence[FinishedRun]) -> str:
    """Say why no run could be used, with the settings that differ when there are runs.

    Args:
        expected: the config of every group.
        runs: every finished run.

    Returns:
        The message.
    """
    if not runs:
        return "there are no finished runs yet"
    differences = [hash_differences(config, runs[0].config).items() for config in expected.values()]
    closest = min(differences, key=len)
    text = ", ".join(f"{key} is {found} instead of {wanted}" for key, (wanted, found) in closest)
    return (
        f"none of the {len(runs)} finished runs has these settings and seeds. In {_name(runs[0])}, "
        f"{text or 'only the seed differs'}. Repeat a setting that was changed for the runs with "
        "--set"
    )


def group_runs(
    expected: Mapping[str, ResolvedConfig], seeds: Sequence[int], runs: Sequence[FinishedRun]
) -> list[RunGroup]:
    """Put every run into the group with its settings.

    Args:
        expected: the config of every group, by its short name.
        seeds: the seeds each group should have.
        runs: every finished run of the experiment.

    Returns:
        The groups that have a run, in the given order.

    Raises:
        GroupError: when no run fits, or two runs read different data.
    """
    groups = [pick_runs(label, config, seeds, runs) for label, config in expected.items()]
    used = [run for group in groups for run in group.runs]
    if not used:
        raise GroupError(_nothing_fits(expected, runs))
    others = [run for run in used if run.data_hashes != used[0].data_hashes]
    if others:
        raise GroupError(
            f"{_name(used[0])} and {_name(others[0])} read different builds of the prepared data, "
            "so their numbers cannot be compared; do the older runs again"
        )
    left_out = [_name(run) for run in runs if run not in used]
    missing = {group.label: group.missing_seeds for group in groups if group.missing_seeds}
    log_event(
        _LOG,
        "runs_grouped",
        f"use {len(used)} runs"
        + (f"; {sum(map(len, missing.values()))} planned ones are missing" if missing else "")
        + (f"; left out {len(left_out)} with other settings or seeds" if left_out else ""),
        level=logging.WARNING if missing or left_out else logging.INFO,
        used={group.label: [_name(run) for run in group.runs] for group in groups},
        missing_seeds=missing,
        left_out=left_out,
    )
    return [group for group in groups if group.runs]
