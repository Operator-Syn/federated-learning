"""Decide whether numbers are results or only a trial, and say why.

The rule: a table or figure is a result only when every planned run is there, with the experiment's
own settings after they were fixed, and no run had to go on without a station. Everything else is
written with the mark of :mod:`ambagai.reporting.origin` and into a folder of its own.

The seeds are settings too. Another list makes a trial, a longer one as well: a result that is not
significant yet can become so when seeds are added until it does, and nobody could tell from the
table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ambagai.config.changes import setting_differences
from ambagai.config.schema import ResolvedConfig
from ambagai.reporting.run_groups import RunGroup
from ambagai.timing.events import has_placeholder_bandwidth

# Settings that change how a run is done and recorded, and none of its numbers.
_WITHOUT_EFFECT = ("engine.", "log.")
# What Experiment 3 compares. That experiment itself says when it is not the choice of Experiment 2,
# and no other experiment reads it.
_SAID_BY_EXPERIMENT_3 = "exp3.adapted."
_SEEDS = "exp.seeds"
# Inside the result folder of the experiment.
TRIAL_FOLDER = "trial"


def _not_fixed_yet(config: ResolvedConfig) -> list[str]:
    """Return a reason while the bandwidth, the last setting to be fixed, is the placeholder."""
    if not has_placeholder_bandwidth(config.timing):
        return []
    return ["the model, its settings and the bandwidth are not fixed yet (tuning, M4)"]


def _same_seeds(key: str, wanted: Any, found: Any) -> bool:
    """Whether a changed setting is the experiment's own list of seeds in another order."""
    return key == _SEEDS and sorted(wanted) == sorted(found)


def changed_by_hand(own: ResolvedConfig, used: ResolvedConfig) -> list[str]:
    """List the settings that make an experiment a trial.

    ``ambagai exp`` and ``ambagai results report`` both decide with this function, so they never
    disagree about the same runs.

    Args:
        own: the experiment's own config, without anything given on the command line.
        used: the config of the runs.

    Returns:
        One reason for every setting that is not the experiment's own and can change a number.
    """
    return [
        f"{key} is {found}, and the experiment's own setting is {wanted}"
        for key, (wanted, found) in setting_differences(own, used).items()
        if not is_without_effect(key)
        and not key.startswith(_SAID_BY_EXPERIMENT_3)
        and not _same_seeds(key, wanted, found)
    ]


def _corrected_apart(own: ResolvedConfig) -> list[str]:
    """Return a reason when the project's own settings correct the tests of each measure apart.

    Ch3 3.5.5 corrects them together. Given with ``--set`` it is named by :func:`changed_by_hand`;
    this finds the setting where it was edited into ``configs/base.yaml``.
    """
    if own.stats.holm_family == "per_experiment":
        return []
    return [f"stats.holm_family is {own.stats.holm_family}, which departs from Ch3 3.5.5"]


def is_without_effect(key: str) -> bool:
    """Whether a setting changes only how a run is done and recorded, and none of its numbers.

    Args:
        key: its dotted name, for example ``engine.name``.

    Returns:
        True for the engine and the log.
    """
    return key.startswith(_WITHOUT_EFFECT)


def changed_without_effect(own: ResolvedConfig, used: ResolvedConfig) -> dict[str, Any]:
    """List the settings that differ and change no number.

    They make no trial, but some of them are part of a run's hash.

    Args:
        own: the experiment's own config, without anything given on the command line.
        used: the config of the runs.

    Returns:
        Dotted key to the value of the runs.
    """
    return {
        key: found
        for key, (_, found) in setting_differences(own, used).items()
        if is_without_effect(key)
    }


def _incomplete(labels: Sequence[str], n_seeds: int, groups: Mapping[str, RunGroup]) -> list[str]:
    """Return a reason for every condition without all of its seeds."""
    counts = {label: len(groups[label].runs) if label in groups else 0 for label in labels}
    return [
        f"{label} has {count} of {n_seeds} runs" for label, count in counts.items()
        if count < n_seeds
    ]  # fmt: skip


def _went_on_without_a_station(groups: Sequence[RunGroup]) -> list[str]:
    """Return a reason for every run that skipped a station, because it should be repeated."""
    return [
        f"{group.label}, seed {run.seed}, went on without a station that failed twice"
        for group in groups
        for run in group.runs
        if run.summary["has_skipped_trainings"]
    ]


def reasons_for_trial(
    own: ResolvedConfig,
    used: ResolvedConfig,
    labels: Sequence[str],
    groups: Sequence[RunGroup],
) -> list[str]:
    """List why the numbers of an experiment are not results yet.

    Args:
        own: the experiment's own config, without anything given on the command line.
        used: the config the runs were looked up with.
        labels: every condition of the experiment.
        groups: the runs that were found.

    Returns:
        One reason per line; empty when the numbers are results.
    """
    by_label = {group.label: group for group in groups}
    return [
        *_not_fixed_yet(used),
        *changed_by_hand(own, used),
        *_corrected_apart(own),
        *_incomplete(labels, len(used.exp.seeds), by_label),
        *_went_on_without_a_station(groups),
    ]
