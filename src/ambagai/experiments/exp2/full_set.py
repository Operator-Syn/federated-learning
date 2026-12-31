"""Hold a stored choice against the full Experiment 2, before anything is built on it.

A file can agree with itself and still be no result: a trial without its mark, a part of the grid,
fewer seeds, other targets. This module compares it with the experiment's own settings, which it
reads from ``configs/`` and not from the file.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from ambagai.config.loader import load_config
from ambagai.config.schema import Exp2Config
from ambagai.experiments.exp2.grid import Cell, planned_cells
from ambagai.experiments.planner import as_overrides
from ambagai.reporting.trial import is_without_effect

EXPERIMENT = "exp2"
# The parts of ``exp2`` that decide between the same runs.
_RULE = ("participation_target", "participation_target_fallback", "feasible_if", "max_extensions")
# One value for each seed in every stored configuration.
_PER_SEED = ("val_ba", "lowest_u", "floor_slot_share")

Record = Mapping[str, Any]


def cell_in(record: Record) -> Cell:
    """Return which configuration a stored record is about."""
    return Cell(record["mechanism"], record["K"], record["rho"])


def broken_floors(records: Sequence[Record]) -> list[str]:
    """Name the configurations in which the floor broke its own rule.

    The experiment chooses nothing from such runs, so a file with one was not written by it.

    Args:
        records: the stored configurations.

    Returns:
        Their names.
    """
    return [cell_in(record).label for record in records if record["floor_violations"] != 0]


def _other_rules(used: Exp2Config, own: Exp2Config) -> list[str]:
    """Say which settings of the rule are not the experiment's own."""
    return [
        f"exp2.{name} is {getattr(used, name)} instead of {getattr(own, name)}"
        for name in _RULE
        if getattr(used, name) != getattr(own, name)
    ]


def _other_grid(records: Sequence[Record], own: Exp2Config) -> list[str]:
    """Say how the configurations differ from the planned ones, those past the edge aside."""
    found = Counter(cell_in(record) for record in records if not record["past_the_edge"])
    planned = Counter(planned_cells(own))
    lacking, extra = (planned - found).total(), (found - planned).total()
    return [
        *(
            [f"{lacking} of the {planned.total()} planned configurations are missing"]
            * bool(lacking)
        ),
        *([f"{extra} configurations are not in the plan"] * bool(extra)),
    ]


def _other_seeds(records: Sequence[Record], seeds: Sequence[int]) -> list[str]:
    """Name the configurations without exactly the planned seeds, each with all its values."""
    wrong = [
        cell_in(record).label
        for record in records
        if sorted(record["seeds"]) != sorted(seeds)
        or any(len(record[name]) != len(seeds) for name in _PER_SEED)
    ]
    return [f"{len(wrong)} configurations do not have the {len(seeds)} planned seeds"] * bool(wrong)


def _other_settings(records: Sequence[Record], without_effect: Mapping[str, Any]) -> list[str]:
    """Count the configurations whose runs had other settings, such as fewer rounds.

    The hash of a run is made from all of its settings, so it is worked out again from the
    experiment's own and the ones that change no number.
    """
    changed = [key for key in without_effect if not is_without_effect(key)]
    if changed:
        return [f"its runs were made with another {', '.join(changed)}"]
    more = as_overrides(without_effect)
    wrong = [
        cell_in(record).label
        for record in records
        if record["config_hash"]
        != load_config(
            EXPERIMENT, overrides=[*more, *as_overrides(cell_in(record).settings)]
        ).config_hash()
    ]
    return [f"the runs of {len(wrong)} configurations had other settings"] * bool(wrong)


def why_not_full(
    used: Exp2Config, records: Sequence[Record], without_effect: Mapping[str, Any]
) -> list[str]:
    """List what keeps a stored choice from being the one of the full experiment.

    Args:
        used: the rule as the file states it.
        records: the stored configurations.
        without_effect: the settings of the runs that are not the experiment's own and, as the file
            says, change no number, such as the engine.

    Returns:
        One reason each; empty when the file has every planned configuration with every planned
        seed, made with the experiment's own settings and judged by its own rule.
    """
    own = load_config(EXPERIMENT)
    return [
        *_other_rules(used, own.exp2),
        *_other_grid(records, own.exp2),
        *_other_seeds(records, own.exp.seeds),
        *_other_settings(records, without_effect),
    ]
