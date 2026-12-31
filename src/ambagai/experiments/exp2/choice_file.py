"""Store what Experiment 2 chose, and read it back (``results/exp2_choice.json``).

Experiment 3 takes its mechanism, K and floor from this file. The file also holds what every
configuration measured, so :func:`read_choice` can apply the rule again and notice a file that was
changed by hand. It also holds the file against the plan of the full experiment
(:mod:`ambagai.experiments.exp2.full_set`)::

    chosen = read_choice(root / "results" / CHOICE_FILE)
    chosen.settings    # {"selection.mechanism": "f3ast", "fl.K": 10, "selection.floor.rho": 0.1}

No test score is in it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ambagai.config.schema import Exp2Config
from ambagai.experiments.exp2.choice import GridState, follow_edge
from ambagai.experiments.exp2.full_set import broken_floors, cell_in, why_not_full
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.logging.whole_files import write_whole

CHOICE_FILE = "exp2_choice.json"


class ChoiceFileError(ValueError):
    """There is no usable ``exp2_choice.json``. The message says what to do."""


@dataclass(frozen=True)
class StoredChoice:
    """The content of ``exp2_choice.json``.

    Attributes:
        trial: whether it comes from a trial and is no result.
        why_trial: the reasons.
        chosen: the winner with its scores, or None when no configuration was feasible.
        settings: the winner's settings, dotted key to value; empty without a winner.
        participation_target: the target that the winner reaches.
        is_fallback_target: whether that is the lower one, because nothing reached the first.
        targets: both targets, the first one first.
        feasible_if: ``exp2.feasible_if``.
        on_edge: whether the winner still lies on the edge of the grid.
        max_extensions: how many steps past the edge were allowed.
        added_past_the_edge: how many configurations were added there.
        best_of_each_mechanism: the best configuration of each mechanism, the winner's first.
        configurations: every configuration in the order of the rule.
        without_effect: the settings of the runs that are not the experiment's own and change no
            number, dotted key to value, such as another engine.
    """

    trial: bool
    why_trial: list[str]
    chosen: dict[str, Any] | None
    settings: dict[str, Any]
    participation_target: float
    is_fallback_target: bool
    targets: list[float]
    feasible_if: str
    on_edge: bool
    max_extensions: int
    added_past_the_edge: int
    best_of_each_mechanism: dict[str, dict[str, Any]]
    configurations: list[dict[str, Any]]
    without_effect: dict[str, Any] = field(default_factory=dict)


def _record(outcome: Outcome, state: GridState) -> dict[str, Any]:
    """Write one configuration as plain values: what it is, the two numbers that count, the rest."""
    values = asdict(outcome)
    return {
        **values.pop("cell"),
        "past_the_edge": outcome.cell in state.added,
        "feasible": outcome.cell in state.choice.feasible,
        "mean_val_ba": outcome.mean_val_ba,
        "lowest_participation": outcome.lowest,
        **values,
    }


def _outcome(record: Mapping[str, Any]) -> Outcome:
    """Turn a stored configuration back into an outcome."""
    names = [name for name in Outcome.__dataclass_fields__ if name != "cell"]
    return Outcome(cell=cell_in(record), **{name: record[name] for name in names})


def make_choice(
    state: GridState,
    settings: Exp2Config,
    why_trial: Sequence[str],
    without_effect: Mapping[str, Any] | None = None,
) -> StoredChoice:
    """Put together what the file holds.

    Args:
        state: the finished choice.
        settings: the ``exp2`` section it was made with.
        why_trial: why it is no result; empty when it is one.
        without_effect: see :class:`StoredChoice`; None when every setting is the experiment's own.

    Returns:
        The content.
    """
    choice = state.choice
    chosen = choice.chosen
    return StoredChoice(
        trial=bool(why_trial),
        why_trial=list(why_trial),
        chosen=_record(chosen, state) if chosen else None,
        settings=chosen.cell.settings if chosen else {},
        participation_target=choice.target,
        is_fallback_target=choice.is_fallback,
        targets=[settings.participation_target, settings.participation_target_fallback],
        feasible_if=settings.feasible_if,
        on_edge=state.on_edge,
        max_extensions=settings.max_extensions,
        added_past_the_edge=len(state.added),
        best_of_each_mechanism={
            name: _record(one, state) for name, one in choice.best_of_each_mechanism().items()
        },
        configurations=[_record(one, state) for one in choice.ranked],
        without_effect=dict(without_effect or {}),
    )


def write_choice(path: Path, stored: StoredChoice) -> None:
    """Write ``exp2_choice.json``, replacing an earlier one in one step.

    Args:
        path: the file.
        stored: its content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(asdict(stored), indent=2, allow_nan=False)
    write_whole(path, (text + "\n").encode("utf-8"))


def _rule_of(stored: StoredChoice) -> Exp2Config:
    """Return the ``exp2`` section with the rule that a file states."""
    target, fallback = stored.targets
    return Exp2Config.model_validate(
        {
            "participation_target": target,
            "participation_target_fallback": fallback,
            "feasible_if": stored.feasible_if,
            "max_extensions": stored.max_extensions,
        }
    )


def _check_rule(path: Path, stored: StoredChoice) -> None:
    """Apply the rule again to the stored configurations, from the planned grid on.

    Args:
        path: the file, for the message.
        stored: what it holds.

    Raises:
        ChoiceFileError: when the rule gives anything else than the file says.
    """
    rules = _rule_of(stored)
    outcomes = [_outcome(record) for record in stored.configurations]
    planned = [
        one.cell
        for one, record in zip(outcomes, stored.configurations, strict=True)
        if not record["past_the_edge"]
    ]
    state = follow_edge(outcomes, planned, rules)
    if state.missing:
        raise ChoiceFileError(
            f"{path} is not complete: its winner lies on the edge of the grid, and "
            f"{len(state.missing)} configurations past it are missing. Make it again with "
            "`ambagai exp exp2`"
        )
    if make_choice(state, rules, stored.why_trial, stored.without_effect) != stored:
        winner = state.choice.chosen
        raise ChoiceFileError(
            f"{path} was changed by hand: its configurations give "
            f"{winner.cell.label if winner else 'no winner'}. Make it again with "
            "`ambagai exp exp2`, and set other values for Experiment 3 in its own settings"
        )


def _check_floors(path: Path, stored: StoredChoice) -> None:
    """Refuse a choice from runs in which a floor broke its own rule.

    Args:
        path: the file, for the message.
        stored: what it holds.

    Raises:
        ChoiceFileError: naming the configurations.
    """
    broken = broken_floors(stored.configurations)
    if broken:
        raise ChoiceFileError(
            f"{path} has runs in which the participation floor broke its own rule "
            f"({'; '.join(broken)}). The experiment chooses nothing from such runs; make it again "
            "with `ambagai exp exp2`"
        )


def _check_full(path: Path, stored: StoredChoice) -> None:
    """Refuse a file that is not the choice of the full experiment, whatever it says of itself.

    Args:
        path: the file, for the message.
        stored: what it holds.

    Raises:
        ChoiceFileError: with every difference from the plan.
    """
    try:
        reasons = why_not_full(_rule_of(stored), stored.configurations, stored.without_effect)
    except ValueError as error:
        # A configuration or setting that no experiment can have, such as K = 99.
        reasons = [str(error)]
    if reasons:
        raise ChoiceFileError(
            f"{path} is not the choice of the full Experiment 2: {'; '.join(reasons)}. Make it "
            "again with `ambagai exp exp2`"
        )


def _parse(path: Path) -> StoredChoice:
    """Read the file and check that it follows from its own numbers.

    Raises:
        ChoiceFileError: when it is damaged or was changed.
    """
    try:
        stored = StoredChoice(**json.loads(path.read_text(encoding="utf-8")))
        _check_floors(path, stored)
        _check_rule(path, stored)
    except ChoiceFileError:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise ChoiceFileError(f"{path} is not a choice of Experiment 2: {error}") from error
    return stored


def read_choice(path: Path, trial: bool = False) -> StoredChoice:
    """Read ``exp2_choice.json`` back, for an experiment that needs the winner.

    Args:
        path: the file, normally ``results/exp2_choice.json``.
        trial: accept the choice of a trial, to try something out.

    Returns:
        The choice; it always has a winner.

    Raises:
        ChoiceFileError: when the file is missing, damaged, changed by hand, without a winner, or
            made from runs with a broken floor. Unless a trial was asked for, also when it says
            that it is one, or when it is not the full experiment: another grid, other seeds, other
            settings or another rule.
    """
    if not path.is_file():
        raise ChoiceFileError(
            f"{path} does not exist yet: it is written when all runs of Experiment 2 are finished "
            "(`ambagai exp exp2`)"
        )
    stored = _parse(path)
    if stored.trial and not trial:
        raise ChoiceFileError(
            f"{path} is only a trial ({'; '.join(stored.why_trial)}), so it chooses nothing"
        )
    if not trial:
        _check_full(path, stored)
    if stored.chosen is None:
        raise ChoiceFileError(
            f"{path} has no winner: no configuration keeps every station at "
            f"{stored.participation_target:g} or more. Yash decides how to go on"
        )
    return stored
