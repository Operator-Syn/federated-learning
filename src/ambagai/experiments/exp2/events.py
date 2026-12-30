"""What the log of Experiment 2 tells: the pilot, every configuration, and why one was chosen.

The rules for names, levels and values are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ambagai.experiments.exp2.choice import Choice, GridState
from ambagai.experiments.exp2.grid import Cell
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)


def _numbers(outcome: Outcome) -> dict[str, Any]:
    """Give the numbers of a configuration the names they have in every event."""
    return {
        "condition_id": outcome.condition_id,
        "mechanism": outcome.cell.mechanism,
        "K": outcome.cell.K,
        "rho": outcome.cell.rho,
        "mean_val_ba": outcome.mean_val_ba,
        "val_ba_by_seed": dict(zip(map(str, outcome.seeds), outcome.val_ba, strict=True)),
        "lowest_participation": outcome.lowest,
        "lowest_by_seed": dict(zip(map(str, outcome.seeds), outcome.lowest_u, strict=True)),
        "floor_slot_share": sum(outcome.floor_slot_share) / len(outcome.floor_slot_share),
        "floor_violations": outcome.floor_violations,
    }


def log_pilot(outcomes: Sequence[Outcome], target: float, still_to_run: int) -> None:
    """Log what the pilot found, before the rest of the grid runs.

    Args:
        outcomes: the pilot's configurations.
        target: the participation target.
        still_to_run: how many configurations follow.
    """
    for one in outcomes:
        reaches = "every station reaches" if one.lowest >= target else "a station is below"
        log_event(
            _LOG,
            "pilot_measured",
            f"pilot: {one.cell.label}: {reaches} {target:.2f} (lowest {one.lowest:.3f}), "
            f"validation balanced accuracy {one.mean_val_ba:.3f}; {still_to_run} configurations "
            "follow",
            **_numbers(one),
            participation_target=target,
        )


def log_broken_floor(broken: Sequence[Outcome]) -> None:
    """Log the configurations whose floor broke its own rule.

    Args:
        broken: the configurations.
    """
    for one in broken:
        log_event(
            _LOG,
            "floor_broken",
            f"{one.cell.label}: the floor broke its rule in {one.floor_violations} rounds",
            level=logging.ERROR,
            **_numbers(one),
        )


def log_extension(winner: Outcome, cells: Sequence[Cell]) -> None:
    """Log that the winner lies on the edge of the grid and which configurations follow.

    Args:
        winner: the choice so far.
        cells: the configurations past the edge.
    """
    log_event(
        _LOG,
        "grid_extended",
        f"{winner.cell.label} is the best so far and lies on the edge of the grid; "
        f"{len(cells)} more configurations follow",
        chosen_so_far=_numbers(winner),
        added=[cell.settings for cell in cells],
    )


def _log_ranks(choice: Choice) -> None:
    """Log every configuration in the order of the rule."""
    for rank, one in enumerate(choice.ranked, start=1):
        is_feasible = one.cell in choice.feasible
        log_event(
            _LOG,
            "configuration_ranked",
            f"rank {rank}: {one.cell.label}: {one.mean_val_ba:.4f}, "
            f"{'feasible' if is_feasible else 'not feasible'} (lowest {one.lowest:.3f})",
            rank=rank,
            feasible=is_feasible,
            **_numbers(one),
        )


def log_choice(state: GridState, targets: Sequence[float], lines: Sequence[str]) -> None:
    """Log the ranking and the choice with everything that led to it.

    Args:
        state: the finished choice.
        targets: both participation targets.
        lines: the choice in words.
    """
    choice = state.choice
    _log_ranks(choice)
    chosen, others = (
        choice.chosen,
        [one for one in choice.ranked[1:] if one.cell in choice.feasible],
    )
    log_event(
        _LOG,
        "configuration_chosen" if chosen else "nothing_chosen",
        "; ".join(lines),
        level=logging.INFO if chosen else logging.WARNING,
        rule="highest mean validation balanced accuracy among the feasible configurations",
        chosen=_numbers(chosen) if chosen else None,
        participation_target=choice.target,
        is_fallback_target=choice.is_fallback,
        targets=list(targets),
        feasible=len(choice.feasible),
        configurations=len(choice.ranked),
        next=others[0].cell.label if chosen and others else None,
        ahead_of_the_next=chosen.mean_val_ba - others[0].mean_val_ba if chosen and others else None,
        settled_as_a_tie=[one.cell.label for one in choice.equal_to_chosen()],
        best_of_each_mechanism={
            name: _numbers(one) for name, one in choice.best_of_each_mechanism().items()
        },
        added_past_the_edge=[cell.label for cell in state.added],
        still_on_edge=state.on_edge,
    )


def log_choice_file(path: Path, is_trial: bool) -> None:
    """Log that the choice was written.

    Args:
        path: the file.
        is_trial: whether it is only a trial.
    """
    log_event(
        _LOG,
        "choice_written",
        f"wrote {path.name}" + (" of a trial; no experiment uses it" if is_trial else ""),
        file=path.name,
        trial=is_trial,
    )
