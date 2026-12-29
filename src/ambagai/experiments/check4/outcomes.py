"""What the judges of validation check 4 have in common: a finished case, and rules about gaps."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.experiments.check4.play import Played, play
from ambagai.experiments.check4.stages import Stage
from ambagai.experiments.check4.subjects import Case
from ambagai.experiments.validation import Rule
from ambagai.selection.base import Selector

# Two ways to work out one number differ by rounding only, which is far below this.
ROUNDING = 1e-6


@dataclass(frozen=True)
class Outcome:
    """A case with what the mechanism did in it."""

    case: Case
    played: Played

    @property
    def stage(self) -> Stage:
        """The stations and rounds that were played."""
        return self.case.stage

    def state(self, name: str) -> NDArray[np.float64]:
        """Return what the mechanism reported per round and station, or not-a-number if nothing."""
        missing = np.full(self.stage.online.shape, np.nan)
        return self.played.states.get(name, missing)


Outcomes = Mapping[str, Outcome]


def play_case(case: Case, selector: Selector) -> Outcome:
    """Play a case with a mechanism, which is the simulator's own or a broken one."""
    return Outcome(case, play(selector, case.stage))


def largest_gap(gaps: NDArray[np.float64]) -> float:
    """Return the largest absolute gap; infinite when a number is missing, so it cannot pass."""
    missing = bool(np.isnan(gaps).any())
    return float("inf") if missing else float(np.abs(gaps).max(initial=0.0))


def same_numbers_rule(name: str, gaps: Mapping[str, NDArray[np.float64]]) -> Rule:
    """Judge whether numbers are the paper's in every round of every case.

    Args:
        name: what is compared.
        gaps: per case, the simulator's numbers less those of the equations.

    Returns:
        The rule, with the case that is furthest off.
    """
    largest = {key: largest_gap(gap) for key, gap in gaps.items()}
    worst = max(largest, key=lambda key: largest[key])
    return Rule(
        name=name,
        limit=f"off by {ROUNDING:g} at most",
        found=f"largest gap {largest[worst]:.1e} ({worst})",
        passed=largest[worst] <= ROUNDING,
    )


def every_round_rule(name: str, right: Mapping[str, NDArray[np.bool_]]) -> Rule:
    """Judge whether something holds in every round of every case.

    Args:
        name: what has to hold.
        right: per case, one mark per round.

    Returns:
        The rule, with how many rounds are right.
    """
    found = "; ".join(
        f"{int(marks.sum()):,} of {marks.size:,} ({key})" for key, marks in right.items()
    )
    return Rule(name, "every round", found, all(bool(marks.all()) for marks in right.values()))


def places_filled(played: Played) -> NDArray[np.bool_]:
    """Mark the rounds in which min(K, stations online) stations were selected, all of them online.

    Args:
        played: a play of a mechanism that sees who is online.

    Returns:
        One mark per round.
    """
    online = played.stage.online
    only_online = ~(played.selected & ~online).any(axis=1)
    places = np.minimum(played.stage.k, online.sum(axis=1))
    return only_online & (played.selected.sum(axis=1) == places)
