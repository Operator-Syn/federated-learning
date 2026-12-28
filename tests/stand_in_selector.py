"""A made-up adapted mechanism, for tests of the round loop until the real ones exist (M5).

It behaves unlike the baseline in every way the loop has to support: it sees who is online, uses the
history of selections, draws random numbers, weighs every update equally and keeps a state that it
updates after each round.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import numpy as np

from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import SelectionConfig
from ambagai.selection.aggregators import weighted_average
from ambagai.selection.base import Params, RunContext, SelectorState

STAND_IN = "stand_in"


class StandInSelector:
    """Take the checked-in stations selected least often, ties at random."""

    name = STAND_IN
    sees_availability = True

    def __init__(self, config: SelectionConfig) -> None:
        """Take the ``selection`` section, like every mechanism; nothing in it is used."""
        self.answers = np.zeros(0)
        self.weights: dict[int, float] = {}

    def reset(self, ctx: RunContext) -> None:
        """Start with no answers counted."""
        self.answers = np.zeros(ctx.n_stations)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Sort the candidates by earlier selections, with a random number to break ties."""
        ties = rng.random(len(candidates))
        order = np.lexsort((ties, counts[candidates]))
        return [candidates[i] for i in order[:k]]

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average the updates with equal weights."""
        self.weights = {station: 1 / len(updates) for station in updates}
        return weighted_average(w_global, updates, self.weights)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Count who answered."""
        self.answers[list(returned)] += 1

    def state_for_log(self) -> SelectorState:
        """Report the weights and the answers so far."""
        return {"weights": dict(self.weights), "score": self.answers.copy()}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """The answers so far; everything else is new in every round."""
        return {"answers": self.answers.copy()}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Take the answers back."""
        self.answers = state["answers"].copy()


@contextmanager
def registered_stand_in() -> Iterator[str]:
    """Offer the stand-in under ``selection.mechanism`` for the duration of a ``with`` block."""
    MECHANISMS.register(STAND_IN, f"{__name__}:StandInSelector")
    try:
        yield STAND_IN
    finally:
        MECHANISMS.unregister(STAND_IN)
