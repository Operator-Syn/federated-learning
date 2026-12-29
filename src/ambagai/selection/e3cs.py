"""E3CS selection (T. Huang et al., 2022): a lottery that favours stations that answered before.

The specification with every value and page is in ``docs/mechanism_review.md``. Each round:

1. every station gets the same minimum chance, and the rest of the K places is shared out by the
   stations' weights (Eq 17 and 18, p. 8; Algorithm 2, p. 10);
2. K different stations are drawn with those chances, whoever is online;
3. a station that sent a usable update gets a higher weight, the more so the smaller its chance was
   (Eq 15 and 16, p. 8);
4. the updates are averaged, with the current global model in place of missing ones (Eq 5, p. 6).

With 4 stations, 2 places and a minimum chance of 0.25, 2 - 4 x 0.25 = 1 place is shared by weight.
Weights of 1, 1, 1 and 2 give the last station 0.25 + 1 x 2 / 5 = 0.65 and each other station
0.25 + 1 x 1 / 5 = 0.45. Together that is 2, the number of places.

The chances, the draw and the weights are in :mod:`ambagai.selection.chances`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import SelectionConfig
from ambagai.selection.aggregators import add_weighted_changes, check_senders
from ambagai.selection.base import Params, RunContext, SelectionError, SelectorState
from ambagai.selection.chances import Chances, allocate_chances, draw_stations, raise_weights


# --------------------------------------------------------------------------------- the averaging
def shares_of_all_rows(n_train: NDArray[np.integer], returned: Sequence[int]) -> dict[int, float]:
    """Give each returned station its share of the training rows of all stations (Eq 5, p. 6).

    The current global model stands in for every other station, whether it was selected or not. With
    rows of 100, 300 and 600, a round in which only the first two return has the shares
    100 / 1000 = 0.1 and 300 / 1000 = 0.3, and the current model keeps the other 0.6.

    Args:
        n_train: n(s) of every station.
        returned: the stations with a usable update.

    Returns:
        The share per returned station; 0 for each when no station has a training row.
    """
    total = max(int(n_train.sum()), 1)
    return {station: int(n_train[station]) / total for station in sorted(returned)}


# --------------------------------------------------------------------------------- the mechanism
@dataclass(frozen=True)
class _Draw:
    """What round t was drawn with.

    Attributes:
        log_weights: ln w(s, t).
        chances: every station's chance of being in S(t). They add up to K, or to the number of
            stations when that is smaller.
        step: how far one success raises a weight, before it is divided by the station's chance.
    """

    log_weights: NDArray[np.float64]
    chances: Chances
    step: float


@dataclass
class _Memory:
    """What the mechanism carries from round to round.

    Attributes:
        context: the run it belongs to.
        guaranteed: the part of an equal chance that every station has at least, 0.5 for half.
        log_weights: ln w(s, t).
        draw: the last draw.
        succeeded: the stations with a usable update in this round.
        shares: their averaging weights.
    """

    context: RunContext
    guaranteed: float
    log_weights: NDArray[np.float64]
    draw: _Draw | None = None
    succeeded: list[int] = field(default_factory=list)
    shares: dict[int, float] = field(default_factory=dict)


class E3CS:
    """Registry entry ``e3cs``.

    Attributes:
        name: ``e3cs``.
        sees_availability: False, it draws from all 47 stations whoever is online.
    """

    name = "e3cs"
    sees_availability = False

    def __init__(self, config: SelectionConfig) -> None:
        """Create the mechanism.

        Args:
            config: the ``selection`` section; only ``e3cs`` is read.
        """
        self.config = config.e3cs
        self._memory: _Memory | None = None

    def _run(self) -> _Memory:
        """Return what the mechanism remembers.

        Raises:
            SelectionError: when no run was started.
        """
        if self._memory is None:
            raise SelectionError("call reset(ctx) before the first round")
        return self._memory

    def reset(self, ctx: RunContext) -> None:
        """Start a new run with a weight of 1 for every station (Algorithm 1, line 1).

        Args:
            ctx: the run's row counts, K, T and streams.

        Raises:
            SelectionError: when the config was not resolved, so that sigma is still missing.
        """
        if self.config.min_prob is None:
            raise SelectionError("selection.e3cs.min_prob is not set; resolve the config first")
        self._memory = _Memory(
            context=ctx,
            guaranteed=self.config.min_prob * ctx.n_stations / ctx.K,
            log_weights=np.zeros(ctx.n_stations),
        )

    def _prepare_draw(self, candidates: Sequence[int], k: int) -> _Draw:
        """Work out the chances of round t and how far a success will raise a weight.

        Without a floor the candidates are all 47 stations and k is K, which is the published rule.
        The stations a floor picked are not among the candidates. The published rule then runs on
        what is left: 3 places and 40 stations have a minimum chance of 0.5 x 3 / 40 = 0.0375. The
        floor's picks are in S(t) for certain, so their chance is 1 and their weights stay, as the
        paper leaves the weight of a station whose chance was cut to 1 (Eq 16).

        Args:
            candidates: the stations to draw from.
            k: how many places are left.

        Returns:
            The draw. With no place left every candidate has a chance of 0.
        """
        memory = self._run()
        log_weights, n_left = memory.log_weights.copy(), len(candidates)
        values, settled = np.ones(log_weights.size), np.ones(log_weights.size, dtype=bool)
        if k == 0:
            values[candidates] = 0.0
            return _Draw(log_weights, Chances(values, settled), step=0.0)
        minimum = memory.guaranteed * k / n_left
        among = allocate_chances(log_weights[candidates], k, minimum)
        values[candidates], settled[candidates] = among.values, among.overflowed
        step = (k - n_left * minimum) * self.config.lr / n_left
        return _Draw(log_weights, Chances(values, settled), step)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Draw S(t) from all stations.

        Args:
            t: the round; not used, because the weights already hold the past.
            candidates: every station, without the floor's picks.
            checked_in: V(t); not used, because E3CS does not know who is online.
            k: how many to draw; 0 when the floor filled every place.
            counts: earlier selections; not used.
            rng: the ``mechanism_select`` stream.

        Returns:
            min(k, number of candidates) stations in ascending order.
        """
        memory = self._run()
        size = min(k, len(candidates))
        memory.draw = self._prepare_draw(candidates, size)
        if size == 0:
            return []
        return draw_stations(candidates, memory.draw.chances.values[candidates], size, rng)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average the usable updates, with w(t) in place of the missing ones (Eq 5, p. 6).

        Args:
            w_global: w(t).
            updates: w(s, t) of every station with a usable update.
            selected: S(t).
            returned: those stations.

        Returns:
            w(t + 1).
        """
        check_senders(updates, returned)
        memory = self._run()
        memory.succeeded = sorted(int(station) for station in returned)
        memory.shares = shares_of_all_rows(memory.context.n_train, returned)
        return add_weighted_changes(w_global, updates, memory.shares)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Raise the weights of the stations whose update was used.

        The paper has one success mark for both the averaging and the weights, so a station whose
        update was rejected counts as failed here too.

        Args:
            t: the round; not used.
            selected: S(t); not used, the draw is remembered.
            returned: the stations that answered; not used, see above.
            times: how long each of them took; not used.

        Raises:
            SelectionError: when no round was drawn yet.
        """
        memory = self._run()
        if memory.draw is None:
            raise SelectionError("call select() before observe(): E3CS learns from its draw")
        memory.log_weights = raise_weights(
            memory.log_weights, memory.draw.chances, memory.succeeded, memory.draw.step
        )

    def state_for_log(self) -> SelectorState:
        """Return the weights and chances round t was drawn with, and its averaging weights."""
        memory = self._run()
        state: SelectorState = {"weights": dict(memory.shares)}
        if memory.draw is not None:
            state |= {
                "score": memory.draw.log_weights,
                "probability": memory.draw.chances.values,
            }
        return state

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return a copy of the weights, the only thing E3CS learns."""
        return {"log_weights": self._run().log_weights.copy()}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on from saved weights.

        Args:
            state: what :meth:`state_to_save` returned.
        """
        self._run().log_weights = state["log_weights"].copy()
