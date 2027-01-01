"""RBCS-F selection (T. Huang et al., 2021): stations that wait too long against slow rounds.

The specification with every value and page is in ``docs/mechanism_review.md``. Each round:

1. every station has a queue that grows while it is not selected (Eq 6, p. 4);
2. the server estimates how long each station takes (:mod:`ambagai.selection.exchange_time`);
3. among the stations that checked in, it takes the K that make this the smallest (Eq 21, p. 7)::

       V * (longest estimated time among the selected) - (sum of their queues)

With V = 5, two places and the stations A (queue 3, 1 second), B (queue 2, 1 second) and C (queue 9,
4 seconds), A and B give 5 x 1 - (3 + 2) = 0 and A and C give 5 x 4 - (3 + 9) = 8, so A and B are
selected. Once C's queue has passed 17, C goes first although it is slow.

The paper's times are in seconds and this study's have no unit. So a time is first divided by the
median station time of the run and multiplied by 4.6, the seconds that the median client of the
paper needs. The updates are averaged as in FedAvg.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import SelectionConfig
from ambagai.selection.aggregators import check_senders, fedavg_weights, weighted_average
from ambagai.selection.base import Params, RunContext, SelectionError, SelectorState
from ambagai.selection.exchange_time import ExchangeTimes, TimeEstimate
from ambagai.selection.queues import choose_stations, grow_queues

# The context (1 / computing share, cold start, model size / bandwidth). Every station works at full
# speed, has no cold start in the timing model (Eq 3.15) and gets the same share of the bandwidth,
# so how it differs from the others is only learned from its answers.
STATION_CONTEXT = (1.0, 0.0, 1.0)


# --------------------------------------------------------------------------------- the mechanism
@dataclass
class _Memory:
    """What the mechanism carries from round to round.

    Attributes:
        context: the run it belongs to.
        target_rate: beta, the share of rounds each station should be selected in.
        queues: Z(s, t).
        times: what it learned about the stations' times.
        contexts: c of every station, the same in every round.
        before: the queues and estimates that round t was selected with, for the log.
    """

    context: RunContext
    target_rate: float
    queues: NDArray[np.float64]
    times: ExchangeTimes
    contexts: NDArray[np.float64]
    before: tuple[NDArray[np.float64], TimeEstimate] | None = None


class RBCSF:
    """Registry entry ``rbcs_f``.

    Attributes:
        name: ``rbcs_f``.
        sees_availability: True, it chooses among the stations that checked in (Eq 3, p. 4).
    """

    name = "rbcs_f"
    sees_availability = True

    def __init__(self, config: SelectionConfig) -> None:
        """Create the mechanism.

        Args:
            config: the ``selection`` section; only ``rbcs_f`` is read.
        """
        self.config = config.rbcs_f
        self._memory: _Memory | None = None
        self._weights: dict[int, float] = {}

    def _run(self) -> _Memory:
        """Return what the mechanism remembers.

        Raises:
            SelectionError: when no run was started.
        """
        if self._memory is None:
            raise SelectionError("call reset(ctx) before the first round")
        return self._memory

    def reset(self, ctx: RunContext) -> None:
        """Start a new run with empty queues and nothing learned (Algorithm 2, line 2).

        Args:
            ctx: the run's row counts, K, T, median station time and streams.

        Raises:
            SelectionError: when the config was not resolved, so that beta is still missing.
        """
        if self.config.target_rate is None:
            raise SelectionError(
                "selection.rbcs_f.target_rate is not set; resolve the config first"
            )
        bandit = self.config.bandit
        self._weights = {}
        self._memory = _Memory(
            context=ctx,
            target_rate=self.config.target_rate,
            queues=np.zeros(ctx.n_stations),
            times=ExchangeTimes(ctx.n_stations, bandit.ridge, bandit.exploration),
            contexts=np.tile(STATION_CONTEXT, (ctx.n_stations, 1)),
        )

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Choose S(t) among the stations that checked in.

        Args:
            t: the round; not used, because the queues already hold the past.
            candidates: the stations to choose from, V(t) without the floor's picks.
            checked_in: V(t); not used.
            k: how many to choose.
            counts: earlier selections; not used.
            rng: the ``mechanism_select`` stream; it only settles equal queues.

        Returns:
            min(k, number of candidates) stations in ascending order.
        """
        memory = self._run()
        estimate = memory.times.estimate(memory.contexts)
        memory.before = (memory.queues.copy(), estimate)
        # The paper does not say which of two equal queues goes first. All are equal in round 1.
        order = [int(station) for station in rng.permutation(candidates)]
        size = min(k, len(order))
        return choose_stations(order, estimate.lowest, memory.queues, self.config.tradeoff, size)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average the returned models by their training rows, as FedAvg does (Eq 3.6).

        Args:
            w_global: w(t).
            updates: w(s, t) of every returned station.
            selected: S(t); not used.
            returned: A(t).

        Returns:
            w(t + 1).
        """
        check_senders(updates, returned)
        self._weights = fedavg_weights(self._run().context.n_train, returned)
        return weighted_average(w_global, updates, self._weights)

    def _in_seconds(self, time: float) -> float:
        """Turn a round time of this study into the paper's seconds.

        The median is one number for the whole run and all stations. It only sets the unit, so it
        tells the mechanism nothing about a single station.

        Args:
            time: d(s, t), in the timing model's own unit.

        Returns:
            The time in seconds. With a median of 800, a time of 1,600 is 1,600 / 800 x 4.6 = 9.2.
        """
        return time / self._run().context.median_time * self.config.bandit.seconds_per_median

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Update the queues and learn from the times of the stations that answered.

        A selected station counts as served although it did not answer, as in the paper, where the
        queue follows the selection.

        Args:
            t: the round.
            selected: S(t), the floor's picks included.
            returned: the stations that answered.
            times: how long each of them took.
        """
        memory = self._run()
        for station in sorted(returned):
            seconds = self._in_seconds(times[station])
            memory.times.learn(station, memory.contexts[station], seconds)
        memory.queues = grow_queues(memory.queues, selected, memory.target_rate)

    def state_for_log(self) -> SelectorState:
        """Return the queues and the times that round t was selected with, and its weights."""
        state: SelectorState = {"weights": dict(self._weights)}
        before = self._run().before
        if before is not None:
            queues, estimate = before
            state |= {
                "queue": queues,
                "time_expected": estimate.expected,
                "time_lowest": estimate.lowest,
            }
        return state

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return copies of the queues and of what was learned about the times."""
        memory = self._run()
        return {
            "queues": memory.queues.copy(),
            "time_tables": memory.times.tables.copy(),
            "time_sums": memory.times.sums.copy(),
        }

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on from saved queues and times.

        Args:
            state: what :meth:`state_to_save` returned.
        """
        memory = self._run()
        memory.queues = state["queues"].copy()
        memory.times.tables = state["time_tables"].copy()
        memory.times.sums = state["time_sums"].copy()
