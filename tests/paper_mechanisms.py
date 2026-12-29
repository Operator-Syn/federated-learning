"""Small versions of F3AST, RBCS-F and E3CS, to test validation check 4 with.

The check has to accept a correct mechanism and reject a broken one, whatever the state of the
simulator's own. These are written as plainly as possible, without checks of their input. They use
the simulator's functions for the choice and the chances, and nothing of ``check4.paper``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager

import numpy as np

from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import SelectionConfig
from ambagai.selection.aggregators import add_weighted_changes, fedavg_weights, weighted_average
from ambagai.selection.base import Params, RunContext, SelectorState
from ambagai.selection.chances import Chances, allocate_chances, draw_stations, raise_weights
from ambagai.selection.exchange_time import ExchangeTimes
from ambagai.selection.queues import choose_stations, grow_queues

_CONTEXT = np.array([1.0, 0.0, 1.0])


class PaperF3AST:
    """F3AST: the highest share / rate first, weights share / rate."""

    name = "f3ast"
    sees_availability = True

    def __init__(self, config: SelectionConfig) -> None:
        """Take beta and r0."""
        self.step, self.start = config.f3ast.beta or 0.0, config.f3ast.r0 or 0.0

    def reset(self, ctx: RunContext) -> None:
        """Start every rate at r0."""
        self.shares = ctx.n_train / ctx.n_train.sum()
        self.rate = np.full(ctx.n_stations, self.start)
        self.used = self.rate

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Take the k highest scores."""
        score = (self.shares / self.rate)[candidates]
        return sorted(np.array(candidates, dtype=int)[np.argsort(-score, kind="stable")[:k]])

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Weigh every change by share / rate."""
        weights = {s: float(self.shares[s] / self.rate[s]) for s in updates}
        return add_weighted_changes(w_global, updates, weights)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Smooth the rate."""
        self.used = self.rate
        self.rate = self.rate * (1 - self.step)
        self.rate[list(selected)] += self.step

    def state_for_log(self) -> SelectorState:
        """Report the rate the round used."""
        return {"rate": self.used}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Save the rates."""
        return {"rate": self.rate.copy()}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on with saved rates."""
        self.rate = state["rate"].copy()


class PaperRBCSF:
    """RBCS-F: long queues first, unless that makes a slow round."""

    name = "rbcs_f"
    sees_availability = True

    def __init__(self, config: SelectionConfig) -> None:
        """Take the target rate and V; the study's own when they are not set."""
        self.target, self.tradeoff = config.rbcs_f.target_rate, config.rbcs_f.tradeoff or 5.0

    def reset(self, ctx: RunContext) -> None:
        """Start with empty queues and no times."""
        self.rows, self.unit = ctx.n_train, 4.6 / ctx.median_time
        self.rate = self.target or 0.75 * ctx.K / ctx.n_stations
        self.queue = self.used = np.zeros(ctx.n_stations)
        self.learned = ExchangeTimes(ctx.n_stations, ridge=1.0, exploration=0.1)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Take the cheapest group, with equal queues in random order."""
        contexts = np.tile(_CONTEXT, (self.queue.size, 1))
        times = self.learned.estimate(contexts).lowest
        order = rng.permutation(candidates).tolist()
        return choose_stations(order, times, self.queue, self.tradeoff, min(k, len(order)))

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average like the baseline."""
        return weighted_average(w_global, updates, fedavg_weights(self.rows, returned))

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Move the queues and learn the times."""
        self.used = self.queue
        self.queue = grow_queues(self.queue, selected, self.rate)
        for station in returned:
            self.learned.learn(station, _CONTEXT, times[station] * self.unit)

    def state_for_log(self) -> SelectorState:
        """Report the queue the round used."""
        return {"queue": self.used}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Save the queues and what was learned about the times."""
        tables, sums = self.learned.tables.copy(), self.learned.sums.copy()
        return {"queue": self.queue.copy(), "tables": tables, "sums": sums}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on with saved queues and times."""
        self.queue = state["queue"].copy()
        self.learned.tables, self.learned.sums = state["tables"].copy(), state["sums"].copy()


class PaperE3CS:
    """E3CS: a minimum chance and a share by weight; the weight grows with every success."""

    name = "e3cs"
    sees_availability = False

    def __init__(self, config: SelectionConfig) -> None:
        """Take the minimum chance and the learning rate; the study's own when they are not set."""
        self.set_minimum, self.lr = config.e3cs.min_prob, config.e3cs.lr or 0.5

    def reset(self, ctx: RunContext) -> None:
        """Start with equal weights."""
        self.shares = ctx.n_train / ctx.n_train.sum()
        fair = ctx.K / ctx.n_stations
        # The minimum chance as a part of an equal share.
        self.part = 0.5 if self.set_minimum is None else self.set_minimum / fair
        self.log_weights = np.zeros(ctx.n_stations)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Draw k stations by their chances.

        A station that the floor has taken is no candidate. It has a chance of 1, and its weight
        stays as it is, like one whose chance was cut to 1.
        """
        n = len(candidates)
        self.chances = Chances(np.ones(counts.size), np.ones(counts.size, dtype=np.bool_))
        self.step = k * (1 - self.part) * self.lr / n
        if k == 0:
            return []
        drawn_from = allocate_chances(self.log_weights[candidates], k, self.part * k / n)
        self.chances.values[candidates] = drawn_from.values
        self.chances.overflowed[candidates] = drawn_from.overflowed
        return draw_stations(candidates, drawn_from.values, k, rng)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Weigh by the share of all rows; the old model stands in for the rest."""
        return add_weighted_changes(w_global, updates, {s: float(self.shares[s]) for s in updates})

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Raise the weights of those that returned."""
        self.log_weights = raise_weights(self.log_weights, self.chances, returned, self.step)

    def state_for_log(self) -> SelectorState:
        """Report the chances the round used."""
        return {"probability": self.chances.values}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Save the weights."""
        return {"log_weights": self.log_weights.copy()}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on with saved weights."""
        self.log_weights = state["log_weights"].copy()


@contextmanager
def paper_mechanisms() -> Iterator[None]:
    """Put these three in place of the simulator's own for the duration of a ``with`` block."""
    ours = {"f3ast": "PaperF3AST", "rbcs_f": "PaperRBCSF", "e3cs": "PaperE3CS"}
    originals = {name: MECHANISMS[name].target for name in ours}
    for name, cls in ours.items():
        MECHANISMS.register(name, f"{__name__}:{cls}")
    try:
        yield
    finally:
        for name, target in originals.items():
            MECHANISMS.register(name, target)
