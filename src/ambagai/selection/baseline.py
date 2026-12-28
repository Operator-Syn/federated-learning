"""The availability-blind baseline: K stations drawn uniformly at random, averaged by FedAvg.

Source: Ch3 3.2 and 3.4.1; plan chapter 07, "Baseline". The baseline never gets a participation
floor.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from ambagai.config.schema import SelectionConfig
from ambagai.selection.aggregators import check_senders, fedavg_weights, weighted_average
from ambagai.selection.base import Params, RunContext, SelectionError, SelectorState


def draw_uniform(n_stations: int, k: int, rng: np.random.Generator) -> list[int]:
    """Draw k different stations, every set of k being equally likely.

    With 47 stations and k = 10, each station is drawn in 10 / 47 = 21.3% of the rounds on average.

    Args:
        n_stations: how many stations there are.
        k: how many to draw.
        rng: the random stream; the only thing the result depends on besides the two numbers.

    Returns:
        The stations in ascending order.

    Raises:
        SelectionError: when k is not from 1 to the number of stations.
    """
    if not 1 <= k <= n_stations:
        raise SelectionError(f"cannot draw {k} different stations out of {n_stations}")
    drawn = rng.choice(n_stations, size=k, replace=False)
    return sorted(int(station) for station in drawn)


def _check_offered_every_station(candidates: Sequence[int], n_stations: int) -> None:
    """Stop when the baseline is offered only some of the stations.

    Drawing from a shorter list would quietly turn the baseline into one that sees availability, and
    the comparison in Experiment 3 would then mean something else.

    Args:
        candidates: the stations offered.
        n_stations: how many stations the run has.

    Raises:
        SelectionError: when a station is missing, unknown or listed twice.
    """
    if sorted(candidates) != list(range(n_stations)):
        raise SelectionError(
            f"the baseline chooses from all {n_stations} stations whoever is online, but was "
            f"offered {len(candidates)}; pass every station once (sees_availability is False)"
        )


class BaselineFedAvg:
    """Registry entry ``baseline_fedavg``.

    Attributes:
        name: ``baseline_fedavg``.
        sees_availability: False. It can select a station that is offline, which then wastes a slot.
    """

    name = "baseline_fedavg"
    sees_availability = False

    def __init__(self, config: SelectionConfig) -> None:
        """Create the baseline.

        Args:
            config: the ``selection`` section, which every mechanism receives. The baseline has no
                setting of its own, and the floor's rho does not apply to it.
        """
        self.config = config
        self._context: RunContext | None = None
        self._weights: dict[int, float] = {}

    def _run(self) -> RunContext:
        """Return the run's context.

        Raises:
            SelectionError: when no run was started.
        """
        if self._context is None:
            raise SelectionError("call reset(ctx) before the first round")
        return self._context

    def reset(self, ctx: RunContext) -> None:
        """Start a new run.

        Args:
            ctx: the run's row counts, K, T and streams.
        """
        self._context = ctx
        self._weights = {}

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Draw S(t) uniformly from every station.

        Args:
            t: the round; not used.
            candidates: every station of the run.
            checked_in: V(t); not used, because the baseline does not know who is online.
            k: how many stations to draw.
            counts: earlier selections; not used, because the baseline keeps no history.
            rng: the ``baseline_select`` stream.

        Returns:
            k different stations in ascending order.

        Raises:
            SelectionError: when not every station is offered, or k is out of range.
        """
        n_stations = self._run().n_stations
        _check_offered_every_station(candidates, n_stations)
        return draw_uniform(n_stations, k, rng)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average the returned models by their training rows (Eq 3.6).

        Args:
            w_global: w(t).
            updates: w(s, t) of every returned station.
            selected: S(t); not used, because FedAvg only looks at who returned.
            returned: A(t).

        Returns:
            w(t + 1).

        Raises:
            SelectionError: when the updates and the returned stations do not match, or a model has
                the wrong shape or a value that is not a finite number.
        """
        check_senders(updates, returned)
        self._weights = fedavg_weights(self._run().n_train, returned)
        return weighted_average(w_global, updates, self._weights)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Do nothing: the baseline does not learn from earlier rounds.

        Args:
            t: the round.
            selected: S(t).
            returned: the stations that answered.
            times: how long each of them took.
        """

    def state_for_log(self) -> SelectorState:
        """Return the weights of the round's average, the only state the baseline has."""
        return {"weights": dict(self._weights)}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return nothing: the baseline does not learn, and its stream is saved by the loop."""
        return {}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Do nothing: ``reset`` has set everything.

        Args:
            state: empty.
        """
