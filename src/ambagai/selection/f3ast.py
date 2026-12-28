"""F3AST selection as adapted in Ch3 3.4.4 and 3.4.6 (Ribero et al., 2023), Eq 3.7 to 3.14.

F3AST chooses only among the stations that checked in. It keeps an estimate r(s, t) of the share of
rounds in which each station is selected and prefers stations with much data and a low rate. A
station that is selected rarely gets a larger weight when it does take part.

One round, with the equations of Chapter 3::

    score   p(s)^2 / r(s, t)^2                     take the K highest            Eq 3.9
    weight  p(s) / r(s, t)                         on each station's change      Eq 3.11
    rate    r(s, t + 1) = (1 - beta) r(s, t) + beta if s was selected, else + 0  Eq 3.10

Every equation is a function of its own, so each can be tested on a hand example. The rates that
select in a round also weigh its updates; they move only afterwards, as Chapter 3 writes it.

A rate cannot fall far in one run. A station that is never selected keeps (1 - beta) of its rate in
every round, and with beta = 1 / T that leaves about 0.37 of the starting rate after T rounds.

This module needs NumPy only.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import F3ASTConfig, SelectionConfig
from ambagai.logging.events import log_event
from ambagai.selection.aggregators import add_weighted_changes, check_senders
from ambagai.selection.base import Params, RunContext, SelectionError, SelectorState

_LOG = logging.getLogger(__name__)

Numbers = NDArray[np.float64]


# --------------------------------------------------------------------------------- the equations
def data_shares(n_train: NDArray[np.integer]) -> Numbers:
    """Return each station's share of all training rows, p(s) = n(s) / sum of n(j) (Eq 3.7).

    With 100 and 300 rows the shares are 100 / 400 = 0.25 and 300 / 400 = 0.75.

    Args:
        n_train: n(s), training rows of every station.

    Returns:
        The shares, adding up to 1.

    Raises:
        SelectionError: when no station has a training row, so there is nothing to divide by.
    """
    total = int(n_train.sum())
    if total == 0:
        raise SelectionError("F3AST needs at least one training row at one station")
    return n_train / total


def selection_variance(shares: Numbers, rates: Numbers) -> float:
    """Return H(r) = sum over all stations of p(s)^2 / r(s) (Eq 3.8). Smaller is better.

    With the shares 0.25 and 0.75 and the rates 0.5 and 0.5 it is
    0.0625 / 0.5 + 0.5625 / 0.5 = 0.125 + 1.125 = 1.25.

    Args:
        shares: p(s).
        rates: r(s), all above 0.

    Returns:
        H(r).
    """
    return float(np.sum(shares**2 / rates))


def selection_scores(shares: Numbers, rates: Numbers) -> Numbers:
    """Return p(s)^2 / r(s, t)^2 of every station (Eq 3.9).

    A share of 0.25 at a rate of 0.5 scores 0.0625 / 0.25 = 0.25.

    Args:
        shares: p(s).
        rates: r(s, t), all above 0.

    Returns:
        One score per station.
    """
    return shares**2 / rates**2


def highest_scores(scores: Numbers, candidates: Sequence[int], k: int) -> list[int]:
    """Return the k candidates with the highest scores, or all of them when there are fewer.

    Equal scores are put in station order (``ASSUMPTION``, plan chapter 15): the paper and Ch3 leave
    it open, and it keeps the choice free of random numbers.

    Args:
        scores: one score per station.
        candidates: the stations to choose from.
        k: how many to choose.

    Returns:
        The stations, the highest score first.
    """
    return sorted(candidates, key=lambda station: (-scores[station], station))[:k]


def updated_rates(rates: Numbers, selected: Sequence[int], beta: float) -> Numbers:
    """Return r(s, t + 1) = (1 - beta) * r(s, t) + beta * 1[s in S(t)] (Eq 3.10).

    With beta = 0.1, a rate of 0.2 becomes 0.9 x 0.2 + 0.1 = 0.28 for a selected station and
    0.9 x 0.2 = 0.18 for another one. A station counts as selected whether or not it returned.

    Args:
        rates: r(s, t).
        selected: S(t).
        beta: the rate step.

    Returns:
        The new rates.
    """
    chosen = np.zeros(rates.size)
    chosen[list(selected)] = 1.0
    return (1 - beta) * rates + beta * chosen


def change_weights(shares: Numbers, rates: Numbers, returned: Sequence[int]) -> dict[int, float]:
    """Return p(s) / r(s, t) of every returned station, its weight in Eq 3.11.

    A share of 0.02 at a rate of 0.2 weighs 0.02 / 0.2 = 0.1. The weights of a round need not add
    up to 1.

    Args:
        shares: p(s).
        rates: r(s, t), before this round's update.
        returned: the stations whose model is averaged.

    Returns:
        Weight by station.
    """
    return {station: float(shares[station] / rates[station]) for station in sorted(returned)}


# ----------------------------------------------------------------------------------- the settings
def _starting_values(settings: F3ASTConfig) -> tuple[float, float]:
    """Return r(s, 0) = K / 47 and beta = 1 / T (Eq 3.13 and 3.14), which the config works out.

    Args:
        settings: the ``selection.f3ast`` section of a resolved config.

    Returns:
        The starting rate and the rate step.

    Raises:
        SelectionError: when a value is missing, or when a weight limit is set. Ch3 has none, so one
            that was set would otherwise be ignored without a word.
    """
    if settings.r0 is None or settings.beta is None:
        raise SelectionError("selection.f3ast.r0 and beta are missing; use a resolved config")
    if settings.weight_clip is not None:
        raise SelectionError(
            "selection.f3ast.weight_clip is not built: Eq 3.11 has no limit on the weights"
        )
    return settings.r0, settings.beta


def _log_start(shares: Numbers, start_rate: float, beta: float, rounds: int) -> None:
    """Log what the run starts from, and how large a weight can get by its last round.

    Args:
        shares: p(s).
        start_rate: r(s, 0).
        beta: the rate step.
        rounds: T.
    """
    lowest = start_rate * (1 - beta) ** (rounds - 1)
    # With a single round beta is 1. Its weights use the starting rate, and no other round follows.
    largest = float(shares.max()) / lowest if lowest > 0 else None
    log_event(
        _LOG,
        "f3ast_started",
        f"F3AST starts every rate at {start_rate:.4f} and moves it by {beta:.4g} of the way per "
        f"round; a station that is never selected would be at {lowest:.4f} in round {rounds}",
        start_rate=start_rate,
        beta=beta,
        lowest_possible_rate=lowest,
        largest_possible_weight=largest,
        data_shares=shares,
    )


# ---------------------------------------------------------------------------------- the mechanism
class F3AST:
    """Registry entry ``f3ast``.

    Attributes:
        name: ``f3ast``.
        sees_availability: True. Only stations that checked in can be selected.
    """

    name = "f3ast"
    sees_availability = True

    def __init__(self, config: SelectionConfig) -> None:
        """Take the settings; nothing is learned yet.

        Args:
            config: the ``selection`` section of a resolved config.

        Raises:
            SelectionError: when a setting is missing or not built.
        """
        self._start_rate, self._beta = _starting_values(config.f3ast)
        # What the mechanism knows, from reset() on.
        self._shares: Numbers = np.zeros(0)
        self._rates: Numbers = np.zeros(0)
        # What the round used, for its record. All of it is new in every round.
        self._used_rates: Numbers = np.zeros(0)
        self._scores: Numbers = np.zeros(0)
        self._weights: dict[int, float] = {}

    def reset(self, ctx: RunContext) -> None:
        """Start a new run with every rate at K / 47 (Eq 3.13).

        Args:
            ctx: the run's row counts, K and T. F3AST uses nothing else.

        Raises:
            SelectionError: when no station has a training row.
        """
        self._shares = data_shares(ctx.n_train)
        self._rates = np.full(ctx.n_stations, self._start_rate)
        self._used_rates = self._rates
        self._scores = np.full(ctx.n_stations, np.nan)
        self._weights = {}
        _log_start(self._shares, self._start_rate, self._beta, ctx.T)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Take the k candidates with the highest p(s)^2 / r(s, t)^2 (Eq 3.9).

        Args:
            t: the round; not used.
            candidates: the checked-in stations that the floor has not taken.
            checked_in: V(t). All of them are scored for the record, so that it also shows how the
                rule would have ranked a station that the floor took.
            k: how many to select.
            counts: earlier selections; not used, F3AST goes by its rates.
            rng: not used, F3AST draws nothing.

        Returns:
            The stations, the highest score first.
        """
        self._used_rates = self._rates
        scores = selection_scores(self._shares, self._rates)
        self._scores = np.full(scores.size, np.nan)
        self._scores[checked_in] = scores[checked_in]
        return highest_scores(scores, candidates, k)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Add every returned station's change, weighted by p(s) / r(s, t) (Eq 3.11).

        Args:
            w_global: w(t).
            updates: w(s, t) of every returned station.
            selected: S(t); not used, because only stations that returned have a change to add.
            returned: A(t).

        Returns:
            w(t + 1).

        Raises:
            SelectionError: when the updates and the returned stations do not match, or the new
                model cannot be worked out.
        """
        check_senders(updates, returned)
        self._weights = change_weights(self._shares, self._used_rates, returned)
        return add_weighted_changes(w_global, updates, self._weights)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Move the rates by this round's selection (Eq 3.10).

        Args:
            t: the round; not used.
            selected: S(t), floor picks included.
            returned: not used: the rate counts selections (Ch3 3.4.4, and Eq 5 of the paper).
            times: not used.
        """
        self._rates = updated_rates(self._rates, selected, self._beta)

    def state_for_log(self) -> SelectorState:
        """Return the rates, scores and weights that this round used, and H(r) at those rates."""
        return {
            "weights": dict(self._weights),
            "rate": self._used_rates.copy(),
            "score": self._scores.copy(),
            "h_r": selection_variance(self._shares, self._used_rates),
        }

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return the rates, which are all that F3AST learns."""
        return {"rates": self._rates.copy()}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on with saved rates.

        Args:
            state: what :meth:`state_to_save` returned.
        """
        self._rates = state["rates"].copy()
