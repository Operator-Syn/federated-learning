"""The interface every selection mechanism follows, and what a run tells a mechanism.

Source: Ch3 3.2, 3.4.1 and 3.4.2; plan chapters 02 ("Interfaces") and 07.

A round loop talks to a mechanism only through :class:`Selector`, in this order each round:
``select``, ``aggregate``, ``observe``, ``state_for_log``. After a round it also asks for
``state_to_save``, so that a stopped run can go on with ``restore``. The baseline, F3AST, RBCS-F,
E3CS and the participation floor (a wrapper around any of them) all fit it, so the round loop never
asks which mechanism it runs.

Stations are positions 0 to 46 everywhere here, in the order of the sorted station ids. That is also
the column order of the availability matrix and of the timing arrays.

This package needs NumPy only: no torch and no federated learning framework.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, TypedDict

import numpy as np

from ambagai.engine.seeds import SeedStreams
from ambagai.models.params import Params


class SelectionError(ValueError):
    """A mechanism was given input it cannot select or aggregate from. The message says what."""


# -------------------------------------------------------------------------------- run context
def _check_training_rows(n_train: np.ndarray) -> None:
    """Check that the training-row counts are one whole number of 0 or more per station.

    A count of 0 is allowed: a station whose records leave no training row keeps its position, so
    that no other station moves.

    Args:
        n_train: n(s) per station.

    Raises:
        SelectionError: when the counts have another shape or type, or one is negative.
    """
    if n_train.ndim != 1 or n_train.size == 0:
        raise SelectionError(
            f"n_train needs one training-row count per station, got shape {n_train.shape}"
        )
    if not np.issubdtype(n_train.dtype, np.integer):
        raise SelectionError(f"training-row counts must be whole numbers, got {n_train.dtype}")
    if n_train.min() < 0:
        negative = np.flatnonzero(n_train < 0).tolist()
        raise SelectionError(f"training-row counts are negative at stations {negative}")


def _check_run_size(k: int, t: int, n_stations: int) -> None:
    """Check K and T.

    Args:
        k: K, stations selected per round.
        t: T, rounds in the run.
        n_stations: how many stations the run has.

    Raises:
        SelectionError: when K is not in 1 to the number of stations, or T is below 1.
    """
    if not 1 <= k <= n_stations:
        raise SelectionError(f"K must be from 1 to {n_stations} stations, got {k}")
    if t < 1:
        raise SelectionError(f"T must be 1 round or more, got {t}")


def _check_median_time(median_time: float) -> None:
    """Check the median station time.

    Args:
        median_time: the median of d(s).

    Raises:
        SelectionError: when it is not a finite number above 0.
    """
    if not (math.isfinite(median_time) and median_time > 0):
        raise SelectionError(f"the median station time must be a number above 0, got {median_time}")


@dataclass(frozen=True)
class RunContext:
    """What a mechanism may know before round 1. The same object holds for the whole run.

    Attributes:
        n_train: n(s), training rows per station, whole numbers in station order.
        K: stations selected per round (``fl.K``).
        T: rounds in the run (``fl.T``).
        streams: the run's named random streams (:mod:`ambagai.engine.seeds`).
        median_time: the median of the station times d(s) (Eq 3.15), in the time units of
            ``timing``. It is only a unit: RBCS-F measures times in it, because its paper's settings
            are in seconds. It says nothing about any single station.

    Raises:
        SelectionError: when a value cannot belong to a run.
    """

    n_train: np.ndarray
    K: int
    T: int
    streams: SeedStreams
    median_time: float

    def __post_init__(self) -> None:
        """Check the values, so a mechanism can use them without checking again."""
        _check_training_rows(self.n_train)
        _check_run_size(self.K, self.T, self.n_stations)
        _check_median_time(self.median_time)

    @property
    def n_stations(self) -> int:
        """How many stations the run has (47 in the study)."""
        return self.n_train.size


# -------------------------------------------------------------------------------- the protocol
class SelectorState(TypedDict, total=False):
    """What a mechanism reports about one round. A plain dict; a mechanism leaves out what it lacks.

    Every value describes round t as it was used in round t. F3AST, for example, reports the rates
    r(s, t) its selection and weights used, not the ones it updated afterwards.

    Keys:
        weights: aggregation weight per station that got one, by station position.
        rate: participation rate r(s, t), one number per station (F3AST).
        queue: virtual queue length, one number per station (RBCS-F).
        probability: selection probability, one number per station (E3CS).
        score: selection score, one number per station, NaN for a station that was not scored.
        time_expected: exchange time the mechanism expects, one number per station (RBCS-F).
        time_lowest: lowest exchange time it still thinks possible, the value its choice uses, one
            number per station (RBCS-F).
        h_r: selection variance H(r), Eq 3.8 (F3AST).
        floor_set_size: how many stations were behind the floor, the size of F(t).
        floor_picks: stations taken through the floor.
        floor_deficit: how many selections the station furthest behind is short of rho * t, over all
            stations, online or not. 0 when none is behind.
    """

    weights: Mapping[int, float]
    rate: np.ndarray
    queue: np.ndarray
    probability: np.ndarray
    score: np.ndarray
    time_expected: np.ndarray
    time_lowest: np.ndarray
    h_r: float
    floor_set_size: int
    floor_picks: Sequence[int]
    floor_deficit: float


class Selector(Protocol):
    """What every ``selection.mechanism`` provides (plan chapter 02).

    Attributes:
        name: the mechanism's name in the config.
        sees_availability: whether its own rule may only choose from the checked-in stations V(t).
            The round loop passes V(t) as ``candidates`` when True and every station when False.
    """

    name: str
    sees_availability: bool

    def reset(self, ctx: RunContext) -> None:
        """Start a new run from the stated starting state, forgetting any earlier run."""
        ...

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Return min(k, number of candidates) different stations out of ``candidates``.

        It is called exactly once in every round. Around a mechanism with a participation floor, the
        floor picks its stations first. The mechanism then gets the candidates without them and the
        number of places that are left, which can be 0: it returns an empty list and still works
        out what ``state_for_log`` reports about the round.

        Args:
            t: the round, from 1.
            candidates: the stations the mechanism's own rule may choose from.
            checked_in: V(t), floor picks included. The floor chooses from these (Eq 3.12).
            k: how many stations to select, 0 or more.
            counts: c(s, t), rounds each station was selected in before round t.
            rng: the mechanism's random stream.
        """
        ...

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Return w(t + 1) from w(t) and the returned models; w(t) itself when none returned.

        ``selected`` is all of S(t): the floor picks count like the mechanism's own choices, and get
        the mechanism's own weights (Ch3 3.4.5).
        """
        ...

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Learn from the finished round, for example F3AST's rate update (Eq 3.10).

        Args:
            t: the round.
            selected: all of S(t), floor picks included.
            returned: the stations that answered.
            times: d(s, t) of every station in ``returned`` and of no other one: the server never
                learns how long a station would have taken that did not answer.
        """
        ...

    def state_for_log(self) -> SelectorState:
        """Return what the run records keep about the round that just finished."""
        ...

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return everything the mechanism learned so far, for a saved point.

        It is asked after ``observe``. What ``reset`` sets and what the round loop passes in every
        round is left out, and so is the random stream, which the round loop saves itself.

        Returns:
            Copies by name, empty for a mechanism that learns nothing.
        """
        ...

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Go on from a saved state, after ``reset`` with the same run context.

        The next round then selects and averages as if the run had never stopped. The tests check
        this for every mechanism in the registry.

        Args:
            state: what :meth:`state_to_save` returned.
        """
        ...
