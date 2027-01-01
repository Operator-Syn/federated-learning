"""The run context and the selector interface (plan chapters 02 and 07, T-SEL-01)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.selection.base import (
    Params,
    RunContext,
    SelectionError,
    Selector,
    SelectorState,
)
from ambagai.selection.baseline import BaselineFedAvg
from ambagai.selection.build import build_selector, selection_stream
from ambagai.selection.f3ast import F3AST
from ambagai.selection.floor import ParticipationFloor


def config_for(mechanism: str, rho: float = 0.10) -> ResolvedConfig:
    """A resolved config with one mechanism and floor."""
    return ResolvedConfig.model_validate(
        {"selection": {"mechanism": mechanism, "floor": {"rho": rho}}}
    )


class RateSelector:
    """A made-up mechanism with F3AST's shape: it sees availability and keeps rates.

    It exists to show that the interface can carry what the M5 mechanisms need: a state that starts
    from K and T, an update after the round, and a report of the values the round used.
    """

    name = "made_up"
    sees_availability = True

    def reset(self, ctx: RunContext) -> None:
        """Start every rate at K / stations and the step at 1 / T."""
        self.step = 1 / ctx.T
        self.rate = np.full(ctx.n_stations, ctx.K / ctx.n_stations)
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
        """Take the candidates with the lowest rate."""
        self.used = self.rate.copy()
        return sorted(candidates, key=lambda station: (self.rate[station], station))[:k]

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Keep the global model."""
        return w_global

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Move each rate towards 1 when selected and towards 0 otherwise."""
        chosen = np.isin(np.arange(self.rate.size), selected)
        self.rate = (1 - self.step) * self.rate + self.step * chosen

    def state_for_log(self) -> SelectorState:
        """Report the rates the round used."""
        return {"rate": self.used}

    def state_to_save(self) -> dict[str, np.ndarray]:
        """The rates; the step follows from the run's settings."""
        return {"rate": self.rate}

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Take the rates back."""
        self.rate = state["rate"].copy()


# -------------------------------------------------------------------------------- run context
def test_the_context_carries_the_rows_the_sizes_and_the_streams() -> None:
    """Issue #56: n(s), K, T and the named streams are all there."""
    streams = derive_streams(0)
    ctx = RunContext(n_train=np.arange(1, 48), K=10, T=150, streams=streams, median_time=12.0)
    assert ctx.n_stations == 47
    assert (ctx.K, ctx.T) == (10, 150)
    assert ctx.n_train[46] == 47
    assert ctx.streams is streams
    assert ctx.median_time == 12.0


@pytest.mark.parametrize(
    ("n_train", "message"),
    [
        (np.array([], dtype=int), "one training-row count per station"),
        (np.ones((2, 2), dtype=int), "one training-row count per station"),
        (np.array([1.5, 2.0]), "whole numbers"),
        (np.array([3, -1, 4, -2]), r"negative at stations \[1, 3\]"),
    ],
)
def test_unusable_row_counts_stop_with_a_reason(n_train: np.ndarray, message: str) -> None:
    """Each kind of bad count names what is wrong."""
    with pytest.raises(SelectionError, match=message):
        RunContext(n_train=n_train, K=1, T=1, streams=derive_streams(0), median_time=12.0)


def test_a_station_without_training_rows_is_allowed() -> None:
    """It keeps its position, so the other stations keep theirs."""
    assert (
        RunContext(
            np.array([5, 0, 3]), K=3, T=1, streams=derive_streams(0), median_time=12.0
        ).n_stations
        == 3
    )


@pytest.mark.parametrize(("k", "t"), [(0, 1), (4, 1), (1, 0)])
def test_k_and_t_must_fit_the_run(k: int, t: int) -> None:
    """K above the number of stations, and K or T below 1, are refused."""
    with pytest.raises(SelectionError):
        RunContext(np.array([5, 1, 3]), K=k, T=t, streams=derive_streams(0), median_time=12.0)


@pytest.mark.parametrize("median_time", [0.0, -3.0, float("nan"), float("inf")])
def test_the_median_time_must_be_a_time(median_time: float) -> None:
    """A mechanism may divide by it, so 0 and values that are no number are refused."""
    with pytest.raises(SelectionError, match="median station time must be a number above 0"):
        RunContext(np.array([5]), K=1, T=1, streams=derive_streams(0), median_time=median_time)


# ---------------------------------------------------------------------------------- interface
def test_a_mechanism_with_state_fits_the_interface() -> None:
    """Two rounds of a rate-keeping mechanism, by hand.

    Two stations, K = 1, T = 2: both rates start at 1 / 2 = 0.5 and the step is 1 / 2 = 0.5. Round
    1 takes station 0, so its rate becomes 0.5 x 0.5 + 0.5 = 0.75 and the other's 0.25. Round 2
    therefore takes station 1, and the log shows the rates round 2 started with.
    """
    selector: Selector = RateSelector()
    ctx = RunContext(np.array([1, 1]), K=1, T=2, streams=derive_streams(0), median_time=12.0)
    selector.reset(ctx)
    counts, rng = np.zeros(2, dtype=int), ctx.streams.mechanism_select
    assert selector.select(1, [0, 1], [0, 1], 1, counts, rng) == [0]
    selector.observe(1, [0], [0], {0: 4.0})
    assert selector.select(2, [0, 1], [0, 1], 1, counts, rng) == [1]
    selector.observe(2, [1], [1], {1: 4.0})
    assert selector.state_for_log().get("rate", np.array([])).tolist() == [0.75, 0.25]


def test_a_mechanism_goes_on_with_the_state_it_saved() -> None:
    """A new object that gets the saved state ends its next round like the first one."""
    ctx = RunContext(np.array([1, 1, 1]), K=1, T=4, streams=derive_streams(0), median_time=12.0)
    first, second = RateSelector(), RateSelector()
    for selector in (first, second):
        selector.reset(ctx)
    first.observe(1, [2], [2], {2: 4.0})
    second.restore(first.state_to_save())
    for selector in (first, second):
        selector.observe(2, [0], [0], {0: 4.0})
    assert first.rate.tolist() == second.rate.tolist()


# ------------------------------------------------------------------------------------ builder
def test_the_config_string_builds_the_baseline_without_a_floor() -> None:
    """The default rho is 0.10, and the baseline ignores it."""
    selector = build_selector(config_for("baseline_fedavg", rho=0.10))
    assert isinstance(selector, BaselineFedAvg)
    assert (selector.name, selector.sees_availability) == ("baseline_fedavg", False)


@pytest.mark.parametrize(
    ("name", "sees_availability"), [("f3ast", True), ("rbcs_f", True), ("e3cs", False)]
)
def test_every_adapted_mechanism_is_built(name: str, sees_availability: bool) -> None:
    """Only E3CS chooses without knowing who is online (Ch3 3.4.5)."""
    selector = build_selector(config_for(name))
    assert (selector.name, selector.sees_availability) == (name, sees_availability)


def test_the_floor_is_there_when_rho_is_above_0() -> None:
    """The floor keeps the name of the mechanism inside; rho = 0 is the bare mechanism."""
    floored = build_selector(config_for("f3ast", rho=0.10))
    assert isinstance(floored, ParticipationFloor)
    assert (floored.name, floored.sees_availability) == ("f3ast", True)
    assert isinstance(build_selector(config_for("f3ast", rho=0.0)), F3AST)


def test_the_two_sides_draw_from_their_own_stream() -> None:
    """Plan 09: ``baseline_select`` for the baseline, ``mechanism_select`` for the rest."""
    streams = derive_streams(0)
    assert selection_stream(config_for("baseline_fedavg"), streams) is streams.baseline_select
    assert selection_stream(config_for("f3ast"), streams) is streams.mechanism_select
