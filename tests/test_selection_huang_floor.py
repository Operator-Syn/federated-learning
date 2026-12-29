"""RBCS-F and E3CS inside the participation floor, and with a floor of 0 (T-SEL-07 to T-SEL-09)."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from ambagai.config.loader import load_config
from ambagai.config.registry import MECHANISMS
from ambagai.selection.base import Selector
from ambagai.selection.floor import ParticipationFloor
from tests.adapted_runs import ROWS, STATIONS
from tests.selection_only import Played, play_selections

BOTH = ["rbcs_f", "e3cs"]
ROUNDS = 150


def built(mechanism: str, rho: float | None, k: int = 10) -> Selector:
    """Return a mechanism with its default settings, in a floor unless ``rho`` is None."""
    config = load_config(overrides=[f"selection.mechanism={mechanism}", f"fl.K={k}"]).selection
    inner = MECHANISMS.get_entry(mechanism).resolve()(config)
    if rho is None:
        return inner
    return ParticipationFloor(inner, config.floor.model_copy(update={"rho": rho}))


def online_like_s2(seed: int) -> NDArray[np.bool_]:
    """Draw who is online with the chances of scenario S2: 16, 15 and 16 stations per tier."""
    chances = np.repeat([0.878, 0.791, 0.469], [16, 15, 16])
    return np.random.default_rng(seed).random((ROUNDS, STATIONS)) < chances


def column(played: Played, name: str) -> NDArray[Any]:
    """Return one reported value per station as a table with one row per round."""
    return np.array([dict(state)[name] for state in played.states])


# --------------------------------------------------------------------------------------- rho = 0
@pytest.mark.parametrize("mechanism", BOTH)
@pytest.mark.parametrize("seed", [0, 1])
def test_a_floor_of_0_is_the_published_mechanism(mechanism: str, seed: int) -> None:
    """Same stations, same state and same random numbers, in every round (Ch3 3.4.2)."""
    online, plain, floored = online_like_s2(seed), built(mechanism, None), built(mechanism, 0.0)
    without = play_selections(plain, online, ROWS, 10, seed)
    with_floor = play_selections(floored, online, ROWS, 10, seed)
    assert with_floor.selected == without.selected
    assert with_floor.streams.states() == without.streams.states()
    assert not any(with_floor.picks)
    for one, other in zip(with_floor.states, without.states, strict=True):
        for name, value in other.items():
            np.testing.assert_equal(dict(one)[name], value)
    np.testing.assert_equal(floored.state_to_save(), plain.state_to_save())


# ------------------------------------------------------------------------- who the floor may take
@pytest.mark.parametrize("mechanism", BOTH)
def test_an_unreachable_station_behind_is_never_a_floor_pick(mechanism: str) -> None:
    """Station 0 is behind in every round and never online, so the floor never takes it (Eq 3.12).

    E3CS does not know who is online and still draws it now and then. RBCS-F never does.
    """
    online = online_like_s2(2)
    online[:, 0] = False
    played = play_selections(built(mechanism, 0.10), online, ROWS, 10)
    for picks, row in zip(played.picks, online, strict=True):
        assert row[list(picks)].all()
    assert any(played.picks)
    assert (played.counts[0] > 0) == (mechanism == "e3cs")


@pytest.mark.parametrize("mechanism", BOTH)
@pytest.mark.parametrize("k", [5, 10])
def test_a_station_that_is_always_online_reaches_the_floor(mechanism: str, k: int) -> None:
    """0.10 x 150 = 15 selections, whatever the mechanism thinks of the station.

    With K = 5 there are 750 places for 47 x 15 = 705 selections, so the floor fills most of them.
    """
    online = np.ones((ROUNDS, STATIONS), dtype=bool)
    played = play_selections(built(mechanism, 0.10, k), online, ROWS, k)
    assert played.counts.min() >= 15
    assert played.counts.sum() == ROUNDS * k


# ------------------------------------------------------------------- what the mechanisms make of it
def test_e3cs_shares_out_the_places_the_floor_leaves() -> None:
    """The chances add up to K in every round, and a floor pick has a chance of 1."""
    played = play_selections(built("e3cs", 0.10), online_like_s2(3), ROWS, 10)
    chances = column(played, "probability")
    np.testing.assert_allclose(chances.sum(axis=1), 10)
    left = {10 - len(picks) for picks in played.picks}
    assert {0, 10} < left
    for picks, row in zip(played.picks, chances, strict=True):
        assert (row[list(picks)] == 1).all()
        others = np.delete(row, list(picks))
        # Half of an equal share of the places that are left.
        assert others.min() >= 0.5 * (10 - len(picks)) / others.size - 1e-12


def test_a_floor_pick_leaves_its_e3cs_weight_alone() -> None:
    """Only a station that E3CS drew itself, and that returned, gains weight."""
    online = online_like_s2(4)
    played = play_selections(built("e3cs", 0.10), online, ROWS, 10)
    weights = column(played, "score")
    raised = 0
    for t, (before, after) in enumerate(pairwise(weights)):
        gained = set(np.flatnonzero(after > before).tolist())
        drawn = set(played.selected[t]) - set(played.picks[t])
        assert gained <= {station for station in drawn if online[t, station]}
        assert (after >= before).all()
        raised += len(gained)
    assert raised > 100


def test_a_floor_pick_shortens_its_rbcs_f_queue() -> None:
    """The queue follows S(t), so a floor pick is served like any other station (Eq 6)."""
    played = play_selections(built("rbcs_f", 0.10), online_like_s2(5), ROWS, 10)
    queues = column(played, "queue")
    for t, (before, after) in enumerate(pairwise(queues)):
        served = np.isin(np.arange(STATIONS), played.selected[t])
        np.testing.assert_allclose(
            after, np.maximum(before + 0.75 * 10 / 47 - served, 0), atol=1e-12
        )
