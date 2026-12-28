"""Named random streams (plan chapter 09, T-ENG-01)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ambagai.engine.seeds import STREAM_NAMES, SeedStreams, derive_streams

RUNNING = [name for name in STREAM_NAMES if name != "local"]


def first_numbers(streams: SeedStreams) -> dict[str, tuple[float, ...]]:
    """The first five draws of every running stream."""
    return {name: tuple(getattr(streams, name).random(5)) for name in RUNNING}


def test_the_plan_streams_exist_in_a_fixed_order() -> None:
    """The names of plan 09. Their order is part of every saved result, so it is pinned here."""
    assert STREAM_NAMES == (
        "model_init", "availability", "timing", "baseline_select", "mechanism_select", "local",
        "round_noise", "floor_ties",
    )  # fmt: skip


def test_streams_are_the_children_of_the_seed_sequence() -> None:
    """Each stream is the child that ``SeedSequence(seed).spawn`` gives at the name's position."""
    children = np.random.SeedSequence(3).spawn(len(STREAM_NAMES))
    expected = np.random.Generator(np.random.PCG64(children[1])).random(5)
    assert derive_streams(3).availability.random(5).tolist() == expected.tolist()


def test_adding_later_streams_moved_no_earlier_stream() -> None:
    """The six streams of plan 09 are still the first six children, as before the later ones."""
    children = np.random.SeedSequence(4).spawn(6)
    streams = derive_streams(4)
    for name, child in zip(STREAM_NAMES[:5], children[:5], strict=True):
        expected = np.random.Generator(np.random.PCG64(child)).random(5)
        assert getattr(streams, name).random(5).tolist() == expected.tolist(), name
    local = np.random.SeedSequence(4, spawn_key=(5, 3, 8))
    expected = np.random.Generator(np.random.PCG64(local)).random(5)
    assert streams.local(3, 8).random(5).tolist() == expected.tolist()


def test_same_seed_gives_the_same_streams_and_another_seed_does_not() -> None:
    """Two derivations from seed 7 agree on every stream; seed 8 differs on every stream."""
    first, again, other = (first_numbers(derive_streams(seed)) for seed in (7, 7, 8))
    assert first == again
    assert all(first[name] != other[name] for name in RUNNING)


def test_streams_differ_from_each_other() -> None:
    """No two streams of one seed give the same numbers."""
    assert len(set(first_numbers(derive_streams(0)).values())) == len(RUNNING)


def test_drawing_from_one_stream_leaves_the_others_alone() -> None:
    """A mechanism that draws a lot does not move the availability stream."""
    untouched, busy = derive_streams(5), derive_streams(5)
    busy.mechanism_select.random(10_000)
    assert untouched.availability.random(5).tolist() == busy.availability.random(5).tolist()


def test_the_streams_go_on_from_where_they_were() -> None:
    """The states survive a file, and every running stream then draws the same numbers."""
    streams = derive_streams(3)
    for number, name in enumerate(RUNNING):
        getattr(streams, name).random(number)
    states = json.loads(json.dumps(streams.states()))
    assert list(states) == RUNNING
    again = derive_streams(3)
    again.go_to(states)
    assert first_numbers(again) == first_numbers(streams)


def test_local_depends_only_on_seed_station_and_round() -> None:
    """Station 4 in round 9 gets the same numbers whatever was drawn or asked for before."""
    plain, busy = derive_streams(1), derive_streams(1)
    for station in (0, 1, 2, 46):
        busy.local(station, 9).random(100)
    busy.model_init.random(100)
    assert plain.local(4, 9).random(5).tolist() == busy.local(4, 9).random(5).tolist()


def test_local_differs_between_stations_rounds_and_seeds() -> None:
    """Every (seed, station, round) has its own numbers; swapping station and round counts too."""
    keys = [(0, 1, 2), (0, 2, 1), (0, 1, 3), (1, 1, 2), (0, 0, 0)]
    draws = {tuple(derive_streams(seed).local(s, t).random(3)) for seed, s, t in keys}
    assert len(draws) == len(keys)


def test_local_changes_when_only_the_station_or_only_the_round_changes() -> None:
    """In round 2 stations 0, 1 and 46 differ; station 1 differs between rounds 1, 2 and 150."""
    streams = derive_streams(0)
    same_round = {tuple(streams.local(station, 2).random(3)) for station in (0, 1, 46)}
    same_station = {tuple(streams.local(1, round_number).random(3)) for round_number in (1, 2, 150)}
    assert len(same_round) == 3
    assert len(same_station) == 3


@pytest.mark.parametrize("seed", [-1, 1.5, "3", None])
def test_bad_seed_is_named(seed: object) -> None:
    """A seed that is negative or not a whole number is refused with the word ``seed``."""
    with pytest.raises(ValueError, match="seed must be"):
        derive_streams(seed)  # type: ignore[arg-type]


def test_bad_station_or_round_is_named() -> None:
    """The message says which of the two numbers is wrong."""
    streams = derive_streams(0)
    with pytest.raises(ValueError, match="station must be 0 or more"):
        streams.local(-1, 1)
    with pytest.raises(ValueError, match="round must be a whole number"):
        streams.local(0, 1.5)  # type: ignore[arg-type]
