"""Play rounds with a mechanism and no model, for the tests of the adapted mechanisms."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.loader import load_config
from ambagai.engine.seeds import derive_streams
from ambagai.selection.base import RunContext, Selector

STATIONS = 47
ROWS = np.arange(100, 100 + STATIONS)
MODEL = [np.zeros(3, dtype=np.float32)]


@dataclass
class Played:
    """What a few rounds left behind.

    Attributes:
        selected: S(t) of every round.
        states: what the mechanism reported about every round.
        models: w(t + 1) of every round.
    """

    selected: list[list[int]] = field(default_factory=list)
    states: list[dict[str, Any]] = field(default_factory=list)
    models: list[np.ndarray] = field(default_factory=list)


def context_of(k: int = 10, t: int = 150, seed: int = 0, median_time: float = 100.0) -> RunContext:
    """Return what a run of these tests tells a mechanism before round 1."""
    return RunContext(ROWS, K=k, T=t, streams=derive_streams(seed), median_time=median_time)


def state_of(selector: Selector) -> dict[str, Any]:
    """Return what the mechanism reports about its last round, by name."""
    return dict(selector.state_for_log())


def started(
    mechanism: str, seed: int = 0, **settings: float
) -> tuple[Selector, np.random.Generator]:
    """Return a mechanism ready for round 1, without a floor, and its random stream.

    Args:
        mechanism: its name in the config.
        seed: the seed of the streams.
        settings: ``K`` and ``T`` of the run, and any key of the mechanism's own section.
    """
    k, t = int(settings.pop("K", 10)), int(settings.pop("T", 150))
    own = [f"selection.{mechanism}.{key}={value}" for key, value in settings.items()]
    config = load_config(overrides=[f"selection.mechanism={mechanism}", f"fl.K={k}", *own])
    selector = reg.MECHANISMS.get_entry(mechanism).resolve()(config.selection)
    context = context_of(k, t, seed)
    selector.reset(context)
    return selector, context.streams.mechanism_select


def play(
    selector: Selector,
    rng: np.random.Generator,
    online: np.ndarray,
    times: np.ndarray,
    k: int = 10,
    first: int = 1,
    broken: Sequence[int] = (),
) -> Played:
    """Play one round per row of ``online``.

    Every station that is online answers with a model in which every value is 1, except the broken
    ones, whose update the server rejects.

    Args:
        selector: the mechanism, started.
        rng: its random stream.
        online: who is online, one row per round.
        times: d(s) of every station.
        k: K.
        first: the number of the first round.
        broken: stations whose updates are never usable.

    Returns:
        What happened.
    """
    played, counts, model = Played(), np.zeros(STATIONS, dtype=int), MODEL
    for t, row in enumerate(online, start=first):
        checked_in = np.flatnonzero(row).tolist()
        candidates = checked_in if selector.sees_availability else list(range(STATIONS))
        selected = selector.select(t, candidates, checked_in, k, counts, rng)
        returned = [station for station in selected if row[station]]
        usable = [station for station in returned if station not in broken]
        updates = {station: [np.ones(3, dtype=np.float32)] for station in usable}
        model = selector.aggregate(model, updates, selected, usable)
        selector.observe(t, selected, returned, {s: float(times[s]) for s in returned})
        counts[selected] += 1
        played.selected.append(selected)
        played.states.append(state_of(selector))
        played.models.append(model[0].copy())
    return played


def random_online(rounds: int, chance: float | np.ndarray = 0.7, seed: int = 1) -> np.ndarray:
    """Draw who is online, one row per round."""
    return np.random.default_rng(seed).random((rounds, STATIONS)) < chance
