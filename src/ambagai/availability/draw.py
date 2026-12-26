"""Draw a run's availability: who is in which tier, and who is online in which round.

This is the one entry point the engine calls, before round 1 (Ch3 3.3.4). It reads the ``tiers``
and ``availability`` settings and the number of rounds, never the selection mechanism, so the
baseline and the adapted mechanism face exactly the same outages under one seed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.availability.events import log_availability
from ambagai.availability.scenarios import build_scenario
from ambagai.availability.tiers import assign_tiers
from ambagai.config.schema import ResolvedConfig


@dataclass(frozen=True)
class RunAvailability:
    """Everything a run needs to know about availability. All fields share one station order.

    Attributes:
        scenario: Scenario name (``availability.scenario``).
        assignment: How stations got their tier (``tiers.assignment``).
        station_ids: Station ids, sorted; station s is column s of ``online``.
        tiers: Tier name per station.
        probabilities: Assigned long-run chance of being online per station.
        online: Booleans of shape ``[T, stations]``; row t - 1 is round t.
    """

    scenario: str
    assignment: str
    station_ids: tuple[str, ...]
    tiers: tuple[str, ...]
    probabilities: NDArray[np.float64]
    online: NDArray[np.bool_]


def draw_availability(
    config: ResolvedConfig, shares: pd.DataFrame, rng: np.random.Generator
) -> RunAvailability:
    """Assign the tiers and draw the whole availability matrix.

    The tiers come first and the matrix second, from the same stream. The record-based
    assignment draws nothing, so only a random assignment moves the stream before the matrix.

    Args:
        config: Resolved run config (``tiers``, ``availability`` and ``fl.T`` are read).
        shares: Output of ``zero_allocation_shares``, one row per station.
        rng: The seed's availability stream at its start,
            ``derive_streams(seed).availability``.

    Returns:
        The run's availability, with stations sorted by id.

    Raises:
        ValueError: when the shares or the settings cannot give every station a tier, or the
            scenario lacks a setting it needs.
    """
    assigned = assign_tiers(shares, config.tiers, rng).sort_values("station_id")
    station_tiers = tuple(assigned["tier"])
    model = build_scenario(config, station_tiers)
    availability = RunAvailability(
        scenario=config.availability.scenario,
        assignment=config.tiers.assignment,
        station_ids=tuple(assigned["station_id"]),
        tiers=station_tiers,
        probabilities=model.assigned_probability(),
        online=model.generate(config.fl.T, rng),
    )
    log_availability(availability, config)
    return availability
