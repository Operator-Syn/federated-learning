"""What a run's stations face, fixed before round 1 and shared by both approaches (Ch3 3.3.4, 3.5).

One call draws who is online in every round and how long every station takes. It is given the seed's
streams and never reads the selection settings, so the baseline and an adapted mechanism with the
same seed meet the same outages, the same station times and the same deadline.

Every array here has one column per station, in sorted station-id order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.availability.draw import RunAvailability, draw_availability
from ambagai.availability.files import write_availability
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import SeedStreams
from ambagai.timing.round_noise import RoundTimes, draw_round_times
from ambagai.timing.round_noise_files import write_round_noise
from ambagai.timing.run_timing import RunTiming, build_run_timing
from ambagai.timing.timing_file import write_timing


class StationOrderError(ValueError):
    """Two inputs of a run list different stations; the message names them."""


@dataclass(frozen=True)
class RunConditions:
    """Availability and times of one run.

    Attributes:
        availability: tiers and the ``[T, stations]`` online matrix.
        timing: each station's usual speeds and round time, and the deadline.
        round_times: each station's time in every round, equal to the usual one without noise.
    """

    availability: RunAvailability
    timing: RunTiming
    round_times: RoundTimes

    @property
    def n_rounds(self) -> int:
        """T, how many rounds were drawn."""
        return len(self.availability.online)

    def online_in_round(self, round_number: int) -> NDArray[np.bool_]:
        """Return which stations can be reached in one round, counted from 1 as in Ch3.

        Args:
            round_number: t, from 1 to T.

        Returns:
            One True or False per station.

        Raises:
            IndexError: when the run has no such round. Without the check round 0 would silently
                mean the last one.
        """
        if not 1 <= round_number <= self.n_rounds:
            raise IndexError(f"round {round_number} is not in 1 to {self.n_rounds}")
        return self.availability.online[round_number - 1]


def _positions_only_in(left: Sequence[str], right: Sequence[str]) -> list[int]:
    """Return the positions in ``left`` of the stations that ``right`` does not have.

    Positions and not ids, because the message ends up in a run's log.
    """
    return [position for position, station in enumerate(left) if station not in right]


def check_same_stations(expected: Sequence[str], found: Sequence[str]) -> None:
    """Stop when the training data and the availability draw do not list the same stations.

    The arrays are matched by position, so a station that is missing on one side would give every
    station after it another station's outages, with no other sign.

    Args:
        expected: station ids of the training data, in order.
        found: station ids of the availability draw, in order.

    Raises:
        StationOrderError: when the two lists differ in any way.
    """
    if list(expected) == list(found):
        return
    raise StationOrderError(
        "the training data and the station records list different stations or another order "
        "(by position, counted from 0: only in the training data: "
        f"{_positions_only_in(expected, found) or 'none'}; only in the records: "
        f"{_positions_only_in(found, expected) or 'none'}); run `ambagai data build` again"
    )


def draw_conditions(
    config: ResolvedConfig,
    shares: pd.DataFrame,
    station_ids: Sequence[str],
    n_train: NDArray[np.int64],
    streams: SeedStreams,
) -> RunConditions:
    """Draw everything random that both approaches share, except the initial weights.

    Args:
        config: the resolved run config, with ``timing.model_size`` filled in.
        shares: output of ``zero_allocation_shares``, one row per station.
        station_ids: the stations of the training data, sorted.
        n_train: n(s), training rows per station, in the same order.
        streams: the seed's streams, not used before.

    Returns:
        The run's availability and times.

    Raises:
        StationOrderError: when the records and the training data list different stations.
        ValueError: when a setting or a count cannot be used (the message says which).
    """
    availability = draw_availability(config, shares, streams.availability)
    check_same_stations(station_ids, availability.station_ids)
    timing = build_run_timing(config, n_train, streams.timing)
    round_times = draw_round_times(config, n_train, timing, streams.round_noise)
    return RunConditions(availability, timing, round_times)


def write_conditions(run_dir: Path, conditions: RunConditions) -> None:
    """Write the conditions into the run folder, each file completely or not at all.

    Args:
        run_dir: the run folder, created when needed.
        conditions: the run's availability and times.
    """
    write_availability(run_dir, conditions.availability)
    write_timing(run_dir, conditions.timing)
    write_round_noise(run_dir, conditions.round_times)
