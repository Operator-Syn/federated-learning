"""Everything about time that is fixed before round 1 of a run, computed in one call.

An engine calls :func:`build_run_timing` once per seed, reads ``round_times`` and ``deadline`` every
round, and stores the result with :func:`ambagai.timing.timing_file.write_timing`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ambagai.config.schema import ResolvedConfig
from ambagai.timing.draws import StationSpeeds, TimingError, draw_station_speeds
from ambagai.timing.events import log_deadline
from ambagai.timing.round_time import (
    compute_deadline,
    slower_than_deadline,
    station_round_times,
)


@dataclass(frozen=True)
class RunTiming:
    """The times of one run. Arrays hold one value per station, in client order.

    Attributes:
        speeds: u(s) and b(s).
        round_times: d(s), Eq 3.15.
        deadline: D, Eq 3.16.
        model_size: B, in bytes.
    """

    speeds: StationSpeeds
    round_times: np.ndarray
    deadline: float
    model_size: int

    @property
    def median_time(self) -> float:
        """The middle one of the stations' round times d(s): half of them are faster."""
        return float(np.median(self.round_times))

    def late(self) -> np.ndarray:
        """Mark the stations with d(s) > D, True or False per station."""
        return slower_than_deadline(self.round_times, self.deadline)

    @property
    def n_slower_than_deadline(self) -> int:
        """How many stations have d(s) > D (``n_stations_d_gt_D`` in the run files)."""
        return int(self.late().sum())


def required_model_size(config: ResolvedConfig) -> int:
    """Return B, or explain how to set it.

    The size is the model's parameter count times 4 bytes, so 7,000 parameters are 28,000 bytes. It
    is filled in once a model exists (:meth:`ResolvedConfig.with_model_size`).

    Args:
        config: the resolved run config.

    Returns:
        ``timing.model_size``.

    Raises:
        TimingError: when it has not been filled in.
    """
    size = config.timing.model_size
    if size is None:
        raise TimingError(
            "timing.model_size is not set: build the model first, then use "
            "config.with_model_size(n_parameters)"
        )
    return size


def check_station_count(n_train: np.ndarray, n_clients: int) -> None:
    """Stop when a station is missing or listed twice.

    The deadline is a percentile over all stations and every array is read by position, so one
    missing station would shift the others and change D without any other sign.

    Args:
        n_train: training rows per station.
        n_clients: how many stations the study has (``fl.n_clients``).

    Raises:
        TimingError: when the two differ.
    """
    if len(n_train) != n_clients:
        raise TimingError(
            f"got training-row counts for {len(n_train)} stations, but fl.n_clients is "
            f"{n_clients}; pass one count per station, in client order (0 for a station without "
            "training rows)"
        )


def build_run_timing(
    config: ResolvedConfig, n_train: np.ndarray, rng: np.random.Generator
) -> RunTiming:
    """Draw the station speeds and derive the round times and the deadline.

    Only the ``timing`` section, ``train.local_epochs`` and the station count are read, so two
    configs that differ in their selection mechanism or availability scenario get the same times
    from the same seed.

    Args:
        config: the resolved run config, with ``timing.model_size`` filled in.
        n_train: n(s), training rows per station, in client order.
        rng: the seed's timing stream, fresh for this run.

    Returns:
        The run's times.

    Raises:
        TimingError: when the model size is not set or a station is missing.
    """
    model_size = required_model_size(config)
    check_station_count(n_train, config.fl.n_clients)
    speeds = draw_station_speeds(config.timing, len(n_train), rng)
    round_times = station_round_times(n_train, config.train.local_epochs, speeds, model_size)
    deadline = compute_deadline(round_times, config.timing)
    timing = RunTiming(speeds, round_times, deadline, model_size)
    log_deadline(timing, config)
    return timing
