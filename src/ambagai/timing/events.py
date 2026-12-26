"""What a run logs about time: the drawn speeds, what makes a station slow and the deadline.

Stations are positions here, never ids. The rules are in
``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ambagai.config.schema import TimingConfig
from ambagai.logging.events import log_event
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.summaries import spread
from ambagai.timing.draws import StationSpeeds, lognormal_bounds
from ambagai.timing.round_time import slower_than_deadline

if TYPE_CHECKING:
    from ambagai.timing.round_noise import RoundTimes
    from ambagai.timing.run_timing import RunTiming

_LOG = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------ the speeds
def _clipped(values: np.ndarray, median: float, config: TimingConfig) -> dict[str, np.ndarray]:
    """Name the stations whose draw was moved onto a bound.

    A clipped value equals the bound exactly, and a draw that hits a bound by itself practically
    never happens.

    Args:
        values: one drawn value per station.
        median: the middle value it was drawn around.
        config: the ``timing`` section.

    Returns:
        The positions at the low and at the high bound.
    """
    low, high = lognormal_bounds(median, config.sigma, config.clip_percentiles)
    return {"low": np.flatnonzero(values == low), "high": np.flatnonzero(values == high)}


def _source_facts(speeds: StationSpeeds, config: TimingConfig) -> dict[str, object]:
    """Say where the speeds came from: a measured file, or a distribution and what it clipped.

    Args:
        speeds: the drawn pairs.
        config: the ``timing`` section.

    Returns:
        The values that only this option has.
    """
    if config.option != "lognormal":
        return {"trace_file": config.trace_file}
    return {
        "sigma": config.sigma,
        "clip_percentiles": config.clip_percentiles,
        "clipped": {
            "time_per_sample": _clipped(
                speeds.time_per_sample, config.median_time_per_sample, config
            ),
            "bandwidth": _clipped(speeds.bandwidth, config.median_bandwidth, config),
        },
    }


def log_speeds(speeds: StationSpeeds, config: TimingConfig) -> None:
    """Log the drawn pair of every station.

    Args:
        speeds: u(s) and b(s). They are only read.
        config: the ``timing`` section.
    """
    slowest = speeds.time_per_sample.max() / speeds.time_per_sample.min()
    log_event(
        _LOG,
        "speeds_drawn",
        f"drew the speed of {speeds.bandwidth.size} stations ({config.option}); the slowest "
        f"computer takes {slowest:.1f} times as long per row as the fastest",
        option=config.option,
        stream="timing",
        time_per_sample=spread(speeds.time_per_sample),
        bandwidth=spread(speeds.bandwidth),
        drawn_from=_source_facts(speeds, config),
        fingerprint=fingerprint(speeds.time_per_sample, speeds.bandwidth),
    )


# ------------------------------------------------------------------- the round times and deadline
def log_deadline(timing: RunTiming, config: TimingConfig) -> None:
    """Log how long the stations usually take, what they spend it on, and the deadline.

    The share spent on the upload tells whether a slow computer or a slow connection decides who is
    late: with 6 for training and 2 for the upload it is 2 / (6 + 2) = 0.25.

    Args:
        timing: the run's usual times and deadline. They are only read.
        config: the ``timing`` section.
    """
    upload = timing.model_size / timing.speeds.bandwidth
    late = np.flatnonzero(slower_than_deadline(timing.round_times, timing.deadline))
    log_event(
        _LOG,
        "deadline_set",
        f"deadline {timing.deadline:.4g}; {late.size} of {timing.round_times.size} stations "
        "usually take longer",
        rule=config.deadline_rule,
        percentile=config.deadline_percentile,
        multiplier=config.deadline_multiplier,
        scale=config.deadline_scale,
        deadline=timing.deadline,
        model_size=timing.model_size,
        round_times=spread(timing.round_times),
        upload_share=spread(upload / timing.round_times),
        slower_than_deadline=late,
        late_updates_dropped=config.timeout_reachable,
        fingerprint=fingerprint(timing.round_times),
    )


def log_round_times(times: RoundTimes) -> None:
    """Log whether the times change from round to round, and how many are past the deadline.

    Args:
        times: every station's time in every round. They are only read.
    """
    if times.level == 0:
        message = "every station takes its usual time in every round"
        drawn: dict[str, object] = {}
    else:
        late = times.late()
        message = f"station times change every round (level {times.level:g})"
        drawn = {
            "stream": "round_noise",
            "times": spread(times.times),
            "late_station_rounds": int(late.sum()),
            "late_rounds_by_station": late.sum(axis=0),
            "fingerprint": fingerprint(times.times),
        }
    log_event(_LOG, "round_times_fixed", message, noise_level=times.level, noise=drawn)
