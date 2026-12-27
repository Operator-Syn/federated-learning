"""What a run logs about time: the drawn speeds, what makes a station slow and the deadline.

Stations are positions here, never ids. The rules are in
``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from ambagai.config.schema import ResolvedConfig, TimingConfig
from ambagai.logging.events import log_event
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.summaries import spread

if TYPE_CHECKING:
    from ambagai.timing.draws import StationSpeeds
    from ambagai.timing.round_noise import RoundTimes
    from ambagai.timing.run_timing import RunTiming

_LOG = logging.getLogger(__name__)


# The value of ``timing.median_bandwidth`` until M4 sets the real one (T-EXP-02b): with it, training
# and upload will take equal time at a typical station. It depends on the size of the chosen model.
PLACEHOLDER_BANDWIDTH = 1.0


# ------------------------------------------------------------------------------------ the speeds
def log_speeds(speeds: StationSpeeds, option: str, origin: Mapping[str, object]) -> None:
    """Log the drawn pair of every station.

    Args:
        speeds: u(s) and b(s). They are only read.
        option: ``timing.option``.
        origin: where the pairs came from, in the option's own words.
    """
    slowest = speeds.time_per_sample.max() / speeds.time_per_sample.min()
    log_event(
        _LOG,
        "speeds_drawn",
        f"drew the speed of {speeds.bandwidth.size} stations ({option}); the slowest "
        f"computer takes {slowest:.1f} times as long per row as the fastest",
        option=option,
        stream="timing",
        drawn_from=dict(origin),
        time_per_sample=spread(speeds.time_per_sample),
        bandwidth=spread(speeds.bandwidth),
        time_per_sample_by_station=speeds.time_per_sample,
        bandwidth_by_station=speeds.bandwidth,
        fingerprint=fingerprint(speeds.time_per_sample, speeds.bandwidth),
    )


# ------------------------------------------------------------------- the round times and deadline
def has_placeholder_bandwidth(config: TimingConfig) -> bool:
    """Say whether the upload times are still made up, so that no round time is a result.

    Args:
        config: ``timing``.

    Returns:
        True until ``timing.median_bandwidth`` has its real value. Speeds from a file do not use it.
    """
    return config.option == "lognormal" and config.median_bandwidth == PLACEHOLDER_BANDWIDTH


def _warn_placeholder(config: TimingConfig) -> None:
    """Warn that the upload times are not the study's yet, as long as they are not."""
    if has_placeholder_bandwidth(config):
        log_event(
            _LOG,
            "bandwidth_is_a_placeholder",
            f"timing.median_bandwidth is still the placeholder {PLACEHOLDER_BANDWIDTH:g}, so "
            "uploads take far too long beside the training; it is set once the model is chosen "
            "(M4). Do not use the round times of this run",
            level=logging.WARNING,
            median_bandwidth=config.median_bandwidth,
        )


def log_deadline(timing: RunTiming, config: ResolvedConfig) -> None:
    """Log how long the stations usually take, what they spend it on, and the deadline.

    The share spent on the upload tells whether a slow computer or a slow connection decides who is
    late: with 6 for training and 2 for the upload it is 2 / (6 + 2) = 0.25.

    Args:
        timing: the run's usual times and deadline. They are only read.
        config: the resolved config (``timing`` and ``train.local_epochs``).
    """
    settings = config.timing
    upload = timing.model_size / timing.speeds.bandwidth
    share = spread(upload / timing.round_times)
    late = np.flatnonzero(timing.late())
    log_event(
        _LOG,
        "deadline_set",
        f"deadline {timing.deadline:.4g}; {late.size} of {timing.round_times.size} stations "
        f"usually take longer; at a typical station the upload is {100 * share['median']:.0f}% of "
        "the time",
        rule=settings.deadline_rule,
        percentile=settings.deadline_percentile,
        multiplier=settings.deadline_multiplier,
        scale=settings.deadline_scale,
        deadline=timing.deadline,
        model_size=timing.model_size,
        local_epochs=config.train.local_epochs,
        round_times=spread(timing.round_times),
        round_time_by_station=timing.round_times,
        upload_time_by_station=upload,
        training_time_by_station=timing.round_times - upload,
        upload_share=share,
        slower_than_deadline=late,
        late_updates_dropped=settings.timeout_reachable,
        fingerprint=fingerprint(timing.round_times),
    )
    _warn_placeholder(settings)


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
