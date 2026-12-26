"""What a run logs about availability: who is in which tier and how often each could be reached.

The observed share stands beside the assigned chance, because a run meets one draw and not the
average: a tier assigned 0.7 can be online in 0.66 of a run's rounds. Stations are positions here,
never ids. The rules are in ``docs/plan/12-logging-outputs-reporting.md``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.tiers import TIER_NAMES
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.fingerprint import fingerprint
from ambagai.logging.summaries import spread

if TYPE_CHECKING:
    from ambagai.availability.draw import RunAvailability

_LOG = logging.getLogger(__name__)


def longest_outages(online: NDArray[np.bool_]) -> NDArray[np.int64]:
    """Find the longest run of rounds in a row that each station was offline.

    Online, offline, offline, online, offline gives 2.

    Args:
        online: booleans of shape ``[T, stations]``.

    Returns:
        A number of rounds per station, 0 for one that was never offline.
    """
    current = np.zeros(online.shape[1], dtype=np.int64)
    longest = current.copy()
    for in_round in online:
        # An online round ends the outage; an offline one makes it a round longer.
        current = np.where(in_round, 0, current + 1)
        longest = np.maximum(longest, current)
    return longest


def _tier_facts(run: RunAvailability, tier: str) -> dict[str, object]:
    """Describe one tier: its stations, their assigned chance and how often they were online.

    Args:
        run: the run's availability.
        tier: the tier's name.

    Returns:
        The values for the event.
    """
    members = np.flatnonzero(np.array(run.tiers) == tier)
    return {
        "stations": members,
        "assigned": run.probabilities[members].mean(),
        "observed": run.online[:, members].mean(),
    }


def _rounds_with_nobody(online: NDArray[np.bool_]) -> NDArray[np.int64]:
    """List the rounds, counted from 1, in which no station could be reached."""
    return np.flatnonzero(~online.any(axis=1)) + 1


def _warn_never_online(online: NDArray[np.bool_]) -> None:
    """Warn about stations that no round could reach, so the model never learns from them."""
    never = np.flatnonzero(~online.any(axis=0))
    if never.size:
        log_event(
            _LOG,
            "stations_never_online",
            f"{never.size} stations are offline in every round, so none of them can take part",
            level=logging.WARNING,
            stations=never,
        )


def _warn_nobody_online(empty: NDArray[np.int64]) -> None:
    """Warn about rounds without any station, in which the model cannot change."""
    if empty.size:
        log_event(
            _LOG,
            "rounds_with_nobody_online",
            f"no station can be reached in {empty.size} rounds, so the model stays as it is there",
            level=logging.WARNING,
            rounds=empty,
        )


def log_availability(run: RunAvailability, config: ResolvedConfig) -> None:
    """Log the whole draw in one event, with a warning for what no mechanism could make up for.

    Args:
        run: the run's availability. It is only read.
        config: the resolved config; the ``availability`` and ``tiers`` sections are logged, such as
            how sticky an outage is in S3.
    """
    outages = longest_outages(run.online)
    n_rounds, n_stations = run.online.shape
    log_event(
        _LOG,
        "availability_drawn",
        f"scenario {run.scenario}: stations are online in {100 * run.online.mean():.1f}% of the "
        f"station rounds ({n_rounds} rounds, {n_stations} stations)",
        scenario=run.scenario,
        tier_assignment=run.assignment,
        settings={
            "availability": config.availability.model_dump(),
            "tiers": config.tiers.model_dump(),
        },
        stream="availability",
        rounds=n_rounds,
        stations=n_stations,
        tiers={tier: _tier_facts(run, tier) for tier in TIER_NAMES if tier in run.tiers},
        online_per_round=spread(run.online.sum(axis=1)),
        rounds_online_by_station=run.online.sum(axis=0),
        longest_outage_by_station=outages,
        fingerprint=fingerprint(run.online),
    )
    _warn_nobody_online(_rounds_with_nobody(run.online))
    _warn_never_online(run.online)
