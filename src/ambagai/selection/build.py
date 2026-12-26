"""Turn the ``selection`` section of a config into a ready mechanism and its random stream.

This is the only place that knows which mechanism is the baseline. A round loop calls these two
functions once per run and then works with any mechanism the same way.
"""

from __future__ import annotations

import logging

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import SeedStreams
from ambagai.logging.events import log_event
from ambagai.selection.base import Selector

_LOG = logging.getLogger(__name__)

BASELINE = "baseline_fedavg"


def _with_floor(selector: Selector, rho: float) -> Selector:
    """Put the participation floor around a mechanism.

    Args:
        selector: the mechanism.
        rho: the floor in force (``ResolvedConfig.effective_rho``).

    Returns:
        The mechanism itself when rho is 0, because a floor of 0 changes nothing (Ch3 3.4.2).

    Raises:
        NotImplementedError: when rho is above 0; the floor is built in M5 (T-SEL-05).
    """
    if rho == 0:
        return selector
    raise NotImplementedError(
        f"the participation floor (selection.floor.rho = {rho:g}) is not implemented yet "
        "(planned for M5)"
    )


def _log_selector(config: ResolvedConfig, selector: Selector) -> None:
    """Log which mechanism chooses the stations, what it may see and what it draws from.

    Args:
        config: the resolved run config.
        selector: the mechanism, ready for a run.
    """
    sees = "only stations that are online" if selector.sees_availability else "every station"
    log_event(
        _LOG,
        "mechanism_built",
        f"{selector.name} selects {config.fl.K} stations per round and may choose {sees}",
        mechanism=selector.name,
        K=config.fl.K,
        sees_availability=selector.sees_availability,
        floor_rho=config.effective_rho,
        stream=stream_name(config),
        settings=config.selection.model_dump(),
    )


def build_selector(config: ResolvedConfig) -> Selector:
    """Create the mechanism named in ``selection.mechanism``.

    Args:
        config: the resolved run config.

    Returns:
        The mechanism, with the floor around it when one applies. Call ``reset`` before round 1.

    Raises:
        NotImplementedError: when the mechanism or the floor is not built yet.
    """
    mechanism = reg.MECHANISMS.get_entry(config.selection.mechanism).resolve()
    selector = _with_floor(mechanism(config.selection), config.effective_rho)
    _log_selector(config, selector)
    return selector


def stream_name(config: ResolvedConfig) -> str:
    """Name the random stream the mechanism selects with.

    The baseline and the adapted mechanisms have separate streams, so neither moves the numbers of
    the other (plan chapter 09).

    Args:
        config: the resolved run config.

    Returns:
        ``baseline_select`` for the baseline and ``mechanism_select`` for any other mechanism.
    """
    return "baseline_select" if config.selection.mechanism == BASELINE else "mechanism_select"


def selection_stream(config: ResolvedConfig, streams: SeedStreams) -> np.random.Generator:
    """Return the random stream to pass to ``select``.

    Args:
        config: the resolved run config.
        streams: the run's streams.

    Returns:
        The stream named by :func:`stream_name`.
    """
    return getattr(streams, stream_name(config))
