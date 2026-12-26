"""Turn the ``selection`` section of a config into a ready mechanism and its random stream.

This is the only place that knows which mechanism is the baseline. A round loop calls these two
functions once per run and then works with any mechanism the same way.
"""

from __future__ import annotations

import numpy as np

from ambagai.config import registry as reg
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import SeedStreams
from ambagai.selection.base import Selector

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
    return _with_floor(mechanism(config.selection), config.effective_rho)


def selection_stream(config: ResolvedConfig, streams: SeedStreams) -> np.random.Generator:
    """Return the random stream to pass to ``select``.

    The baseline and the adapted mechanisms have separate streams, so neither moves the numbers of
    the other (plan chapter 09).

    Args:
        config: the resolved run config.
        streams: the run's streams.

    Returns:
        ``baseline_select`` for the baseline and ``mechanism_select`` for any other mechanism.
    """
    if config.selection.mechanism == BASELINE:
        return streams.baseline_select
    return streams.mechanism_select
