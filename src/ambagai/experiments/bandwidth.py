"""Set the median upload bandwidth from the chosen model (plan chapter 15, Q7; T-EXP-02b).

Ch3 3.4.9 leaves the medians of the timing model "to be set". Yash decided on Dec 26 that training
and upload take equal time at a typical station.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import PlanError
from ambagai.timing.events import PLACEHOLDER_BANDWIDTH

_SIGNIFICANT_DIGITS = 3


def typical_rows(n_train: Mapping[str, int]) -> float:
    """Return the training rows of a typical station.

    Args:
        n_train: training rows per station.

    Returns:
        The median: half of the stations have fewer.
    """
    return float(np.median(list(n_train.values())))


def equal_time_bandwidth(
    model_bytes: float, rows: float, local_epochs: int, time_per_sample: float
) -> float:
    """Return the bandwidth with which a typical station trains as long as it uploads.

        b = B / (n x E x u)

    Uploading takes B / b and training takes n x E x u, so the two are equal for this b. With a
    model of 30,220 bytes, 191 rows, 2 epochs and 1 time unit per row, training takes
    191 x 2 x 1 = 382, and b = 30,220 / 382 = 79.1.

    Args:
        model_bytes: B, the size of the model.
        rows: n, the training rows of a typical station.
        local_epochs: E.
        time_per_sample: u, ``timing.median_time_per_sample``.

    Returns:
        The bandwidth to three significant digits. Rounding moves the split by less than 1%.
    """
    exact = model_bytes / (rows * local_epochs * time_per_sample)
    return float(f"{exact:.{_SIGNIFICANT_DIGITS}g}")


def require_bandwidth(config: ResolvedConfig) -> None:
    """Stop an experiment whose round times would mean nothing yet.

    Args:
        config: the experiment's config.

    Raises:
        PlanError: when the bandwidth is still the placeholder from before the tuning.
    """
    timing = config.timing
    if timing.option == "lognormal" and timing.median_bandwidth == PLACEHOLDER_BANDWIDTH:
        raise PlanError(
            "timing.median_bandwidth is not set yet, so uploads would take nearly all of a round; "
            "run `ambagai exp tuning --freeze` first"
        )
