"""Class weights from a station's own training labels (Ch3 3.4.7, plan chapter 08).

Surge and below-usual months are rare, so without weights a model could ignore them and still
have a low loss. The weights are computed at each station from its own labels, so no label counts
leave the station.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ambagai.data.labels import CLASS_NAMES

N_CLASSES = len(CLASS_NAMES)


def balanced_weights(labels: np.ndarray) -> np.ndarray:
    """Give every level that occurs the same total weight (``per_station_balanced``).

        weight(c) = n(s) / ( C(s) * n(s, c) )

    n(s) is the number of rows, C(s) the number of levels that occur and n(s, c) the rows of
    level c. With 200 rows, 3 levels and 20 surge rows, surge gets 200 / (3 x 20) = 3.33, and 170
    usual rows give usual 200 / (3 x 170) = 0.39. The weights of all rows add up to n(s).

    A level that never occurs gets 0. It is not in the station's loss either way, and the
    formula would divide by zero. With a single level its weight is n / (1 x n) = 1.

    Args:
        labels: Level codes of the training rows.

    Returns:
        One weight per level; all 0 when there are no rows.
    """
    counts = np.bincount(labels, minlength=N_CLASSES)
    present = counts > 0
    weights = np.zeros(N_CLASSES)
    weights[present] = labels.size / (present.sum() * counts[present])
    return weights


def equal_weights(labels: np.ndarray) -> np.ndarray:
    """Give every level weight 1, so the loss is not weighted (``none``, ablation only).

    Args:
        labels: Level codes; not used, kept so every option is called the same way.

    Returns:
        A 1 for every level.
    """
    return np.ones(N_CLASSES)


# train.class_weights option -> the function that computes it
CLASS_WEIGHTINGS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "per_station_balanced": balanced_weights,
    "none": equal_weights,
}
