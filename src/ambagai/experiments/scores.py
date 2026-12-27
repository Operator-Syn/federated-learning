"""Read the validation scores of finished runs, for choices that must not see the test months.

Ch3 3.4.10 tunes on the validation months and Ch3 3.5 keeps the test records out of every choice.
Tuning and the pilot read runs only through this module, and it has no function for a test score.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.config.loader import RESOLVED_FILENAME, load_resolved_config
from ambagai.experiments.run_state import read_summary
from ambagai.logging.runlog import ROUNDS_FILE
from ambagai.models.params import BYTES_PER_PARAMETER


def final_score(folder: Path) -> float:
    """Return the pooled validation balanced accuracy of a run's final model.

    Args:
        folder: the run folder.

    Returns:
        The score after the last round.
    """
    return float(read_summary(folder)["overall_val_ba_final"])


def score_curve(folder: Path) -> NDArray[np.float64]:
    """Return the validation balanced accuracy after every round.

    Args:
        folder: the run folder.

    Returns:
        One score per round, NaN where a round was not scored (``metrics.eval_every``).
    """
    rounds = pd.read_parquet(folder / ROUNDS_FILE, columns=["val_ba"])
    return rounds["val_ba"].to_numpy(dtype=np.float64)


def parameter_count(folder: Path) -> int:
    """Return how many parameters a run's model has.

    Args:
        folder: the run folder.

    Returns:
        The number, from the model size that the run recorded.

    Raises:
        ValueError: when the run did not record one.
    """
    size = load_resolved_config(folder / RESOLVED_FILENAME).timing.model_size
    if size is None:
        raise ValueError(f"{folder} does not say how large its model is")
    return round(size / BYTES_PER_PARAMETER)
