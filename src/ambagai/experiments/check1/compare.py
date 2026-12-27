"""Set the federated runs of validation check 1 beside the pooled trainings of the same seeds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ambagai.experiments.check1.effort import Effort
from ambagai.experiments.check1.pooled import curve_of, pooled_folder, read_pooled
from ambagai.logging.finished_run import open_run


@dataclass(frozen=True)
class SeedCurves:
    """Both trainings of one seed.

    Attributes:
        seed: the seed.
        federated: one row per round with ``round``, ``val_ba`` and ``n_averaged``, the number of
            stations whose update was averaged.
        pooled: one row per pass with ``passes``, ``train_loss``, ``train_ba`` and ``val_ba``.
        effort: how long both train.
    """

    seed: int
    federated: pd.DataFrame
    pooled: pd.DataFrame
    effort: Effort

    @property
    def federated_final(self) -> float:
        """Validation balanced accuracy after the last round."""
        return float(self.federated["val_ba"].iloc[-1])

    def pooled_after(self, passes: int) -> float:
        """Return the pooled model's validation balanced accuracy after some passes.

        Args:
            passes: how many, from 1.

        Returns:
            The score.
        """
        return float(self.pooled.set_index("passes")["val_ba"].loc[passes])


def _federated_curve(run_folder: Path) -> pd.DataFrame:
    """Read the rounds of a finished run."""
    rounds = open_run(run_folder).rounds(["round", "val_ba", "aggregated"])
    return rounds.assign(n_averaged=rounds["aggregated"].map(len)).drop(columns="aggregated")


def read_seed(run_folder: Path, seed: int) -> SeedCurves:
    """Read both trainings of one seed.

    Args:
        run_folder: the finished federated run.
        seed: its seed.

    Returns:
        Their curves.
    """
    record: dict[str, Any] = read_pooled(pooled_folder(run_folder))
    return SeedCurves(
        seed=seed,
        federated=_federated_curve(run_folder),
        pooled=curve_of(record),
        effort=Effort(**record["effort"]),
    )


@dataclass(frozen=True)
class Comparison:
    """One way of comparing, over all seeds.

    Attributes:
        name: ``equal_passes`` or ``equal_steps``.
        passes: how many passes the pooled model trained.
        scores: one row per seed: ``seed``, ``federated``, ``pooled`` and ``gap``
            (federated - pooled).
    """

    name: str
    passes: int
    scores: pd.DataFrame

    @property
    def gap(self) -> float:
        """The gap between the two means, federated - pooled."""
        return float(self.scores["gap"].mean())


def compare(name: str, seeds: Sequence[SeedCurves]) -> Comparison:
    """Compare the final federated scores with the pooled ones for one way of comparing.

    Args:
        name: ``equal_passes`` or ``equal_steps``.
        seeds: both trainings of every seed, at least one.

    Returns:
        The scores and their gap.
    """
    passes = seeds[0].effort.passes[name]
    scores = pd.DataFrame(
        {
            "seed": [one.seed for one in seeds],
            "federated": [one.federated_final for one in seeds],
            "pooled": [one.pooled_after(passes) for one in seeds],
        }
    )
    return Comparison(name, passes, scores.assign(gap=scores["federated"] - scores["pooled"]))
