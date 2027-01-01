"""See when the pooled model of validation check 1 starts to overfit.

A model overfits when it keeps getting better at the months it trains on and worse at months it has
not seen. So the score on both is followed after every pass, averaged over the seeds. The point
where the validation score is highest is shown and never used: picking it would tune the pooled
model on the validation months, which the federated model is not. The test months play no part.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from ambagai.experiments.check1.compare import SeedCurves

# One pass moves the validation score up and down by a few hundredths, because only 23 validation
# rows are below usual. The mean over a few neighbours shows the trend.
NEIGHBOURS = 5


@dataclass(frozen=True)
class Overfitting:
    """How the pooled model does on the months it trains on and on the validation months.

    Attributes:
        curve: one row per pass, the mean over the seeds: ``passes``, ``train_loss``, ``train_ba``,
            ``val_ba`` and ``val_trend``, the mean of ``val_ba`` over the passes around it.
        peak: the pass with the highest ``val_trend``, the first one when several share it.
    """

    curve: pd.DataFrame
    peak: int

    @property
    def last(self) -> int:
        """The last pass."""
        return int(self.curve["passes"].iloc[-1])

    def at(self, passes: int) -> dict[str, float]:
        """Return the scores after some passes.

        Args:
            passes: how many, from 1.

        Returns:
            The values of that row of :attr:`curve`.
        """
        row = self.curve.loc[self.curve["passes"] == passes].iloc[0]
        return {str(name): float(value) for name, value in row.items()}

    @property
    def is_seen(self) -> bool:
        """Whether the end is better on the training months and worse on the validation months."""
        best, end = self.at(self.peak), self.at(self.last)
        return end["train_ba"] > best["train_ba"] and end["val_trend"] < best["val_trend"]


def trend(scores: pd.Series) -> pd.Series:
    """Average every score with its neighbours, two on either side where they exist."""
    return scores.rolling(NEIGHBOURS, center=True, min_periods=1).mean()


def find_overfitting(seeds: Sequence[SeedCurves]) -> Overfitting:
    """Follow the pooled models of all seeds pass by pass.

    Args:
        seeds: both trainings of every seed, at least one.

    Returns:
        The mean curve and the pass from which the validation score goes down.
    """
    curve = pd.concat([one.pooled for one in seeds]).groupby("passes", as_index=False).mean()
    curve = curve.assign(val_trend=trend(curve["val_ba"]))
    return Overfitting(curve, int(curve["passes"].iloc[curve["val_trend"].to_numpy().argmax()]))


def passes_to_show(found: Overfitting, marked: Sequence[int]) -> list[int]:
    """Pick the passes for the table: the first, the marked ones, the peak and some in between.

    Args:
        found: the curve.
        marked: passes the report speaks about.

    Returns:
        The passes in ascending order, each once.
    """
    between = [round(found.last * part) for part in (0.1, 0.25, 0.5, 1.0)]
    return sorted({1, found.peak, *marked, *between} - {0})
