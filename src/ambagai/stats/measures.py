"""The measures that two approaches are compared on, by the name the settings use (Ch3 Table 3.4).

A paired comparison needs one number per run. This is the one list of what those numbers are, so the
settings (``stats.tested``), the tests and the tables call each of them the same.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

Summary = Mapping[str, Any]


class NoReaderError(LookupError):
    """A measure is not in ``summary.json``. The message says where it comes from."""


def _not_in_summary(_: Summary) -> float:
    """Stand in for the time to tau, which a run cannot know."""
    raise NoReaderError(
        "time_to_tau is not in summary.json: work it out from the rounds and results/tau.json "
        "with ambagai.metrics.threshold"
    )


@dataclass(frozen=True)
class Measure:
    """One number per run.

    Attributes:
        label: its name in a table.
        read: takes the number from the fields of a run's ``summary.json``.
        may_be_missing: whether a run can lack it for a good reason. Then its pair is left out;
            for every other measure a missing value stops the comparison.
    """

    label: str
    read: Callable[[Summary], float]
    may_be_missing: bool = False


MEASURES: dict[str, Measure] = {
    "overall_test_ba": Measure("Test BA", lambda run: run["overall_test_ba"]),
    "overall_val_ba": Measure("Validation BA", lambda run: run["overall_val_ba_final"]),
    "min_u": Measure("Lowest u", lambda run: run["min_u"]),
    "low_tier_mean_ba": Measure("Station BA, low", lambda run: run["tier_mean_ba"]["low"]),
    # A run that never reaches tau has no time (ASSUMPTION, plan chapter 10).
    "time_to_tau": Measure("Time to tau", _not_in_summary, may_be_missing=True),
    "mean_round_duration": Measure("Round duration", lambda run: run["mean_round_duration"]),
}
