"""Decide whether a finding of Experiment 3 holds in every sensitivity run (Ch3 3.5.5, T-STAT-05).

A finding is one measure in one scenario: how the adapted mechanism differs from the baseline. Its
direction is the sign of the mean difference::

    direction = sign of (mean of the mechanism - mean of the baseline)

The finding is robust when this sign is the same in the main run and in every variant. With +0.05
in the main run and +0.04, +0.06 and +0.01 in three variants it is. With -0.01 in one of them it is
not.

"Robust" is about the direction alone. A difference that is only noise is robust too when the noise
has the same sign everywhere, which is likely, because all sets of runs share their seeds. So read
it together with the intervals.

What Ch3 does not say was settled before any sensitivity run was looked at. Each is an
``ASSUMPTION`` with its reason in plan chapter 15:

- **A difference of zero** is no direction. In the main run there is then nothing that could hold.
  In a variant the direction is lost: the finding is not robust, and it did not flip either.
- **A small difference counts like a large one.** Beside every flip it is said whether both
  intervals leave out zero. That is no test, and for a measure without a p value no significance.
- **A variant without numbers** leaves the answer open, unless another variant has settled it: one
  difference with another sign is enough for a no.
- **A verdict that cannot be decided** is no verdict, so it neither repeats nor changes another one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from ambagai.stats.ci import MeanInterval
from ambagai.stats.compare import PairedResult
from ambagai.stats.events import log_finding, log_robustness, log_same_verdict
from ambagai.stats.outperform import Verdict

# A mean this small beside its interval, or beside 1, is the rounding of a zero and no direction.
_NOTHING = 1e-12


class Direction(StrEnum):
    """Which way a difference points: the mechanism minus the baseline."""

    up = "+"
    down = "-"
    flat = "0"


class Answer(StrEnum):
    """Whether something is the same in every sensitivity run as in the main run."""

    yes = "yes"
    no = "no"
    # A set of runs has no numbers, and the others do not settle it.
    cannot_tell = "cannot tell"
    # The main run has a difference of exactly zero.
    no_direction = "no direction"


def direction_of(difference: MeanInterval | None) -> Direction | None:
    """Say which way a difference points.

    Args:
        difference: the mean difference with its interval; None when there is no pair.

    Returns:
        The direction, or None without a difference.
    """
    if difference is None:
        return None
    ends = [abs(end) for end in (difference.low, difference.high) if end is not None]
    if abs(difference.mean) <= _NOTHING * max([1.0, *ends]):
        return Direction.flat
    return Direction.up if difference.mean > 0 else Direction.down


def leaves_out_zero(difference: MeanInterval) -> bool:
    """Whether the whole interval lies on one side of zero. A single seed has no interval."""
    if difference.low is None or difference.high is None:
        return False
    return difference.low > 0 or difference.high < 0


_OPPOSITE = {Direction.up: Direction.down, Direction.down: Direction.up}


# ------------------------------------------------------------------------------------- one finding
@dataclass(frozen=True)
class Finding:
    """One measure in one scenario, in the main run and in every variant.

    Attributes:
        scenario: the scenario's label.
        metric: the measure's name.
        main: what the main run found; None when it has no numbers.
        variants: the same for each variant, by its name.
    """

    scenario: str
    metric: str
    main: PairedResult | None
    variants: Mapping[str, PairedResult | None]

    @property
    def direction(self) -> Direction | None:
        """Which way the main run points."""
        return _direction(self.main)

    def _where(self, is_so: Callable[[Direction | None], bool]) -> list[str]:
        """Name the variants whose direction fits a condition."""
        return [name for name, one in self.variants.items() if is_so(_direction(one))]

    @property
    def flips(self) -> list[str]:
        """The variants that point the opposite way."""
        opposite = _OPPOSITE.get(self.direction) if self.direction else None
        return self._where(lambda found: found is not None and found is opposite)

    @property
    def lost(self) -> list[str]:
        """The variants in which the difference of the main run is exactly zero."""
        if self.direction not in _OPPOSITE:
            return []
        return self._where(lambda found: found is Direction.flat)

    @property
    def open(self) -> list[str]:
        """The variants without a number for this finding."""
        return self._where(lambda found: found is None)

    @property
    def robust(self) -> Answer:
        """Whether every variant points the same way as the main run."""
        if self.direction is None:
            return Answer.cannot_tell
        if self.direction is Direction.flat:
            return Answer.no_direction
        # One variant with another sign is enough for a no, whatever the missing ones will show.
        if self.flips or self.lost:
            return Answer.no
        return Answer.cannot_tell if self.open else Answer.yes

    def both_leave_out_zero(self, variant: str) -> bool:
        """Whether neither the interval of the main run nor that of a variant includes zero.

        Args:
            variant: a variant's name.

        Returns:
            False as well when one of them has no number.
        """
        other = self.variants[variant]
        if self.main is None or other is None:
            return False
        sides = (self.main.difference, other.difference)
        return all(side is not None and leaves_out_zero(side) for side in sides)


def _direction(result: PairedResult | None) -> Direction | None:
    """Say which way a comparison points; None when it was not made or has no pair."""
    return None if result is None else direction_of(result.difference)


# ------------------------------------------------------------------------------------- one verdict
@dataclass(frozen=True)
class SameVerdict:
    """The outperform verdict of one scenario, in the main run and in every variant.

    Attributes:
        scenario: the scenario's label.
        main: the verdict of the main run; None when it has none.
        variants: the same for each variant, by its name.
    """

    scenario: str
    main: Verdict | None
    variants: Mapping[str, Verdict | None]

    @property
    def changes(self) -> list[str]:
        """The variants that come to another verdict, where both can be decided."""
        main = _decided(self.main)
        return [
            name
            for name, one in self.variants.items()
            if main is not None and (other := _decided(one)) is not None and other is not main
        ]

    @property
    def open(self) -> list[str]:
        """The variants without a verdict, or with one that cannot be decided."""
        return [name for name, one in self.variants.items() if _decided(one) is None]

    @property
    def same(self) -> Answer:
        """Whether every variant comes to the verdict of the main run."""
        if _decided(self.main) is None:
            return Answer.cannot_tell
        if self.changes:
            return Answer.no
        return Answer.cannot_tell if self.open else Answer.yes


def _decided(verdict: Verdict | None) -> bool | None:
    """Return whether the mechanism outperforms, or None when nobody can say."""
    return verdict.outperforms if verdict is not None and verdict.decidable else None


# -------------------------------------------------------------------------------- the whole table
@dataclass(frozen=True)
class SetOfResults:
    """What Experiment 3, or one variant of it, found.

    Attributes:
        results: every comparison. Empty while its runs are missing or cannot be used.
        verdicts: the verdict of every scenario; empty as well.
    """

    results: Sequence[PairedResult] = ()
    verdicts: Mapping[str, Verdict] | None = None

    def result(self, scenario: str, metric: str) -> PairedResult | None:
        """Look one comparison up; None when it was not made."""
        fitting = (one for one in self.results if (one.scenario, one.metric) == (scenario, metric))
        return next(fitting, None)

    def verdict(self, scenario: str) -> Verdict | None:
        """Look one verdict up; None when there is none."""
        return (self.verdicts or {}).get(scenario)


@dataclass(frozen=True)
class Robustness:
    """Whether the findings of Experiment 3 hold.

    Attributes:
        findings: one per scenario and measure.
        verdicts: one per scenario.
    """

    findings: list[Finding]
    verdicts: list[SameVerdict]

    def verdict_of(self, scenario: str) -> SameVerdict:
        """Return the verdicts of one scenario."""
        return next(one for one in self.verdicts if one.scenario == scenario)


def judge_robustness(
    main: SetOfResults,
    variants: Mapping[str, SetOfResults],
    scenarios: Sequence[str],
    metrics: Sequence[str],
) -> Robustness:
    """Hold every finding and every verdict of the main run against all variants.

    Args:
        main: what Experiment 3 found.
        variants: what each variant found, by its name. One without numbers has to be here too, so
            that it is seen to be missing.
        scenarios: every scenario, also one that no set of runs has yet.
        metrics: every measure that is compared.

    Returns:
        One finding per scenario and measure and one verdict per scenario, in the given order.
    """
    findings = [
        Finding(
            scenario,
            metric,
            main.result(scenario, metric),
            {name: one.result(scenario, metric) for name, one in variants.items()},
        )
        for scenario in scenarios
        for metric in metrics
    ]
    verdicts = [
        SameVerdict(
            scenario,
            main.verdict(scenario),
            {name: one.verdict(scenario) for name, one in variants.items()},
        )
        for scenario in scenarios
    ]
    for finding in findings:
        log_finding(finding)
    for verdict in verdicts:
        log_same_verdict(verdict)
    found = Robustness(findings, verdicts)
    log_robustness(found)
    return found
