"""Decide whether the adapted mechanism outperforms the baseline in a scenario (RQ5, Ch3 3.5).

Ch3 asks for two things at once: the minimum participation rate is significantly higher, and the
overall balanced accuracy is not significantly lower. Both come from the Wilcoxon signed-rank test
with Holm correction.

"Not significantly lower" is not proof that the accuracy stayed the same. It says that these seeds
show no fall. The mean difference and its interval, beside the verdict in the table, say how large
a fall could still be hidden.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ambagai.config.schema import StatsConfig
from ambagai.stats.compare import HIGHER, LOWER, PairedResult
from ambagai.stats.events import log_verdict
from ambagai.stats.pairs import PairError

# The two measures of the rule in Ch3 3.5, Experiment 3.
PARTICIPATION, ACCURACY = "min_u", "overall_test_ba"


@dataclass(frozen=True)
class Verdict:
    """The verdict for one scenario.

    Attributes:
        scenario: the scenario's label.
        min_u_higher: the lowest participation rate is significantly higher.
        ba_not_lower: the overall balanced accuracy is not significantly lower.
        decidable: whether both tests could have been significant. With too few seeds or too many
            tests they cannot, and then "does not outperform" says nothing about the mechanism.
    """

    scenario: str
    min_u_higher: bool
    ba_not_lower: bool
    decidable: bool

    @property
    def outperforms(self) -> bool:
        """Whether both halves of the rule hold."""
        return self.min_u_higher and self.ba_not_lower


def _find(scenario: str, metric: str, results: Sequence[PairedResult]) -> PairedResult:
    """Take the tested comparison of one measure in one scenario.

    Raises:
        PairError: when there is none, because the rule cannot be judged without it.
    """
    for result in results:
        if (result.scenario, result.metric) == (scenario, metric) and result.p is not None:
            return result
    raise PairError(f"{scenario}: the outperform rule needs a test of {metric}")


def _could_succeed(result: PairedResult, alpha: float) -> bool:
    """Whether this test had any chance to be significant."""
    return result.smallest_corrected is not None and result.smallest_corrected <= alpha


def outperform(scenario: str, results: Sequence[PairedResult], settings: StatsConfig) -> Verdict:
    """Judge one scenario of Experiment 3.

    Args:
        scenario: the scenario's label.
        results: every comparison of the experiment, adapted minus baseline, from
            :func:`ambagai.stats.compare.compare_pairs`.
        settings: the ``stats`` section of the config.

    Returns:
        The verdict.

    Raises:
        PairError: when one of the two measures was not tested.
    """
    participation = _find(scenario, PARTICIPATION, results)
    accuracy = _find(scenario, ACCURACY, results)
    verdict = Verdict(
        scenario=scenario,
        min_u_higher=participation.outcome == HIGHER,
        ba_not_lower=accuracy.outcome != LOWER,
        decidable=all(_could_succeed(one, settings.alpha) for one in (participation, accuracy)),
    )
    log_verdict(
        scenario,
        verdict.min_u_higher,
        verdict.ba_not_lower,
        verdict.outperforms,
        verdict.decidable,
    )
    return verdict
