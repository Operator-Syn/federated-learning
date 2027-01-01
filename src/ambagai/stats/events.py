"""Log every comparison and every correction, so a p value in a table can be worked out again.

The table shows what was found. The log also has the value of every seed on both sides, the
differences, the ranks and the whole family that a p value was corrected with.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ambagai.logging.events import log_event
from ambagai.stats.ci import MeanInterval
from ambagai.stats.pairs import Comparison, Pairs
from ambagai.stats.wilcoxon import SignedRank

if TYPE_CHECKING:
    from ambagai.stats.compare import PairedResult

_LOG = logging.getLogger(__name__)


def _difference_text(difference: MeanInterval | None) -> str:
    """Write a mean difference with its interval."""
    if difference is None:
        return "no pair to compare"
    if difference.low is None or difference.high is None:
        return f"mean difference {difference.mean:+.4g} from one seed"
    return (
        f"mean difference {difference.mean:+.4g} "
        f"(95% from {difference.low:+.4g} to {difference.high:+.4g})"
    )


def _test_text(result: PairedResult) -> str:
    """Write the p values and what they say."""
    if result.p is None or result.p_corrected is None:
        return result.outcome
    note = f" ({result.note})" if result.note else ""
    return (
        f"p {result.p:.4g}, corrected for {result.family_size} tests {result.p_corrected:.4g}: "
        f"{result.outcome}{note}"
    )


def log_comparison(
    comparison: Comparison, pairs: Pairs, test: SignedRank | None, result: PairedResult
) -> None:
    """Log one comparison with everything it was made from.

    Args:
        comparison: the values of both sides.
        pairs: the differences.
        test: the outcome of the test; None when the measure is not tested.
        result: what was found.
    """
    left_out = f"; seeds {pairs.dropped} left out, a side has no value" if pairs.dropped else ""
    log_event(
        _LOG,
        "pairs_compared",
        f"{comparison.name}: {_difference_text(result.difference)}, {_test_text(result)}{left_out}",
        level=logging.WARNING if pairs.dropped else logging.INFO,
        scenario=comparison.scenario,
        metric=comparison.metric,
        first=dict(comparison.first),
        second=dict(comparison.second),
        seeds=pairs.seeds,
        differences=pairs.differences,
        dropped_seeds=pairs.dropped,
        difference=result.difference and vars(result.difference),
        test=test and vars(test),
        p_corrected=result.p_corrected,
        smallest_corrected=result.smallest_corrected,
        family=result.family,
        family_size=result.family_size,
        n_equal=result.n_equal,
        outcome=result.outcome,
    )


def log_family(
    family: str, corrected: Sequence[float], best: Sequence[float], alpha: float
) -> None:
    """Log one family of tests, and warn when none of them could have been significant.

    Args:
        family: its name.
        corrected: the corrected p values.
        best: the smallest that each could have been, given the number of seeds and tests.
        alpha: ``stats.alpha``.
    """
    hopeless = min(best) > alpha
    outcome = f"{sum(p <= alpha for p in corrected)} of {len(corrected)} tests are significant"
    warning = (
        f"; none of them could be: with these seeds the smallest corrected p is {min(best):.4g}, "
        f"above {alpha:g}. Test fewer measures, or finish every planned seed"
    )
    log_event(
        _LOG,
        "family_corrected",
        f"family {family}: {outcome}{warning if hopeless else ''}",
        level=logging.WARNING if hopeless else logging.INFO,
        family=family,
        tests=len(corrected),
        significant=sum(p <= alpha for p in corrected),
        smallest_possible=min(best),
        alpha=alpha,
        can_be_significant=not hopeless,
    )


def log_verdict(
    scenario: str, min_u_higher: bool, ba_not_lower: bool, outperforms: bool, decidable: bool
) -> None:
    """Log the answer to RQ5 for one scenario with both halves of the rule.

    Args:
        scenario: the scenario's label.
        min_u_higher: whether the lowest participation rate is significantly higher.
        ba_not_lower: whether the balanced accuracy is not significantly lower.
        outperforms: whether both hold.
        decidable: whether both tests could have been significant.
    """
    answer = "outperforms" if outperforms else "does not outperform"
    message = (
        f"the adapted mechanism {answer} the baseline: lowest participation rate "
        f"{'' if min_u_higher else 'not '}significantly higher, balanced accuracy "
        f"{'not ' if ba_not_lower else ''}significantly lower"
        if decidable
        else "cannot decide whether the adapted mechanism outperforms the baseline: too few seeds "
        "for so many tests"
    )
    log_event(
        _LOG,
        "outperform_judged",
        f"{scenario}: {message}",
        level=logging.INFO if decidable else logging.WARNING,
        scenario=scenario,
        min_u_higher=min_u_higher,
        ba_not_lower=ba_not_lower,
        outperforms=outperforms,
        decidable=decidable,
    )
