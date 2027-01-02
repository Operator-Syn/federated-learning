"""Log every comparison and every correction, so a p value in a table can be worked out again.

The table shows what was found. The log also has the value of every seed on both sides, the
differences, the ranks and the whole family that a p value was corrected with.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ambagai.logging.events import log_event
from ambagai.stats.ci import MeanInterval
from ambagai.stats.pairs import Comparison, Pairs
from ambagai.stats.wilcoxon import SignedRank

if TYPE_CHECKING:
    from ambagai.stats.compare import PairedResult
    from ambagai.stats.robustness import Finding, Robustness, SameVerdict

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


def _named(what: str, variants: Sequence[str]) -> list[str]:
    """Name the variants that something is true of, or nothing when there are none."""
    return [f"{what} {', '.join(variants)}"] if variants else []


def _mean_of(result: PairedResult | None) -> float | None:
    """Return the mean difference of a comparison, where there is one."""
    return None if result is None or result.difference is None else result.difference.mean


def log_finding(finding: Finding) -> None:
    """Log one finding with its mean difference in the main run and in every variant.

    A flip is a warning, because the discussion chapter has to speak of it.

    Args:
        finding: the finding.
    """
    notes = [
        *_named("flips in", finding.flips),
        *_named("zero in", finding.lost),
        *_named("no number in", finding.open),
    ]
    log_event(
        _LOG,
        "finding_judged",
        f"{finding.scenario}, {finding.metric}: robust: {finding.robust}"
        + (f" ({'; '.join(notes)})" if notes else ""),
        level=logging.WARNING if finding.flips else logging.INFO,
        scenario=finding.scenario,
        metric=finding.metric,
        robust=finding.robust.value,
        direction=finding.direction and finding.direction.value,
        main=_mean_of(finding.main),
        variants={name: _mean_of(one) for name, one in finding.variants.items()},
        flips=finding.flips,
        flips_without_zero=[name for name in finding.flips if finding.both_leave_out_zero(name)],
        zero=finding.lost,
        without_number=finding.open,
    )


def log_same_verdict(verdict: SameVerdict) -> None:
    """Log whether the verdict of one scenario stays the same.

    Args:
        verdict: the verdicts of the main run and of every variant.
    """
    notes = [*_named("changes in", verdict.changes), *_named("open in", verdict.open)]
    log_event(
        _LOG,
        "verdict_held_against_variants",
        f"{verdict.scenario}: same verdict everywhere: {verdict.same}"
        + (f" ({'; '.join(notes)})" if notes else ""),
        level=logging.WARNING if verdict.changes else logging.INFO,
        scenario=verdict.scenario,
        same=verdict.same.value,
        changes=verdict.changes,
        open=verdict.open,
    )


def log_robustness(found: Robustness) -> None:
    """Log how many findings and verdicts hold, in one line for the whole study.

    Args:
        found: every finding and every verdict.
    """
    findings = Counter(one.robust.value for one in found.findings)
    verdicts = Counter(one.same.value for one in found.verdicts)
    log_event(
        _LOG,
        "robustness_judged",
        f"{findings['yes']} of {len(found.findings)} findings are robust and "
        f"{verdicts['yes']} of {len(found.verdicts)} verdicts stay the same",
        findings=dict(findings),
        verdicts=dict(verdicts),
    )
