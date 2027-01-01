"""Work out the chapter 10 fields of a run that just ended, from its rounds and its scores.

Each measure has its own function in :mod:`ambagai.metrics`; this module only hands them the run's
numbers and names the results as ``summary.json`` does. Every engine ends a run here, so the fields
mean the same whichever engine played the rounds.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.evaluate import TestScores
from ambagai.logging.round_record import ValidationScores
from ambagai.logging.runlog import ROUNDS_FILE, RunLog
from ambagai.metrics.duration import summarize_durations
from ambagai.metrics.floor_audit import audit_floor, count_violations
from ambagai.metrics.participation import (
    jain_index,
    rate_spread,
    round_rates,
    slot_share,
    stations_below,
)
from ambagai.metrics.station_scores import flagged_by_tier, lowest_mean, recall_by_tier
from ambagai.metrics.tier_means import tier_gap, tier_means

Fields = dict[str, object]


def score_fields(final_validation: ValidationScores, test: TestScores) -> Fields:
    """The pooled scores of the final model.

    Args:
        final_validation: its scores on the validation rows.
        test: its scores on the test rows.

    Returns:
        Field name to value.
    """
    return {
        "overall_test_ba": test.ba,
        "overall_val_ba_final": final_validation.ba,
        "val_ba_curve": ROUNDS_FILE,
        "per_class_recall": test.recalls,
        "test_confusion": test.confusion.tolist(),
    }


def station_fields(test: TestScores, tiers: Sequence[str], lowest_share: float) -> Fields:
    """The scores of single stations and what they say about the tiers.

    Args:
        test: the scores of the final model on the test rows.
        tiers: the tier of every station.
        lowest_share: ``metrics.lowest_station_share``.

    Returns:
        Field name to value.
    """
    means = tier_means(test.station_ba, tiers)
    return {
        "station_test_ba": test.station_ba,
        "station_ba_flags": {str(s): levels for s, levels in test.station_missing.items()},
        "tier_mean_ba": means,
        "tier_gap_ba": tier_gap(means),
        "tier_n_flagged": flagged_by_tier(test.station_missing, tiers),
        "tier_recall": recall_by_tier(test.station_confusion, tiers),
        "lowest10_mean_ba": lowest_mean(test.station_ba, lowest_share),
    }


def participation_fields(rounds: RunLog, tiers: Sequence[str], target: float) -> Fields:
    """How often each station took part, and how evenly.

    Args:
        rounds: the finished rounds.
        tiers: the tier of every station.
        target: the participation target, 0.10 in Ch3.

    Returns:
        Field name to value.
    """
    rates = round_rates(rounds.column("aggregated"), len(tiers))
    return {
        "u": rates.tolist(),
        "min_u": float(rates.min()),
        "n_below_target": len(stations_below(rates, target)),
        "tier_mean_u": tier_means(rates.tolist(), tiers),
        "sd_u": rate_spread(rates),
        "jain_u": jain_index(rates),
        "selection_rate": round_rates(rounds.column("selected"), len(tiers)).tolist(),
    }


def floor_fields(rounds: RunLog, rates: NDArray[np.float64], rho: float, places: int) -> Fields:
    """What the participation floor did, for the floor audit only.

    Args:
        rounds: the finished rounds.
        rates: the participation rate of every station.
        rho: the floor in force; 0 when the run has none, as in every baseline run.
        places: K.

    Returns:
        Field name to value; nothing without a floor.
    """
    if rho == 0:
        return {}
    return {
        "n_below_rho": len(stations_below(rates, rho)),
        "floor_slot_share": slot_share(rounds.column("floor_picks"), rounds.column("selected")),
        # Worked out again from who was online and who was selected, not from the floor's own words.
        "floor_violations": count_violations(
            audit_floor(
                rounds.column("available_all"), rounds.column("selected"), rho, places, len(rates)
            )
        ),
    }


def duration_fields(rounds: RunLog) -> Fields:
    """How long the rounds took, in simulated time.

    Args:
        rounds: the finished rounds.

    Returns:
        Field name to value.
    """
    lasted = summarize_durations(rounds.column("duration"), rounds.facts.deadline)
    return {"mean_round_duration": lasted.mean, "total_time": lasted.total}


def run_measures(
    config: ResolvedConfig,
    tiers: Sequence[str],
    rounds: RunLog,
    final_validation: ValidationScores,
    test: TestScores,
) -> Fields:
    """Work out every chapter 10 field that a run can know when it ends.

    Args:
        config: the run's config.
        tiers: the tier of every station.
        rounds: the finished rounds.
        final_validation: scores of the final model on the validation rows.
        test: scores of the final model on the test rows.

    Returns:
        Field name to value. A field that is missing does not apply to this run or needs other runs
        (:data:`ambagai.logging.summary.MAY_BE_EMPTY`).
    """
    participation = participation_fields(rounds, tiers, config.exp2.participation_target)
    rates = np.asarray(participation["u"], dtype=float)
    return {
        **score_fields(final_validation, test),
        **station_fields(test, tiers, config.metrics.lowest_station_share),
        **participation,
        **floor_fields(rounds, rates, config.effective_rho, config.fl.K),
        **duration_fields(rounds),
    }
