"""The rules for F3AST (Ribero et al., 2023): its three equations, and where they lead."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ValidationConfig
from ambagai.experiments.check4.outcomes import (
    ROUNDING,
    Outcome,
    Outcomes,
    every_round_rule,
    places_filled,
    same_numbers_rule,
)
from ambagai.experiments.check4.paper import f3ast_next_rate, f3ast_score
from ambagai.experiments.validation import Rule

# The long-run rates of the paper's example with F3AST, and with one half for each client while both
# are online (Table I, p. 2).
TOY_BEST = (0.375, 0.5)
TOY_NAIVE = (0.225, 0.65)


def rates_by_equation(outcome: Outcome) -> NDArray[np.float64]:
    """Work out r(s, t) of every round again, from the stations that were selected (Eq 5, p. 5).

    Args:
        outcome: the played case.

    Returns:
        Rounds x stations, the rate before the round's own update.
    """
    selected, expected = outcome.played.selected, outcome.case.expected
    rates = np.empty(selected.shape)
    rate = np.full(selected.shape[1], expected["start"])
    for index, marks in enumerate(selected):
        rates[index] = rate
        rate = f3ast_next_rate(rate, marks, expected["step"])
    return rates


def takes_the_highest_scores(outcome: Outcome, rates: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Mark the rounds in which nobody left out had a higher score than somebody selected.

    Args:
        outcome: the played case.
        rates: r(s, t) by the equation.

    Returns:
        One mark per round. Equal scores may go either way.
    """
    played, online = outcome.played, outcome.stage.online
    scores = f3ast_score(outcome.stage.shares, rates)
    lowest_in = np.where(played.selected, scores, np.inf).min(axis=1)
    highest_out = np.where(online & ~played.selected, scores, -np.inf).max(axis=1)
    return places_filled(played) & (lowest_in >= highest_out * (1 - ROUNDING))


def weight_gaps(outcome: Outcome, rates: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compare the weight of every returned model with share / rate (Ch3 Eq 3.11).

    Args:
        outcome: the played case.
        rates: r(s, t) by the equation, before the round's own update.

    Returns:
        Found / expected - 1 for a returned model, and the weight itself for any other station,
        which should have none.
    """
    expected = outcome.stage.shares / rates
    ratio = outcome.played.weights / expected - 1
    return np.where(outcome.played.returned, ratio, outcome.played.weights)


def lower_rate_weighs_more(outcome: Outcome) -> NDArray[np.bool_]:
    """Mark the rounds in which a lower reported rate always came with more weight per data row.

    Args:
        outcome: the played case.

    Returns:
        One mark per round.
    """
    returned, rates = outcome.played.returned, outcome.state("rate")
    per_share = outcome.played.weights / outcome.stage.shares
    marks = np.ones(outcome.stage.rounds, dtype=np.bool_)
    for index in range(outcome.stage.rounds):
        here = returned[index]
        order = np.argsort(rates[index, here])
        higher_rate = np.diff(rates[index, here][order]) > ROUNDING
        lower_weight = np.diff(per_share[index, here][order]) < 0
        # Stations with the same rate may stand in any order.
        marks[index] = not np.isnan(rates[index]).any() and bool(lower_weight[higher_rate].all())
    return marks


def rate_follows_selections(outcome: Outcome, limit: float) -> Rule:
    """Judge whether the average estimated rate is how often each station was really selected.

    Args:
        outcome: the played case with many stations.
        limit: ``validation.check4_rate_tolerance``.

    Returns:
        The rule. The first rounds, in which the starting rate still counts, are left out.
    """
    settled = slice(int(5 / outcome.case.expected["step"]), None)
    estimated = outcome.state("rate")[settled].mean(axis=0)
    realized = outcome.played.selected[settled].mean(axis=0)
    gaps = np.abs(estimated - realized)
    worst = float("inf") if np.isnan(gaps).any() else float(gaps.max())
    return Rule(
        name="The estimated rate of each station follows how often it is really selected",
        limit=f"{limit:g}",
        found=f"largest gap {worst:.4f} over {outcome.stage.stations} stations",
        passed=worst <= limit,
    )


def toy_rates(outcome: Outcome) -> NDArray[np.float64]:
    """Return how often each client of the example was selected in the second half of the rounds."""
    return outcome.played.selected[outcome.stage.rounds // 2 :].mean(axis=0)


def toy_rule(outcome: Outcome, limit: float) -> Rule:
    """Judge whether the paper's example ends at the paper's rates.

    Args:
        outcome: the played example.
        limit: ``validation.check4_toy_tolerance``.

    Returns:
        The rule.
    """
    found = toy_rates(outcome)
    return Rule(
        name="In the paper's example the two clients end at the best rates",
        limit=f"within {limit:g} of {TOY_BEST[0]:g} and {TOY_BEST[1]:g}",
        found=f"{found[0]:.3f} and {found[1]:.3f}",
        passed=bool((np.abs(found - np.array(TOY_BEST)) <= limit).all()),
    )


def judge_f3ast(outcomes: Outcomes, limits: ValidationConfig) -> tuple[Rule, ...]:
    """Judge F3AST.

    Args:
        outcomes: the played cases ``toy`` and ``study``.
        limits: the limits.

    Returns:
        One rule per behaviour.
    """
    rates = {key: rates_by_equation(outcome) for key, outcome in outcomes.items()}
    return (
        same_numbers_rule(
            "The rates follow Eq 3.10",
            {key: one.state("rate") - rates[key] for key, one in outcomes.items()},
        ),
        every_round_rule(
            "The online stations with the highest scores are selected (Eq 3.9)",
            {key: takes_the_highest_scores(one, rates[key]) for key, one in outcomes.items()},
        ),
        same_numbers_rule(
            "A model counts by its data share divided by its rate (Eq 3.11)",
            {key: weight_gaps(one, rates[key]) for key, one in outcomes.items()},
        ),
        every_round_rule(
            "A station with a lower rate gets more weight per data row",
            {key: lower_rate_weighs_more(one) for key, one in outcomes.items()},
        ),
        rate_follows_selections(outcomes["study"], limits.check4_rate_tolerance),
        toy_rule(outcomes["toy"], limits.check4_toy_tolerance),
    )
