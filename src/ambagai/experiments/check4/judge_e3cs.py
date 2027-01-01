"""The rules for E3CS (T. Huang et al., 2022): its chances, its minimum and its averaging."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ValidationConfig
from ambagai.experiments.check4.outcomes import (
    ROUNDING,
    Outcome,
    Outcomes,
    every_round_rule,
    same_numbers_rule,
)
from ambagai.experiments.check4.paper import e3cs_chances, e3cs_next_weights
from ambagai.experiments.check4.stages import E3CS_PER_CLASS, E3CS_SUCCESS
from ambagai.experiments.validation import Rule

# The share of selected clients that succeed for E3CS-0.5, read off Fig 4, p. 12.
PAPER_SUCCESS = 0.65


def chances_by_equation(outcome: Outcome) -> NDArray[np.float64]:
    """Work out the chances of every round again, from the stations that returned (p. 8 to 10).

    Args:
        outcome: the played case.

    Returns:
        Rounds x stations.
    """
    k, expected = outcome.stage.k, outcome.case.expected
    chances = np.empty(outcome.played.selected.shape)
    weights = np.ones(outcome.stage.stations)
    for index, returned in enumerate(outcome.played.returned):
        chances[index], _ = e3cs_chances(weights, k, expected["minimum"])
        weights = e3cs_next_weights(weights, returned, k, expected["minimum"], expected["step"])
    return chances


def proper_chances(outcome: Outcome) -> NDArray[np.bool_]:
    """Mark the rounds in which the reported chances lie between the minimum and 1 and add up to K.

    Args:
        outcome: the played case.

    Returns:
        One mark per round.
    """
    chances = outcome.state("probability")
    high_enough = (chances >= outcome.case.expected["minimum"] - ROUNDING).all(axis=1)
    low_enough = (chances <= 1 + ROUNDING).all(axis=1)
    return high_enough & low_enough & (np.abs(chances.sum(axis=1) - outcome.stage.k) <= ROUNDING)


def fills_every_place(outcome: Outcome) -> NDArray[np.bool_]:
    """Mark the rounds with K different stations; who is online does not matter to E3CS."""
    return outcome.played.selected.sum(axis=1) == outcome.stage.k


def share_of_all_gaps(outcome: Outcome) -> NDArray[np.float64]:
    """Compare every weight with the station's share of all rows (Eq 5, p. 6).

    Args:
        outcome: the played case.

    Returns:
        Found less expected per round, for every station and, as the last column, for the old global
        model, which stands in for every station that sent nothing.
    """
    weights = np.where(outcome.played.returned, outcome.stage.shares, 0.0)
    kept = 1 - weights.sum(axis=1)
    return np.column_stack([outcome.played.weights - weights, outcome.played.kept - kept])


def minimum_rule(outcomes: Outcomes, limit: float) -> Rule:
    """Judge whether every station is really selected at least as often as its minimum chance.

    Only a lower limit can be tested. Stations are drawn one after another without putting them
    back, so a station with a small chance is drawn a little more often than its chance says and one
    with a large chance less often.

    Args:
        outcomes: the played cases.
        limit: ``validation.check4_standard_errors``, for the luck of the draw.

    Returns:
        The rule.
    """
    short, texts = [], []
    for key, outcome in outcomes.items():
        minimum = outcome.case.expected["minimum"]
        error = np.sqrt(minimum * (1 - minimum) / outcome.stage.rounds)
        lowest = float(outcome.played.frequency.min())
        short.append(lowest < minimum - limit * error)
        texts.append(f"lowest share {lowest:.4f}, minimum {minimum:.4f} ({key})")
    return Rule(
        name="Every station is selected at least as often as its minimum chance",
        limit=f"{limit:g} standard errors below",
        found="; ".join(texts),
        passed=not any(short),
    )


def share_per_class(outcome: Outcome) -> NDArray[np.float64]:
    """Return how often a client of each of the paper's four classes was selected."""
    return outcome.played.frequency.reshape(len(E3CS_SUCCESS), E3CS_PER_CLASS).mean(axis=1)


def reliable_rule(outcome: Outcome) -> Rule:
    """Judge whether clients that succeed more often are selected more often (Fig 3, p. 12).

    Args:
        outcome: the paper's 100 clients.

    Returns:
        The rule.
    """
    shares = share_per_class(outcome)
    return Rule(
        name="The most reliable clients are selected most, as in the paper's Fig 3",
        limit=f"those that succeed in {E3CS_SUCCESS[-1]:.0%} of rounds come first",
        found=", ".join(f"{share:.3f}" for share in shares),
        passed=bool(shares[-1] > shares[:-1].max()),
    )


def success_ratio(outcome: Outcome) -> float:
    """Return the share of all selected stations whose model arrived."""
    return float(outcome.played.returned.sum() / outcome.played.selected.sum())


def success_rule(outcome: Outcome, limit: float) -> Rule:
    """Judge whether as many selected clients succeed as in the paper's Fig 4.

    Args:
        outcome: the paper's 100 clients.
        limit: ``validation.check4_success_tolerance``.

    Returns:
        The rule.
    """
    found = success_ratio(outcome)
    return Rule(
        name="As many selected clients succeed as in the paper's Fig 4",
        limit=f"within {limit:g} of {PAPER_SUCCESS:g}",
        found=f"{found:.3f}",
        passed=abs(found - PAPER_SUCCESS) <= limit,
    )


def judge_e3cs(outcomes: Outcomes, limits: ValidationConfig) -> tuple[Rule, ...]:
    """Judge E3CS.

    Args:
        outcomes: the played cases ``paper`` and ``study``.
        limits: the limits.

    Returns:
        One rule per behaviour.
    """
    return (
        same_numbers_rule(
            "The chances follow Algorithm 2 of the paper",
            {
                key: one.state("probability") - chances_by_equation(one)
                for key, one in outcomes.items()
            },
        ),
        every_round_rule(
            "Every chance is at least the minimum, none is above 1, and they add up to K",
            {key: proper_chances(one) for key, one in outcomes.items()},
        ),
        every_round_rule(
            "K different stations are drawn, online or not",
            {key: fills_every_place(one) for key, one in outcomes.items()},
        ),
        same_numbers_rule(
            "A model counts by its share of all rows, and the old model fills the rest (Eq 5)",
            {key: share_of_all_gaps(one) for key, one in outcomes.items()},
        ),
        minimum_rule(outcomes, limits.check4_standard_errors),
        reliable_rule(outcomes["paper"]),
        success_rule(outcomes["paper"], limits.check4_success_tolerance),
    )
