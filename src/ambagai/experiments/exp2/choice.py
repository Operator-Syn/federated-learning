"""The rule that picks the configuration for Experiment 3 (plan chapter 11, set on Dec 30, 2026).

1. Feasible: every station's participation rate is at least the target of 0.10 in every seed.
2. When no configuration of any mechanism is feasible, the target drops to 0.05 for all.
3. Among the feasible ones the highest mean validation balanced accuracy wins.
4. Equal means: the higher lowest participation rate, the smaller K, the smaller floor, then the
   order of Ch3 3.2.
5. On the edge of the grid, the grid goes on by one step for the winner's mechanism, and the choice
   is made again. A target that has dropped to 0.05 stays there.

Everything here works on :class:`~ambagai.experiments.exp2.outcome.Outcome`, so no test score can
take part. The experiment and its report both decide with this module, so they cannot disagree.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ambagai.config.schema import Exp2Config
from ambagai.experiments.exp2.grid import MECHANISM_NAMES, Cell, cells_beyond
from ambagai.experiments.exp2.outcome import Outcome

# Two means count as equal when they agree in this many decimals: the same numbers added up in
# another order differ after about 16.
_DIGITS_OF_A_TIE = 12

# What is held against the target, for each value of ``exp2.feasible_if``.
_RATE_TO_JUDGE: dict[str, Callable[[Outcome], float]] = {
    "all_seeds": lambda outcome: outcome.lowest,
    "mean_over_seeds": lambda outcome: outcome.lowest_mean_u,
}


@dataclass(frozen=True)
class Choice:
    """What the rule says about some configurations.

    Attributes:
        ranked: every configuration, the feasible ones first and each part in the order of the rule.
        chosen: the winner, or None when nothing is feasible at either target.
        target: the participation target that was used.
        is_fallback: whether that is the lower one.
        feasible: the configurations that reach it.
    """

    ranked: list[Outcome]
    chosen: Outcome | None
    target: float
    is_fallback: bool
    feasible: frozenset[Cell]

    def best_of_each_mechanism(self) -> dict[str, Outcome]:
        """Return the first configuration of every mechanism, the winner's first.

        A mechanism without a feasible configuration has its best infeasible one here.
        """
        best: dict[str, Outcome] = {}
        for outcome in self.ranked:
            best.setdefault(outcome.cell.mechanism, outcome)
        return best

    def equal_to_chosen(self) -> list[Outcome]:
        """Return the feasible configurations that only the order of a tie put behind the winner."""
        if self.chosen is None:
            return []
        score = _score(self.chosen)
        return [
            one
            for one in self.ranked
            if one is not self.chosen and one.cell in self.feasible and _score(one) == score
        ]


def _score(outcome: Outcome) -> float:
    """Return the mean score in the decimals that count."""
    return round(outcome.mean_val_ba, _DIGITS_OF_A_TIE)


def rank_key(outcome: Outcome) -> tuple[float, float, int, float, int]:
    """Return what configurations are sorted by: the rule, then the order in a tie.

    Args:
        outcome: what a configuration measured.

    Returns:
        The key; the smallest one comes first.
    """
    cell = outcome.cell
    order = list(MECHANISM_NAMES).index(cell.mechanism)
    return (-_score(outcome), -outcome.lowest, cell.K, cell.rho, order)


def is_feasible(outcome: Outcome, target: float, rule: str) -> bool:
    """Whether a configuration keeps every station at a target.

    A rate of exactly 0.10 is enough: 15 of 150 rounds, but not 14.

    Args:
        outcome: what the configuration measured.
        target: the participation target.
        rule: ``exp2.feasible_if``.

    Returns:
        True when it does.
    """
    # Rounded, because a mean over seeds can be 0.09999999999999999 where 0.1 is meant.
    return round(_RATE_TO_JUDGE[rule](outcome), _DIGITS_OF_A_TIE) >= target


def choose(
    outcomes: Sequence[Outcome], settings: Exp2Config, already_lowered: bool = False
) -> Choice:
    """Apply steps 1 to 4 of the rule.

    Args:
        outcomes: what every configuration measured, all mechanisms together.
        settings: the ``exp2`` section with both targets.
        already_lowered: whether the target dropped in an earlier choice; the first one is not tried
            again then.

    Returns:
        The choice.
    """
    targets = (settings.participation_target, settings.participation_target_fallback)
    reached = [
        frozenset(one.cell for one in outcomes if is_feasible(one, target, settings.feasible_if))
        for target in targets
    ]
    # The lower target is only looked at when nobody reaches the first one, now or before.
    step = 0 if reached[0] and not already_lowered else 1
    feasible = reached[step]
    ranked = sorted(outcomes, key=lambda one: (one.cell not in feasible, *rank_key(one)))
    return Choice(
        ranked=ranked,
        chosen=ranked[0] if feasible else None,
        target=targets[step],
        is_fallback=step == 1,
        feasible=feasible,
    )


# ----------------------------------------------------------------------------- the edge of the grid
@dataclass(frozen=True)
class GridState:
    """How far the experiment is.

    Attributes:
        choice: the choice among the configurations that count so far.
        missing: configurations past the edge that have to run before the choice stands.
        added: the ones past the edge that did run.
        on_edge: whether the winner lies on the edge of everything that was tried, with a next
            step that is possible and not taken.
    """

    choice: Choice
    missing: list[Cell]
    added: list[Cell]
    on_edge: bool


def follow_edge(
    outcomes: Sequence[Outcome], planned: Sequence[Cell], settings: Exp2Config
) -> GridState:
    """Apply step 5 of the rule: choose, go one step past the edge, and choose again.

    It starts from the planned grid every time and takes each step again, so it gives the same
    answer whether it is asked during the experiment or long after it.

    Args:
        outcomes: what the configurations measured, at least all planned ones.
        planned: the grid of the experiment.
        settings: the ``exp2`` section.

    Returns:
        The state.
    """
    by_cell, grid = {one.cell: one for one in outcomes}, list(planned)

    lowered = False

    def choose_and_look() -> tuple[Choice, list[Cell]]:
        """Choose among the grid as it is now, and name what lies one step past the winner."""
        choice = choose([by_cell[cell] for cell in grid], settings, already_lowered=lowered)
        return choice, cells_beyond(choice.chosen.cell, grid, settings) if choice.chosen else []

    for _ in range(settings.max_extensions):
        choice, beyond = choose_and_look()
        lowered = choice.is_fallback
        missing = [cell for cell in beyond if cell not in by_cell]
        if missing:
            return GridState(choice, missing, grid[len(planned) :], on_edge=True)
        grid += beyond
    choice, beyond = choose_and_look()
    return GridState(choice, [], grid[len(planned) :], on_edge=bool(beyond))
