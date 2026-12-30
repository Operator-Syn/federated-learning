"""The rule of Experiment 2, on made-up numbers in which the right answer can be seen."""

from __future__ import annotations

from itertools import permutations

import pytest

from ambagai.config.loader import load_config
from ambagai.config.schema import Exp2Config
from ambagai.experiments.exp2.choice import Choice, choose, follow_edge
from ambagai.experiments.exp2.grid import Cell, planned_cells
from ambagai.experiments.exp2.outcome import Outcome
from ambagai.experiments.exp2.run import describe, require_kept_floors
from ambagai.experiments.planner import PlanError
from tests.exp2_outcomes import outcome

RULE = load_config("exp2").exp2


def winner(choice: Choice) -> Cell:
    """The chosen configuration."""
    assert choice.chosen is not None
    return choice.chosen.cell


def test_the_best_feasible_one_wins_over_all_mechanisms() -> None:
    """E3CS scores highest, but one station had 14 of 150 rounds in one seed."""
    f3ast = outcome("f3ast", val=(0.71, 0.73))
    rbcs_f = outcome("rbcs_f", val=(0.72, 0.74), lowest=(15 / 150, 0.2))
    e3cs = outcome("e3cs", val=(0.80, 0.80), lowest=(0.3, 14 / 150))
    choice = choose([f3ast, rbcs_f, e3cs], RULE)
    assert winner(choice) == rbcs_f.cell and not choice.is_fallback
    assert [one.cell.mechanism for one in choice.ranked] == ["rbcs_f", "f3ast", "e3cs"]
    assert choice.feasible == {f3ast.cell, rbcs_f.cell}


def test_one_seed_never_decides() -> None:
    """The highest single score is 0.90, and its mean is lower."""
    lucky, steady = outcome(k=5, val=(0.90, 0.50)), outcome(k=15, val=(0.71, 0.71))
    assert winner(choose([lucky, steady], RULE)) == steady.cell


def test_one_feasible_configuration_keeps_the_target() -> None:
    """The target is lowered for all or not at all."""
    poor = outcome("f3ast", val=(0.60, 0.60), lowest=(0.10, 0.10))
    good = outcome("rbcs_f", val=(0.75, 0.75), lowest=(0.06, 0.10))
    choice = choose([poor, good], RULE)
    assert winner(choice) == poor.cell and (choice.target, choice.is_fallback) == (0.10, False)


def test_the_target_drops_when_nobody_reaches_it() -> None:
    """Then 0.05 counts for every mechanism, and 0.04 is still too low."""
    a = outcome("f3ast", val=(0.70, 0.70), lowest=(0.05, 0.09))
    b = outcome("rbcs_f", val=(0.80, 0.80), lowest=(0.04, 0.12))
    choice = choose([a, b], RULE)
    assert winner(choice) == a.cell and (choice.target, choice.is_fallback) == (0.05, True)


def test_nothing_is_chosen_when_nobody_reaches_the_lower_target() -> None:
    choice = choose([outcome(lowest=(0.0, 0.2))], RULE)
    assert choice.chosen is None and choice.target == 0.05 and not choice.feasible
    state = follow_edge(lonely(), planned(), RULE)
    assert state.choice.chosen is None and not state.missing and not state.on_edge
    assert describe(state)[0].startswith("no configuration is chosen: none keeps every station at")


def planned() -> list[Cell]:
    """The grid of the study."""
    return planned_cells(RULE)


def lonely() -> list[Outcome]:
    """Every configuration of the grid with a station that never took part."""
    return [outcome(c.mechanism, c.K, c.rho, lowest=(0.0, 0.0)) for c in planned()]


def test_equal_means_are_settled_in_the_written_order() -> None:
    """The lowest rate first, then K, the floor and the order of Ch3 3.2, however they arrive."""
    in_order = [
        outcome("e3cs", 15, 0.20, lowest=(0.20, 0.20)),
        outcome("e3cs", 5, 0.10),
        outcome("e3cs", 10, 0.05),
        outcome("f3ast", 10, 0.10),
        outcome("rbcs_f", 10, 0.10),
    ]
    wanted = [one.cell for one in in_order]
    for mixed in permutations(in_order):
        assert [one.cell for one in choose(mixed, RULE).ranked] == wanted
    choice = choose(in_order, RULE)
    assert [one.cell for one in choice.equal_to_chosen()] == wanted[1:]


def test_the_order_of_adding_makes_no_difference() -> None:
    """0.1 + 0.2 + 0.3 and 0.3 + 0.2 + 0.1 differ in the last digit of a computer."""
    seeds = (0.61, 0.72, 0.83, 0.57)
    a, b = outcome(k=5, val=seeds), outcome(k=10, val=tuple(reversed(seeds)))
    assert winner(choose([b, a], RULE)) == a.cell


def test_the_other_reading_of_feasible() -> None:
    """With ``mean_over_seeds`` a station may miss the target in one seed."""
    one = outcome(lowest=(0.08, 0.13), mean_lowest=0.10)
    lenient = Exp2Config(feasible_if="mean_over_seeds")
    assert choose([one], RULE).is_fallback and not choose([one], lenient).is_fallback


def test_the_best_of_each_mechanism_stands_beside_the_winner() -> None:
    """Also of one without any feasible configuration."""
    runs = [
        outcome("e3cs", 10, val=(0.6, 0.6), lowest=(0.06, 0.06)),
        outcome("e3cs", 15, val=(0.5, 0.5), lowest=(0.07, 0.07)),
        outcome("f3ast", 10, val=(0.7, 0.7)),
        outcome("f3ast", 5, val=(0.8, 0.8)),
    ]
    best = choose(runs, RULE).best_of_each_mechanism()
    assert [(name, one.cell.K) for name, one in best.items()] == [("f3ast", 5), ("e3cs", 10)]


# ------------------------------------------------------------------------------------- the edge
def scored(best: Cell, score: float = 0.8, more: tuple[Cell, ...] = ()) -> list[Outcome]:
    """The grid of the study and some more configurations; only one has a high score."""
    scores = {best: (score, score)}
    return [
        outcome(cell.mechanism, cell.K, cell.rho, val=scores.get(cell, (0.7, 0.7)))
        for cell in [*planned(), *more]
    ]


def test_a_choice_inside_the_grid_ends_the_experiment() -> None:
    inside = Cell("rbcs_f", 10, 0.05)
    state = follow_edge(scored(inside), planned(), RULE)
    assert winner(state.choice) == inside
    assert (state.missing, state.added, state.on_edge) == ([], [], False)


def test_a_choice_on_the_edge_asks_for_one_more_step() -> None:
    """The five new configurations have to run before anything is chosen."""
    edge = Cell("rbcs_f", 15, 0.05)
    state = follow_edge(scored(edge), planned(), RULE)
    assert {(cell.mechanism, cell.K) for cell in state.missing} == {("rbcs_f", 20)}
    assert len(state.missing) == 5


def test_after_the_step_the_choice_is_made_again_and_stands() -> None:
    """K = 20 wins and is the new edge, but the grid grows only once."""
    edge, further = Cell("rbcs_f", 15, 0.05), Cell("rbcs_f", 20, 0.10)
    new = tuple(follow_edge(scored(edge), planned(), RULE).missing)
    runs = [
        one if one.cell != further else outcome("rbcs_f", 20, 0.10, val=(0.9, 0.9))
        for one in scored(edge, more=new)
    ]
    state = follow_edge(runs, planned(), RULE)
    assert winner(state.choice) == further and state.added == list(new)
    assert not state.missing and state.on_edge
    assert "lies on the edge of the grid" in " ".join(describe(state))
    twice = follow_edge(runs, planned(), Exp2Config(max_extensions=2))
    assert {cell.K for cell in twice.missing} == {25}


def test_a_lowered_target_stays_lowered_past_the_edge() -> None:
    """An added configuration reaches 0.10, but 0.05 is what all of them are held to."""
    edge = Cell("f3ast", 15, 0.0)
    runs = [
        outcome(c.mechanism, c.K, c.rho, val=(0.8, 0.8) if c == edge else (0.7, 0.7),
                lowest=(0.06, 0.06))
        for c in planned()
    ]  # fmt: skip
    new = follow_edge(runs, planned(), RULE).missing
    added = [outcome("f3ast", c.K, c.rho, val=(0.6, 0.6), lowest=(0.2, 0.2)) for c in new]
    state = follow_edge([*runs, *added], planned(), RULE)
    assert winner(state.choice) == edge
    assert (state.choice.target, state.choice.is_fallback) == (0.05, True)


def test_without_steps_the_edge_is_only_reported() -> None:
    state = follow_edge(scored(Cell("f3ast", 15, 0.0)), planned(), Exp2Config(max_extensions=0))
    assert not state.missing and state.on_edge


def test_a_broken_floor_stops_everything() -> None:
    """It is a mistake in the code, so no configuration may be chosen from such runs."""
    require_kept_floors([outcome()])
    with pytest.raises(PlanError, match=r"RBCS-F, K 5, floor 0\.10\. That is a mistake"):
        require_kept_floors([outcome(), outcome("rbcs_f", 5, violations=1)])
