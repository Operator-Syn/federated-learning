"""How many runs go side by side."""

from __future__ import annotations

import pytest

from ambagai.experiments.capacity import Computer, runs_at_once, this_computer, workers_per_run


@pytest.mark.parametrize(
    ("engine", "cores", "free_gb", "expected"),
    [
        ("flower", 8, 11.0, 4),  # the memory decides: (11 - 1.5) / 2.2 = 4.3
        ("native", 8, 11.0, 7),  # the cores decide
        ("flower", 4, 32.0, 3),
        ("flower", 8, 2.0, 1),  # too little for one: it is tried all the same
        ("native", 1, 32.0, 1),
    ],
)
def test_cores_and_memory_decide(engine: str, cores: int, free_gb: float, expected: int) -> None:
    assert runs_at_once(None, engine, Computer(cores, free_gb)) == expected


def test_the_number_of_the_user_wins() -> None:
    assert runs_at_once(6, "flower", Computer(2, 1.0)) == 6


def test_runs_side_by_side_train_with_one_worker_each() -> None:
    assert workers_per_run(4, Computer(8, 11.0)) == 1
    assert workers_per_run(1, Computer(8, 11.0)) == 2
    assert workers_per_run(1, Computer(1, 11.0)) == 1


def test_this_computer_can_be_looked_at() -> None:
    found = this_computer()
    assert found.cores >= 1 and found.free_gb > 0
