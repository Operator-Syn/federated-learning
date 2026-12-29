"""The script behind the tables in ``docs/mechanism_review.md``, "Who takes part".

It runs here on a made-up dataset and on the small mechanisms of ``tests/paper_mechanisms.py``.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ambagai.config.loader import load_config
from ambagai.experiments.check4.play import Played
from ambagai.experiments.check4.stages import Stage
from tests.paper_mechanisms import paper_mechanisms
from tests.small_dataset import data_overrides

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_participation.py"


@pytest.fixture(scope="module")
def script() -> Iterator[ModuleType]:
    """Load the script as a module; scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("compare_participation", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its own module up by name while it is being made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def test_the_table_has_every_mechanism_with_and_without_the_floor(
    script: ModuleType, small_dataset: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The baseline has no floor, so there are seven rows for one K, and no station id."""
    settings = [part for one in data_overrides(small_dataset) for part in ("--set", one)]
    with paper_mechanisms():
        code = script.main(["--k", "10", "--seeds", "1", *settings], small_dataset)
    shown = capsys.readouterr()
    assert code == 0, shown.err
    rows = [line.split("|") for line in shown.out.splitlines()[2:]]
    assert [(row[2].strip(), row[3].strip()) for row in rows] == [
        ("0.1", "f3ast"), ("0.1", "rbcs_f"), ("0.1", "e3cs"),
        ("0", "baseline_fedavg"), ("0", "f3ast"), ("0", "rbcs_f"), ("0", "e3cs"),
    ]  # fmt: skip
    assert "BHS" not in shown.out + shown.err


def test_the_numbers_by_hand(script: ModuleType) -> None:
    """Three stations and two rounds, with a deadline of 10 seconds.

    Station 0 (high, 2 s) is selected twice and online twice: 1. Station 1 (medium, 4 s) is selected
    once and online then: 0.5. Station 2 (low, 6 s) is selected in round 2 but offline: 0. Round 1
    lasts 4 seconds and round 2, which waits for the offline station, 10. The average is 7 of 10.
    """
    online = np.array([[True, True, True], [True, True, False]])
    times = np.tile([2.0, 4.0, 6.0], (2, 1))
    tiers = ("high", "medium", "low")
    stage = Stage("hand", tiers, np.array([30, 20, 10]), 2, online, times, 4.0, 0)
    selected = np.array([[True, True, False], [True, False, True]])
    played = Played(stage, selected, np.zeros((2, 3)), np.ones(2), {})
    found = script.summarise(load_config(), played, 10.0)
    assert (found.high, found.medium, found.low) == (1.0, 0.5, 0.0)
    assert (found.below, found.lowest) == (1, 0.0)
    assert found.round_time == pytest.approx(0.7)
    # (1 + 0.5)^2 / (3 x (1 + 0.25)) = 2.25 / 3.75
    assert found.evenness == pytest.approx(0.6)


def test_the_lowest_rate_is_the_lowest_of_all_seeds(script: ModuleType) -> None:
    """Every other number is an average."""
    names = [field.name for field in script.fields(script.Outcome)]
    first, second = (script.Outcome(**dict.fromkeys(names, value)) for value in (0.2, 0.4))
    both = script.over_seeds([first, second])
    assert both.lowest == 0.2 and both.high == pytest.approx(0.3)


def test_without_prepared_data_it_says_what_to_run(
    script: ModuleType, small_dataset: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A message and exit status 1, not a traceback."""
    groups = f"data.medicine_groups_file={small_dataset / 'groups.csv'}"
    assert script.main(["--set", groups], tmp_path) == 1
    assert "data build" in capsys.readouterr().err
