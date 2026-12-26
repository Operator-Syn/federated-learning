"""The script behind the lateness table in ``docs/thesis-additions/noisy-sensitivity-run.md``.

It runs here on made-up row counts, so the tests need no partner data.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from ambagai.config.loader import load_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_round_noise.py"
N_TRAIN = {f"made-up-{i}": 20 + 5 * i for i in range(47)}


@pytest.fixture
def script() -> Iterator[ModuleType]:
    """Load the script as a module; scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("measure_round_noise", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # A dataclass looks its own module up by name while it is being made.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    """Write a client manifest with made-up counts."""
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"n_train": N_TRAIN}))
    return path


def test_more_noise_makes_more_station_rounds_late(script: ModuleType, manifest: Path) -> None:
    """The late share grows with the level, and without noise a late station is late throughout."""
    off, low, high = script.run(script.parse_args(["--manifest", str(manifest), "--seeds", "20"]))
    assert off.late_share < low.late_share < high.late_share
    assert low.stations_ever_late < high.stations_ever_late
    # Without noise the late stations are late in all rounds, so the share is stations / 47.
    assert off.late_share == pytest.approx(off.stations_ever_late / 47)


def test_the_counts_by_hand(script: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two seeds of two rounds and three stations, counted by hand.

    Seed 0: station 1 is late in both rounds and station 2 in one, so 3 of 6 are late, 2 stations
    are ever late and one is always late. Seed 1: station 3 is late once, so 1 of 6 are late,
    1 station is ever late and none is always late.
    """
    seeds = [
        np.array([[True, True, False], [True, False, False]]),
        np.array([[False, False, True], [False, False, False]]),
    ]
    monkeypatch.setattr(script, "late_rounds", lambda _config, _n_train, seed: seeds[seed])
    result = script.measure(load_config(), np.array([1, 2, 3]), 2)
    assert result.late_share == pytest.approx((3 + 1) / 12)
    assert result.always_late_share == pytest.approx(1 / 2)
    assert result.stations_ever_late == pytest.approx((2 + 1) / 2)


def test_the_model_size_does_not_change_the_shares(script: ModuleType, manifest: Path) -> None:
    """The bandwidth follows from the model size, so the times keep their proportions."""
    small, large = (
        script.run(
            script.parse_args(["--manifest", str(manifest), "--seeds", "5", "--parameters", size])
        )
        for size in ("3267", "19203")
    )
    assert small == large


def test_the_equal_split_gives_a_typical_station_equal_times(script: ModuleType) -> None:
    """The worked example of plan 15: 30,220 / (191 x 2 x 1) = 79."""
    config = load_config(overrides=["train.local_epochs=2"]).with_model_size(7555)
    assert script.equal_split_bandwidth(config, np.array([20, 191, 230])) == pytest.approx(
        79.11, 1e-3
    )


def test_the_output_has_one_row_per_level_and_no_station_id(
    script: ModuleType, manifest: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The table holds totals only; station ids never reach the screen."""
    assert script.main(["--manifest", str(manifest), "--seeds", "2", "--levels", "0", "0.2"]) == 0
    printed = capsys.readouterr()
    assert len(printed.out.strip().splitlines()) == 4
    assert "| 0.2 | 0.72 to 1.39 |" in printed.out
    assert "made-up" not in printed.out + printed.err


def test_a_missing_manifest_says_what_to_run(
    script: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a clone without a data build the script names the command that makes the file."""
    assert script.main(["--manifest", str(tmp_path / "absent.json")]) == 1
    assert "ambagai data build" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["not json", "[]", "{}", '{"n_train": 3}'])
def test_another_file_is_refused(script: ModuleType, tmp_path: Path, content: str) -> None:
    """A file that is not a client manifest stops with a message instead of a traceback."""
    path = tmp_path / "other.json"
    path.write_text(content)
    assert script.main(["--manifest", str(path)]) == 1


def test_a_missing_station_or_an_impossible_level_is_refused(
    script: ModuleType, tmp_path: Path, manifest: Path
) -> None:
    """The run's own checks apply here too."""
    short = tmp_path / "short.json"
    short.write_text(json.dumps({"n_train": {"made-up-1": 20}}))
    assert script.main(["--manifest", str(short)]) == 1
    assert script.main(["--manifest", str(manifest), "--levels", "7"]) == 1
