"""Paired runs: two approaches with one seed face the same world (T-ENG-05, Ch3 3.4.8, 3.5.5).

The test runs over the mechanism registry. A mechanism that is not built yet is skipped, and it is
compared from the day it is registered with a working implementation, without a change here. Until
then the stand-in mechanism plays the adapted side.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from ambagai.config.registry import MECHANISMS
from ambagai.engine.native import NativeEngine
from ambagai.logging.final_model import read_final_model
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events
from tests.small_dataset import small_config
from tests.stand_in_selector import STAND_IN, registered_stand_in

BASELINE = "baseline_fedavg"
SHARED_FILES = ("availability.npy", "tiers.json", "timing.json", "round_times.npy")
FIRST_MODEL = "first_weights_sha256"
ADAPTED = [name for name in MECHANISMS if name != BASELINE]


@pytest.fixture(autouse=True)
def stand_in() -> Iterator[None]:
    """Make the stand-in selectable in this file."""
    with registered_stand_in():
        yield


def first_model(folder: Path) -> str:
    """Read the hash of the first global model from a run's log."""
    [built] = [e for e in read_events(folder / EVENTS_FILE) if e["event"] == "model_built"]
    return built["data"][FIRST_MODEL]


def differences(a: Path, b: Path) -> list[str]:
    """Name what two run folders do not share although paired runs must."""
    different = [
        name for name in SHARED_FILES if (a / name).read_bytes() != (b / name).read_bytes()
    ]
    if first_model(a) != first_model(b):
        different.append("first model")
    return different


def run(root: Path, out: Path, mechanism: str, *overrides: str, seed: int = 3) -> Path:
    """Run three rounds with round noise on, so that every shared file exists."""
    rho = [] if mechanism not in (STAND_IN, BASELINE) else ["selection.floor.rho=0"]
    config = small_config(
        root,
        f"selection.mechanism={mechanism}",
        "fl.T=3",
        "timing.per_round_jitter=0.2",
        "timing.timeout_reachable=true",
        *rho,
        *overrides,
    )
    NativeEngine(root).run(config, seed, out)
    return out


@pytest.mark.parametrize("mechanism", [STAND_IN, *ADAPTED])
@pytest.mark.parametrize("tiers", ["records", "random"])
def test_the_baseline_and_an_adapted_run_share_everything_drawn(
    small_dataset: Path, tmp_path: Path, mechanism: str, tiers: str
) -> None:
    """Availability, tiers, station times, D, round noise and the first weights are the same."""
    override = f"tiers.assignment={tiers}"
    try:
        adapted = run(small_dataset, tmp_path / "adapted", mechanism, override)
    except NotImplementedError:
        pytest.skip(f"{mechanism} is not built yet")
    baseline = run(small_dataset, tmp_path / "baseline", BASELINE, override)
    assert differences(baseline, adapted) == []
    # The two did train differently, so the comparison above is not of one run with itself.
    finals = [list(read_final_model(folder).values())[0].numpy() for folder in (baseline, adapted)]
    assert not np.array_equal(finals[0], finals[1])


@pytest.mark.parametrize("name", [*SHARED_FILES, EVENTS_FILE])
def test_the_comparison_notices_each_single_difference(
    small_dataset: Path, tmp_path: Path, name: str
) -> None:
    """Change one file of the pair at a time: exactly that one is reported."""
    baseline = run(small_dataset, tmp_path / "baseline", BASELINE)
    adapted = run(small_dataset, tmp_path / "adapted", STAND_IN)
    changed = adapted / name
    if name == EVENTS_FILE:
        start = f'"{FIRST_MODEL}": "'
        changed.write_text(changed.read_text().replace(start, f"{start}x"))
    else:
        content = bytearray(changed.read_bytes())
        content[-2] ^= 1
        changed.write_bytes(bytes(content))
    expected = "first model" if name == EVENTS_FILE else name
    assert differences(baseline, adapted) == [expected]


def test_another_seed_shares_nothing(small_dataset: Path, tmp_path: Path) -> None:
    """Runs that are not a pair differ in every shared part except the tiers from the records."""
    a = run(small_dataset, tmp_path / "a", BASELINE, seed=0)
    b = run(small_dataset, tmp_path / "b", BASELINE, seed=1)
    assert differences(a, b) == [n for n in SHARED_FILES if n != "tiers.json"] + ["first model"]
