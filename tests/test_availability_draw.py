"""A run's availability: same seed, same matrix, same files (T-AV-02, T-AV-05, T-AV-06)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.availability.draw import RunAvailability, draw_availability
from ambagai.availability.files import AVAILABILITY_FILE, TIERS_FILE, write_availability
from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams

SCENARIOS = [
    {"scenario": "S0"},
    {"scenario": "S1"},
    {"scenario": "S2"},
    {"scenario": "S3"},
    {"scenario": "S4", "S4_low_tier_p": 0.3},
]


def made_up_shares() -> pd.DataFrame:
    """47 made-up stations, listed from the highest zero-allocation share to the lowest."""
    ids = [f"S{i:02d}" for i in range(47)]
    return pd.DataFrame({"station_id": ids, "zero_share": [(47 - i) / 50 for i in range(47)]})


def draw(
    seed: int = 0,
    availability: dict[str, object] | None = None,
    assignment: str = "records",
    mechanism: str = "f3ast",
    shares: pd.DataFrame | None = None,
) -> RunAvailability:
    """Draw a run's availability under the given settings."""
    config = ResolvedConfig.model_validate(
        {
            "availability": availability or {"scenario": "S3"},
            "tiers": {"assignment": assignment},
            "selection": {"mechanism": mechanism},
        }
    )
    table = made_up_shares() if shares is None else shares
    return draw_availability(config, table, derive_streams(seed).availability)


def same(a: RunAvailability, b: RunAvailability) -> bool:
    """True when two draws agree on stations, tiers and every round."""
    return (a.station_ids, a.tiers) == (b.station_ids, b.tiers) and np.array_equal(
        a.online, b.online
    )


def test_columns_follow_the_sorted_station_ids() -> None:
    """Column s belongs to the s-th id, with that station's tier and chance, over T = 150 rounds.

    The made-up shares fall as the id rises, so the last 16 ids are the high tier.
    """
    drawn = draw(availability={"scenario": "S2"})
    assert list(drawn.station_ids) == sorted(drawn.station_ids)
    assert drawn.online.shape == (150, 47)
    assert drawn.tiers == ("low",) * 16 + ("medium",) * 15 + ("high",) * 16
    assert drawn.probabilities.tolist() == [0.469] * 16 + [0.791] * 15 + [0.878] * 16


@pytest.mark.parametrize("assignment", ["records", "random"])
@pytest.mark.parametrize("availability", SCENARIOS, ids=lambda s: s["scenario"])
def test_every_mechanism_gets_the_same_availability(
    availability: dict[str, object], assignment: str
) -> None:
    """Under one seed the tiers and the matrix are the same whichever mechanism runs."""
    first, *others = (draw(2, availability, assignment, name) for name in MECHANISMS)
    assert len(others) == len(MECHANISMS) - 1
    assert all(same(first, other) for other in others)


def test_another_seed_gives_another_matrix() -> None:
    """Ten seeds give ten different matrices."""
    assert len({draw(seed).online.tobytes() for seed in range(10)}) == 10


def test_random_tiers_are_redrawn_per_seed() -> None:
    """The random assignment changes with the seed; the record-based one does not."""
    assert draw(0, assignment="random").tiers != draw(1, assignment="random").tiers
    assert draw(0).tiers == draw(1).tiers


def test_row_order_of_the_shares_does_not_matter() -> None:
    """Shuffled input rows give the same stations, tiers and matrix."""
    shuffled = made_up_shares().sample(frac=1, random_state=5)
    for assignment in ("records", "random"):
        drawn = draw(assignment=assignment)
        assert same(drawn, draw(assignment=assignment, shares=shuffled))


def test_files_hold_the_matrix_and_the_tiers(tmp_path: Path) -> None:
    """``availability.npy`` reads back as bool [150, 47] and ``tiers.json`` has one entry each."""
    drawn = draw()
    write_availability(tmp_path / "seed_0", drawn)
    online = np.load(tmp_path / "seed_0" / AVAILABILITY_FILE, allow_pickle=False)
    assert online.dtype == np.bool_ and np.array_equal(online, drawn.online)
    record = json.loads((tmp_path / "seed_0" / TIERS_FILE).read_text())
    assert (record["scenario"], record["assignment"]) == ("S3", "records")
    assert [entry["station_id"] for entry in record["stations"]] == list(drawn.station_ids)
    assert record["stations"][0] == {
        "station_id": "S00", "tier": "low", "assigned_probability": 0.469,
    }  # fmt: skip


@pytest.mark.parametrize("assignment", ["records", "random"])
def test_files_are_byte_identical_across_approaches(tmp_path: Path, assignment: str) -> None:
    """The baseline and the adapted mechanism write the same bytes for one seed."""
    for mechanism in ("baseline_fedavg", "f3ast"):
        write_availability(tmp_path / mechanism, draw(6, None, assignment, mechanism))
    for name in (AVAILABILITY_FILE, TIERS_FILE):
        baseline, adapted = (tmp_path / m / name for m in ("baseline_fedavg", "f3ast"))
        assert baseline.read_bytes() == adapted.read_bytes()


def test_writing_again_replaces_the_files_and_leaves_no_scratch(tmp_path: Path) -> None:
    """A rerun overwrites both files, and no ``.tmp`` file stays behind."""
    write_availability(tmp_path, draw(0))
    write_availability(tmp_path, draw(1))
    assert sorted(path.name for path in tmp_path.iterdir()) == [AVAILABILITY_FILE, TIERS_FILE]
    assert np.array_equal(np.load(tmp_path / AVAILABILITY_FILE), draw(1).online)
