"""A run's times end to end: build, determinism and timing.json (T-TIME-05, T-TIME-08).

The training-row counts are made up. They are uneven on purpose, because the real stations are.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ambagai.config import registry as reg
from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.timing.draws import TimingError
from ambagai.timing.run_timing import RunTiming, build_run_timing
from ambagai.timing.timing_file import write_timing

N_TRAIN = np.linspace(20, 230, 47).astype(int)
N_PARAMETERS = 1000


def build(*overrides: str, seed: int = 0) -> RunTiming:
    """Build the times of a made-up run from the default config plus ``--set`` overrides."""
    config = load_config(overrides=overrides).with_model_size(N_PARAMETERS)
    return build_run_timing(config, N_TRAIN, np.random.default_rng(seed))


def assert_same_times(first: RunTiming, second: RunTiming) -> None:
    """Every number of the two runs is identical, not just close."""
    np.testing.assert_array_equal(first.speeds, second.speeds)
    np.testing.assert_array_equal(first.round_times, second.round_times)
    assert first.deadline == second.deadline


def test_times_follow_the_two_equations() -> None:
    """d(s) and D recomputed from the drawn speeds, with B = 1,000 x 4 = 4,000 bytes and E = 2."""
    timing = build()
    u, b = timing.speeds
    np.testing.assert_allclose(timing.round_times, N_TRAIN * 2 * u + 4000 / b)
    assert timing.model_size == 4000
    assert timing.deadline == pytest.approx(1.5 * np.percentile(timing.round_times, 90))


@pytest.mark.parametrize("mechanism", reg.MECHANISMS.names())
def test_mechanism_does_not_change_the_times(mechanism: str) -> None:
    """CP2: the same seed gives the same d and D whichever mechanism runs."""
    assert_same_times(build(), build(f"selection.mechanism={mechanism}"))


@pytest.mark.parametrize(
    "override", ["availability.scenario=S3", "tiers.assignment=random", "fl.K=5"]
)
def test_tiers_and_scenario_do_not_change_the_times(override: str) -> None:
    """Ch3 3.4.9: the draws are independent of the availability tiers."""
    assert_same_times(build(), build(override))


def test_seed_changes_the_times() -> None:
    """Another seed gives other times, so the seeds are real repeats."""
    assert build(seed=0).deadline != build(seed=1).deadline


def test_deadline_scale_changes_only_the_deadline() -> None:
    """The sensitivity runs keep the stations' times, so they isolate the deadline."""
    full, half = build(), build("timing.deadline_scale=0.5")
    np.testing.assert_array_equal(full.round_times, half.round_times)
    assert half.deadline == pytest.approx(full.deadline / 2)
    assert half.n_slower_than_deadline > full.n_slower_than_deadline


def test_model_size_is_required() -> None:
    """Without a model there is no upload time, and the message says what to do."""
    with pytest.raises(TimingError, match="with_model_size"):
        build_run_timing(ResolvedConfig(), N_TRAIN, np.random.default_rng(0))


@pytest.mark.parametrize("rows", [N_TRAIN[:-1], np.append(N_TRAIN, 100)])
def test_every_station_needs_a_row_count(rows: np.ndarray) -> None:
    """46 or 48 counts stop the run and say how many were expected."""
    config = ResolvedConfig().with_model_size(N_PARAMETERS)
    with pytest.raises(TimingError, match=rf"for {len(rows)} stations, but fl\.n_clients is 47"):
        build_run_timing(config, rows, np.random.default_rng(0))


@pytest.mark.parametrize("value", [".inf", ".nan"])
@pytest.mark.parametrize(
    "key",
    [
        "sigma",
        "median_time_per_sample",
        "median_bandwidth",
        "deadline_multiplier",
        "deadline_percentile",
        "deadline_scale",
        "per_round_jitter",
    ],
)
def test_infinite_settings_are_refused(key: str, value: str) -> None:
    """Every timing number must be finite, and the message names the setting."""
    with pytest.raises(ConfigError, match=rf"timing\.{key}: .*finite number"):
        load_config(overrides=[f"timing.{key}={value}"])


def test_infinite_clip_percentile_is_refused() -> None:
    """The pair of percentiles is checked value by value."""
    with pytest.raises(ConfigError, match=r"timing\.clip_percentiles\.1: .*finite number"):
        load_config(overrides=["timing.clip_percentiles=[5, .inf]"])


def test_timing_file_holds_every_field(tmp_path: Path) -> None:
    """timing.json has u, b and d for 47 stations, D, B and the count, all as computed."""
    timing = build("timing.deadline_scale=0.5")
    path = write_timing(tmp_path / "seed_0", timing)
    assert path == tmp_path / "seed_0" / "timing.json"
    saved = json.loads(path.read_text())
    assert set(saved) == {"u", "b", "d", "D", "B", "n_stations_d_gt_D"}
    np.testing.assert_array_equal([saved["u"], saved["b"]], timing.speeds)
    np.testing.assert_array_equal(saved["d"], timing.round_times)
    assert (saved["D"], saved["B"]) == (timing.deadline, 4000)
    assert saved["n_stations_d_gt_D"] == sum(d > saved["D"] for d in saved["d"]) > 0


def test_timing_file_is_the_same_bytes_for_both_approaches(tmp_path: Path) -> None:
    """Paired runs can be checked by comparing the files (plan 12, completeness check)."""
    baseline = write_timing(tmp_path / "a", build("selection.mechanism=baseline_fedavg"))
    adapted = write_timing(tmp_path / "b", build("selection.mechanism=f3ast"))
    assert baseline.read_bytes() == adapted.read_bytes()
