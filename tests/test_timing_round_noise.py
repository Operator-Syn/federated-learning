"""Station speeds that change every round, off by default (T-TIME-09).

The rule under test (plan 06, "Noise between rounds"):

    u(s, t) = u(s) * exp(level * Z_u(s, t)),   b(s, t) = b(s) * exp(level * Z_b(s, t))
    d(s, t) = n(s) * E * u(s, t) + B / b(s, t)

The deadline stays the one from the usual times, and with ``timing.timeout_reachable`` on a station
returns in round t only when d(s, t) <= D. All numbers here are made up.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ambagai.config import registry as reg
from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.timing.draws import StationSpeeds, TimingError
from ambagai.timing.round_noise import RoundTimes, draw_round_times, noisy_speeds
from ambagai.timing.round_noise_files import write_round_noise
from ambagai.timing.round_time import returning_stations, round_duration, station_round_times
from ambagai.timing.run_timing import RunTiming, build_run_timing
from ambagai.timing.timing_file import write_timing

N_TRAIN = np.linspace(20, 230, 47).astype(int)
# 20 bytes per time unit makes training and upload similar for the made-up model of 4,000 bytes.
BASE = ("timing.median_bandwidth=20",)
LOW, HIGH = "timing.per_round_jitter=0.2", "timing.per_round_jitter=0.5"


def build(*overrides: str, seed: int = 0) -> tuple[ResolvedConfig, RunTiming, RoundTimes]:
    """Build a made-up run's usual times and its times per round from the seed's own streams."""
    config = load_config(overrides=[*BASE, *overrides]).with_model_size(1000)
    streams = derive_streams(seed)
    timing = build_run_timing(config, N_TRAIN, streams.timing)
    return config, timing, draw_round_times(config, N_TRAIN, timing, streams.round_noise)


# -- off, the default -------------------------------------------------------------------------
def test_without_noise_every_round_has_the_usual_times() -> None:
    """The main runs: 150 rows, each exactly d(s), and the noise stream is not touched."""
    config, timing, rounds = build()
    assert config.timing.per_round_jitter == 0.0
    assert rounds.times.shape == (150, 47)
    assert (rounds.times == timing.round_times).all()
    stream = derive_streams(0).round_noise
    draw_round_times(config, N_TRAIN, timing, stream)
    assert stream.random() == derive_streams(0).round_noise.random()


def test_without_noise_no_file_is_written(tmp_path: Path) -> None:
    """A main run's folder has the same files as before the option existed."""
    assert write_round_noise(tmp_path / "seed_0", build()[2]) == []
    assert not (tmp_path / "seed_0").exists()


def test_noise_leaves_the_usual_times_and_the_deadline_alone(tmp_path: Path) -> None:
    """``timing.json`` has the same bytes with and without noise, so D is the same too."""
    plain = write_timing(tmp_path / "plain", build()[1])
    noisy = write_timing(tmp_path / "noisy", build(HIGH)[1])
    assert plain.read_bytes() == noisy.read_bytes()
    assert build(HIGH)[2].deadline == build()[1].deadline


# -- the draws --------------------------------------------------------------------------------
def test_speeds_follow_the_formula() -> None:
    """The first round uses the first 2 x 3 numbers of the stream: three for u, then three for b."""
    usual = StationSpeeds(np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0]))
    noisy = noisy_speeds(usual, 0.2, 4, np.random.default_rng(5))
    z = np.random.default_rng(5).standard_normal(6)
    np.testing.assert_allclose(
        noisy.time_per_sample[0], usual.time_per_sample * np.exp(0.2 * z[:3])
    )
    np.testing.assert_allclose(noisy.bandwidth[0], usual.bandwidth * np.exp(0.2 * z[3:]))


def test_round_times_by_hand() -> None:
    """Usual: 200 x 2 x 0.01 + 50 / 10 = 9. Slow computer: 8 + 5 = 13. Half the signal: 4 + 10."""
    speeds = StationSpeeds(np.array([[0.01], [0.02], [0.01]]), np.array([[10.0], [10.0], [5.0]]))
    times = station_round_times(np.array([200]), 2, speeds, 50)
    np.testing.assert_allclose(times, [[9.0], [13.0], [14.0]])


@pytest.mark.parametrize(("level", "low", "high"), [(0.2, 0.72, 1.39), (0.5, 0.44, 2.28)])
def test_nine_in_ten_factors_lie_in_the_stated_range(level: float, low: float, high: float) -> None:
    """The ranges given in the plan, and a middle value of 1, for both values."""
    usual = StationSpeeds(np.ones(47), np.ones(47))
    for factors in noisy_speeds(usual, level, 4000, np.random.default_rng(0)):
        assert np.median(factors) == pytest.approx(1, abs=0.01)
        assert np.percentile(factors, [5, 95]) == pytest.approx([low, high], abs=0.02)


def test_computer_and_connection_vary_separately() -> None:
    """A round with a bad signal says nothing about the computer, nor about the next round."""
    usual = StationSpeeds(np.ones(47), np.ones(47))
    u, b = (np.log(v) for v in noisy_speeds(usual, 0.5, 4000, np.random.default_rng(0)))
    assert abs(np.corrcoef(u.ravel(), b.ravel())[0, 1]) < 0.01
    assert abs(np.corrcoef(b[:-1].ravel(), b[1:].ravel())[0, 1]) < 0.01


@pytest.mark.parametrize(
    "override",
    [
        *(f"selection.mechanism={name}" for name in reg.MECHANISMS.names()),
        "fl.K=5",
        "selection.floor.rho=0.2",
        "availability.scenario=S3",
        "timing.timeout_reachable=true",
    ],
)
def test_selection_and_scenario_do_not_change_the_noise(override: str) -> None:
    """Both approaches meet the same slow rounds under one seed."""
    np.testing.assert_array_equal(build(HIGH)[2].times, build(HIGH, override)[2].times)


def test_seed_changes_the_noise_and_more_rounds_keep_the_earlier_ones() -> None:
    """Seeds are real repeats, and raising T does not redraw the rounds already there."""
    short, other = build(HIGH)[2].times, build(HIGH, seed=1)[2].times
    longer = build(HIGH, "fl.T=200")[2].times
    assert not np.array_equal(short, other)
    np.testing.assert_array_equal(longer[:150], short)


def test_the_noise_stream_decides_the_rounds() -> None:
    """With the same usual times, another seed's noise stream gives other rounds.

    Two seeds also differ in their usual speeds, so only fixed usual times show that the noise
    follows the seed.
    """
    config, timing, rounds = build(HIGH)
    same, other = (
        draw_round_times(config, N_TRAIN, timing, derive_streams(seed).round_noise)
        for seed in (0, 1)
    )
    np.testing.assert_array_equal(same.times, rounds.times)
    # Every single draw is new, not just some of them.
    assert (other.times != rounds.times).all()


def test_times_cannot_be_changed_by_accident() -> None:
    """The table is shared by all rounds, so writing into it is an error."""
    for rounds in (build()[2], build(LOW)[2]):
        with pytest.raises(ValueError, match="read-only"):
            rounds.times[0, 0] = 1.0


# -- one round after another --------------------------------------------------------------------
def test_a_late_station_can_return_in_the_next_round() -> None:
    """D = 12: station 1 takes 15 in round 1 and is dropped, then 11 in round 2 and returns."""
    rounds = RoundTimes(0.2, np.array([[9.0, 15.0], [9.0, 11.0]]), 12.0)
    online = np.array([True, True])
    first, second = (
        returning_stations([0, 1], online, rounds.in_round(t), rounds.deadline, True)
        for t in (1, 2)
    )
    assert (first, second) == ([0], [0, 1])
    lengths = [
        round_duration([0, 1], online, rounds.in_round(t), rounds.deadline, "deadline")
        for t in (1, 2)
    ]
    assert lengths == [12.0, 11.0]


def test_a_whole_run_follows_the_rule() -> None:
    """Every round of a noisy run: who returns and how long it lasts, checked station by station."""
    config, _, rounds = build(HIGH, "timing.timeout_reachable=true")
    draw = np.random.default_rng(9)
    for t in range(1, config.fl.T + 1):
        times = rounds.in_round(t)
        online = draw.random(47) < 0.7
        selected = draw.choice(47, size=config.fl.K, replace=False).tolist()
        returned = returning_stations(
            selected, online, times, rounds.deadline, config.timing.timeout_reachable
        )
        assert returned == [s for s in selected if online[s] and times[s] <= rounds.deadline]
        length = round_duration(selected, online, times, rounds.deadline, "deadline")
        everyone_back = returned == selected
        assert length == (max(times[s] for s in selected) if everyone_back else rounds.deadline)


@pytest.mark.parametrize("round_number", [0, -1, 151])
def test_a_round_outside_the_run_is_an_error(round_number: int) -> None:
    """Rounds count from 1, so 0 must not quietly mean the last round."""
    with pytest.raises(TimingError, match=f"round {round_number} is not in 1 to 150"):
        build()[2].in_round(round_number)


# -- files and settings -------------------------------------------------------------------------
def test_files_hold_the_times_and_how_often_stations_are_late(tmp_path: Path) -> None:
    """Counts recomputed from the saved table equal the saved record."""
    rounds = build(HIGH)[2]
    paths = write_round_noise(tmp_path / "seed_0", rounds)
    assert [path.name for path in paths] == ["round_times.npy", "round_noise.json"]
    times, record = np.load(paths[0]), json.loads(paths[1].read_text())
    np.testing.assert_array_equal(times, rounds.times)
    late = times > record["D"]
    assert record["late_rounds"] == late.sum(axis=0).tolist()
    assert record["late_share"] == pytest.approx(sum(record["late_rounds"]) / (150 * 47))
    assert record["n_stations_ever_late"] == sum(count > 0 for count in record["late_rounds"]) > 0
    assert (record["per_round_jitter"], record["T"]) == (0.5, 150)


def test_files_are_the_same_bytes_for_both_approaches(tmp_path: Path) -> None:
    """Paired noisy runs can be compared file by file, like the main runs."""
    baseline = write_round_noise(
        tmp_path / "a", build(LOW, "selection.mechanism=baseline_fedavg")[2]
    )
    adapted = write_round_noise(tmp_path / "b", build(LOW, "selection.mechanism=f3ast")[2])
    assert [p.read_bytes() for p in baseline] == [p.read_bytes() for p in adapted]


@pytest.mark.parametrize("value", ["-0.1", "20"])
def test_a_level_outside_0_to_1_is_refused(value: str) -> None:
    """Twenty percent typed as 20 would change speeds millions of times over; the message helps."""
    with pytest.raises(ConfigError, match=r"per_round_jitter must be from 0 .* to 1, got"):
        load_config(overrides=[f"timing.per_round_jitter={value}"])


@pytest.mark.parametrize(("variant", "level"), [("low", 0.2), ("high", 0.5)])
def test_the_two_sensitivity_runs_switch_on_noise_and_dropping(variant: str, level: float) -> None:
    """Experiment 3 with noise and late updates dropped; the main experiment has neither."""
    noisy = load_config(experiment=f"sensitivity_round_noise_{variant}").timing
    main = load_config(experiment="exp3").timing
    assert (noisy.per_round_jitter, noisy.timeout_reachable) == (level, True)
    assert (main.per_round_jitter, main.timeout_reachable) == (0.0, False)
