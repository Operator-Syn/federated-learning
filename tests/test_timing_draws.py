"""Station speed and bandwidth draws, Ch3 3.4.9 (T-TIME-01, T-TIME-06, T-TIME-08).

The rule under test (plan 06, "Timing model"):

    u(s) = median_u * exp(0.75 * Z_u(s)),   b(s) = median_b * exp(0.75 * Z_b(s))

each clipped at the 5th and 95th percentiles of its distribution. Those percentiles are
e^(-0.75 x 1.645) = 0.291 and e^(0.75 x 1.645) = 3.434 times the median, about 12 times apart.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from ambagai.config.schema import TimingConfig
from ambagai.timing.draws import (
    LognormalTiming,
    TimingError,
    TraceTiming,
    draw_station_speeds,
    lognormal_bounds,
    lognormal_draws,
)

N_STATIONS = 47
# Enough draws for the sample percentiles to settle close to the true ones.
MANY = 200_000


def rng(seed: int = 0) -> np.random.Generator:
    """A fresh generator standing in for the seed's timing stream."""
    return np.random.default_rng(seed)


def write_trace(path: Path, rows: Sequence[tuple[object, object]]) -> str:
    """Write a made-up trace CSV and return its path as the config expects it."""
    lines = ["device,time_per_sample,bandwidth"]
    lines += [f"device{i},{u},{b}" for i, (u, b) in enumerate(rows)]
    path.write_text("\n".join(lines) + "\n")
    return str(path)


# -- log-normal option ------------------------------------------------------------------------
def test_percentile_ratio_is_about_12_before_clipping() -> None:
    """CP2: the unclipped 95th percentile is about 12 times the 5th."""
    low, high = np.percentile(lognormal_draws(1.0, 0.75, MANY, rng()), [5, 95])
    assert high / low == pytest.approx(12, rel=0.05)


def test_median_of_the_draws_is_the_configured_median() -> None:
    """Half of the draws fall below the configured median."""
    assert np.median(lognormal_draws(4.0, 0.75, MANY, rng())) == pytest.approx(4.0, rel=0.02)


def test_draw_follows_the_formula() -> None:
    """A draw is median x e^(sigma x Z) for the Z the generator gives."""
    z = rng(3).standard_normal(5)
    np.testing.assert_array_equal(lognormal_draws(2.0, 0.75, 5, rng(3)), 2.0 * np.exp(0.75 * z))


def test_bounds_match_the_hand_calculation() -> None:
    """Median 1: 0.291 and 3.434. Median 10: ten times those."""
    assert lognormal_bounds(1.0, 0.75, (5, 95)) == pytest.approx((0.2912, 3.4340), abs=1e-3)
    assert lognormal_bounds(10.0, 0.75, (5, 95)) == pytest.approx((2.912, 34.340), abs=1e-2)


def test_clipped_values_lie_inside_the_percentiles_and_reach_them() -> None:
    """CP2: nothing is outside the bounds, and values that were outside sit on the bound."""
    config = TimingConfig(median_time_per_sample=2.0, median_bandwidth=5.0)
    speeds = LognormalTiming(config, MANY).draw(rng())
    for values, median in ((speeds.time_per_sample, 2.0), (speeds.bandwidth, 5.0)):
        low, high = lognormal_bounds(median, 0.75, (5, 95))
        assert values.min() == low and values.max() == high
        # 5 percent of the draws lie beyond each bound before clipping.
        assert np.mean(values == low) == pytest.approx(0.05, abs=0.005)
        assert np.mean(values == high) == pytest.approx(0.05, abs=0.005)


def test_clip_percentiles_come_from_the_config() -> None:
    """Percentiles 0 and 100 switch clipping off."""
    wide = LognormalTiming(TimingConfig(clip_percentiles=(0, 100)), 1000).draw(rng())
    np.testing.assert_array_equal(wide.time_per_sample, lognormal_draws(1.0, 0.75, 1000, rng()))


def test_time_and_bandwidth_are_independent() -> None:
    """A slow computer says nothing about the connection."""
    speeds = LognormalTiming(TimingConfig(), MANY).draw(rng())
    correlation = np.corrcoef(np.log(speeds.time_per_sample), np.log(speeds.bandwidth))[0, 1]
    assert abs(correlation) < 0.01


def test_same_generator_seed_gives_the_same_draws() -> None:
    """The same seed repeats the draws and another seed changes them."""
    first, again, other = (
        draw_station_speeds(TimingConfig(), N_STATIONS, rng(seed)) for seed in (7, 7, 8)
    )
    assert first.time_per_sample.shape == first.bandwidth.shape == (N_STATIONS,)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_unusable_settings_name_the_setting() -> None:
    """A spread so large that a value overflows is reported, not passed on."""
    config = TimingConfig(sigma=1e6, clip_percentiles=(0, 100))
    with (
        np.errstate(over="ignore"),
        pytest.raises(TimingError, match=r"timing\.median_time_per_sample and timing\.sigma"),
    ):
        LognormalTiming(config, N_STATIONS).draw(rng())


# -- trace option -----------------------------------------------------------------------------
def test_trace_gives_each_station_its_own_device(tmp_path: Path) -> None:
    """Pairs stay together, no device is used twice, and the seed repeats the choice."""
    rows = [(i + 1, 100 * (i + 1)) for i in range(60)]
    config = TimingConfig(option="trace", trace_file=write_trace(tmp_path / "trace.csv", rows))
    speeds = draw_station_speeds(config, N_STATIONS, rng(1))
    np.testing.assert_array_equal(speeds.bandwidth, 100 * speeds.time_per_sample)
    assert len(set(speeds.time_per_sample)) == N_STATIONS
    np.testing.assert_array_equal(speeds, draw_station_speeds(config, N_STATIONS, rng(1)))
    assert not np.array_equal(speeds, draw_station_speeds(config, N_STATIONS, rng(2)))


def test_trace_without_a_file_is_a_clear_error() -> None:
    """The config refuses it, and so does the option itself when built around that check."""
    config = TimingConfig()
    assert config.trace_file is None
    with pytest.raises(TimingError, match=r"timing\.trace_file is not set"):
        TraceTiming(config, N_STATIONS).draw(rng())


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "not found"),
        ("", "not a readable CSV"),
        ("time_per_sample,speed\n1,2\n", "no column bandwidth"),
        ("time_per_sample,bandwidth\n1,2\n0.5,0\n", r"position 1 is 0\.0"),
        ("time_per_sample,bandwidth\nfast,2\n", "position 0 is nan"),
        ("time_per_sample,bandwidth\n1,2\n1,3\n", "has 2 devices, but 3 stations"),
    ],
)
def test_unusable_trace_files_say_what_is_wrong(
    tmp_path: Path, content: str | None, message: str
) -> None:
    """Each kind of bad file stops the run with the file or the row to fix."""
    path = tmp_path / "trace.csv"
    if content is not None:
        path.write_text(content)
    config = TimingConfig(option="trace", trace_file=str(path))
    with pytest.raises(TimingError, match=message):
        draw_station_speeds(config, 3, rng())
