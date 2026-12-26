"""Draw each station's time per sample u(s) and upload bandwidth b(s) (Ch3 3.4.9, plan chapter 06).

Every station gets one pair (u, b) at the start of a run and keeps it for the whole run. Two options
are registered under ``timing.option``:

* ``lognormal`` (:class:`LognormalTiming`): log-normal draws around the configured medians, clipped
  at the configured percentiles;
* ``trace`` (:class:`TraceTiming`): pairs sampled from a file of measured devices.

Both take a NumPy generator, which must be the seed's ``timing`` stream (plan chapter 09). Nothing
here reads the selection mechanism, the availability scenario or the tiers, so the same generator
seed gives the same pairs whichever mechanism runs.

Units are arbitrary, but they must agree with each other: with the model size in bytes, a bandwidth
is bytes per time unit and a time per sample is in that same time unit.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np
import pandas as pd
from scipy.stats import norm

from ambagai.config import registry as reg
from ambagai.config.schema import TimingConfig
from ambagai.timing.events import log_speeds

# Columns a trace file must have: one row per measured device.
TRACE_COLUMNS = ("time_per_sample", "bandwidth")


class TimingError(ValueError):
    """The station times cannot be computed; the message names the setting or input to fix."""


class StationSpeeds(NamedTuple):
    """The pair drawn for every station, in station order.

    Attributes:
        time_per_sample: u(s), the time station s takes to process one training row.
        bandwidth: b(s), the upload bandwidth of station s.
    """

    time_per_sample: np.ndarray
    bandwidth: np.ndarray


class TimingModel(Protocol):
    """What every ``timing.option`` provides."""

    def draw(self, rng: np.random.Generator) -> StationSpeeds:
        """Draw one (u, b) pair per station from the seed's timing stream."""
        ...

    def origin(self, speeds: StationSpeeds) -> dict[str, object]:
        """Say for the log where the drawn pairs came from."""
        ...


def check_positive(name: str, values: np.ndarray, hint: str) -> None:
    """Stop when a value is not a positive finite number.

    Args:
        name: what the values are, for the message.
        values: the values to check, one per station.
        hint: what the reader should look at to fix it.

    Raises:
        TimingError: naming the first bad position (counted from 0) and its value.
    """
    bad = np.flatnonzero(~(np.isfinite(values) & (values > 0)))
    if bad.size:
        first = int(bad[0])
        raise TimingError(
            f"{name} must be a positive number for every station, but {bad.size} of {values.size} "
            f"are not (position {first} is {values.flat[first]}); check {hint}"
        )


def lognormal_draws(
    median: float, sigma: float, n_stations: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw one unclipped log-normal value per station.

        value(s) = median * exp(sigma * Z(s)),   Z(s) ~ Normal(0, 1)

    Each value is the median times e raised to sigma times a standard normal draw. With median 1 and
    sigma 0.75, a draw of Z = 0 gives 1 x e^0 = 1 and a draw of Z = 1 gives e^0.75, about 2.12.

    Args:
        median: the middle value; half of the draws fall below it.
        sigma: the spread on the log scale (``timing.sigma``).
        n_stations: how many values to draw.
        rng: the timing stream.

    Returns:
        ``n_stations`` positive values.
    """
    return median * np.exp(sigma * rng.standard_normal(n_stations))


def lognormal_bounds(
    median: float, sigma: float, percentiles: Sequence[float]
) -> tuple[float, float]:
    """Return the values at two percentiles of the log-normal distribution.

        bound(p) = median * exp(sigma * z(p))

    z(p) is the standard normal value with p percent of draws below it: z(5) = -1.645 and
    z(95) = 1.645. With median 1 and sigma 0.75 the bounds are e^(-0.75 x 1.645) = 0.291 and
    e^(0.75 x 1.645) = 3.434, and 3.434 / 0.291 is about 11.8, the "about 12 times" of Ch3 3.4.9.
    These are the percentiles of the distribution, not of the 47 values that happened to be drawn,
    so the bounds are the same in every run.

    Args:
        median: the middle value of the distribution.
        sigma: the spread on the log scale.
        percentiles: the low and the high percentile, 0 to 100. 0 and 100 mean no clipping.

    Returns:
        The low and the high bound.
    """
    low, high = median * np.exp(sigma * norm.ppf(np.asarray(percentiles, dtype=float) / 100))
    return float(low), float(high)


def clipped_lognormal(
    median: float, config: TimingConfig, n_stations: int, rng: np.random.Generator
) -> np.ndarray:
    """Draw log-normal values and move any outside the configured percentiles onto the bound.

    With bounds 0.291 and 3.434, a draw of 5.0 becomes 3.434, a draw of 0.1 becomes 0.291 and a draw
    of 1.2 stays 1.2.

    Args:
        median: the middle value of the quantity being drawn.
        config: the ``timing`` section (``sigma`` and ``clip_percentiles``).
        n_stations: how many values to draw.
        rng: the timing stream.

    Returns:
        ``n_stations`` values inside the bounds.
    """
    low, high = lognormal_bounds(median, config.sigma, config.clip_percentiles)
    return np.clip(lognormal_draws(median, config.sigma, n_stations, rng), low, high)


def clipped_stations(
    values: np.ndarray, median: float, config: TimingConfig
) -> dict[str, np.ndarray]:
    """Name the stations whose draw was moved onto a bound.

    A clipped value equals the bound exactly, and a draw that hits a bound by itself practically
    never happens.

    Args:
        values: one drawn value per station, from :func:`clipped_lognormal`.
        median: the middle value it was drawn around.
        config: the ``timing`` section.

    Returns:
        The positions at the low and at the high bound.
    """
    low, high = lognormal_bounds(median, config.sigma, config.clip_percentiles)
    return {"low": np.flatnonzero(values == low), "high": np.flatnonzero(values == high)}


@dataclass(frozen=True)
class LognormalTiming:
    """Log-normal speeds and bandwidths (registry ``lognormal``, the default).

    Attributes:
        config: the ``timing`` section.
        n_stations: how many stations need a pair.
    """

    config: TimingConfig
    n_stations: int

    def draw(self, rng: np.random.Generator) -> StationSpeeds:
        """Draw u(s) for every station, then b(s) for every station.

        The two are independent of each other, so a station with a slow computer can have a fast
        connection. The order (all u first, then all b) is part of what makes a seed repeatable.

        Args:
            rng: the timing stream.

        Returns:
            The clipped pairs.

        Raises:
            TimingError: when the settings give a value that is zero or not finite.
        """
        config = self.config
        speeds = StationSpeeds(
            time_per_sample=clipped_lognormal(
                config.median_time_per_sample, config, self.n_stations, rng
            ),
            bandwidth=clipped_lognormal(config.median_bandwidth, config, self.n_stations, rng),
        )
        check_positive(
            "time per sample",
            speeds.time_per_sample,
            "timing.median_time_per_sample and timing.sigma",
        )
        check_positive("bandwidth", speeds.bandwidth, "timing.median_bandwidth and timing.sigma")
        return speeds

    def origin(self, speeds: StationSpeeds) -> dict[str, object]:
        """Describe the distribution and name the stations it clipped.

        Args:
            speeds: what :meth:`draw` returned.

        Returns:
            The settings, and the positions of the stations whose value was moved onto a bound.
        """
        config = self.config
        return {
            "median_time_per_sample": config.median_time_per_sample,
            "median_bandwidth": config.median_bandwidth,
            "sigma": config.sigma,
            "clip_percentiles": config.clip_percentiles,
            "clipped": {
                "time_per_sample": clipped_stations(
                    speeds.time_per_sample, config.median_time_per_sample, config
                ),
                "bandwidth": clipped_stations(speeds.bandwidth, config.median_bandwidth, config),
            },
        }


def read_trace(path: Path) -> pd.DataFrame:
    """Read a trace file: a CSV with one measured device per row.

    Args:
        path: a CSV with the columns in :data:`TRACE_COLUMNS`; other columns are ignored.

    Returns:
        The two columns as numbers.

    Raises:
        TimingError: when the file is missing, is not a readable CSV, lacks a column, or holds a
            value that is not a positive number.
    """
    if not path.is_file():
        raise TimingError(f"timing.trace_file not found: {path}")
    try:
        table = pd.read_csv(path)
    except (ValueError, UnicodeDecodeError) as error:  # pandas' parser errors are ValueErrors
        raise TimingError(f"timing.trace_file {path} is not a readable CSV: {error}") from error
    missing = [column for column in TRACE_COLUMNS if column not in table.columns]
    if missing:
        raise TimingError(
            f"timing.trace_file {path} has no column {', '.join(missing)}; "
            f"it needs {' and '.join(TRACE_COLUMNS)}"
        )
    # Text and blanks become NaN here, so the check below reports them with their position.
    trace = table[list(TRACE_COLUMNS)].apply(pd.to_numeric, errors="coerce")
    for column in TRACE_COLUMNS:
        check_positive(f"{column} in {path}", trace[column].to_numpy(dtype=float), "that data row")
    return trace


@dataclass(frozen=True)
class TraceTiming:
    """Speeds and bandwidths of measured devices (registry ``trace``).

    No trace has been chosen yet, so none ships with the repository; the Ch3 candidate is FLASH
    (Yang et al., 2024). This class fixes what a chosen trace has to be converted to: the CSV read
    by :func:`read_trace`, with at least as many devices as stations.

    Attributes:
        config: the ``timing`` section (``trace_file``).
        n_stations: how many stations need a pair.
    """

    config: TimingConfig
    n_stations: int

    def draw(self, rng: np.random.Generator) -> StationSpeeds:
        """Give every station a different device, picked at random once per run.

        A device's two values stay together, because a trace records them on the same device. The
        values are used as recorded: the medians, sigma and clipping belong to ``lognormal``.

        Args:
            rng: the timing stream.

        Returns:
            The sampled pairs.

        Raises:
            TimingError: when no file is configured, the file is unusable (see
                :func:`read_trace`), or it has fewer devices than there are stations.
        """
        if not self.config.trace_file:
            raise TimingError(
                "timing.option is 'trace' but timing.trace_file is not set; give the path of a "
                f"CSV with the columns {' and '.join(TRACE_COLUMNS)}, or use timing.option: "
                "lognormal"
            )
        trace = read_trace(Path(self.config.trace_file))
        if len(trace) < self.n_stations:
            raise TimingError(
                f"timing.trace_file {self.config.trace_file} has {len(trace)} devices, but "
                f"{self.n_stations} stations each need their own"
            )
        picked = trace.iloc[rng.choice(len(trace), size=self.n_stations, replace=False)]
        return StationSpeeds(
            time_per_sample=picked["time_per_sample"].to_numpy(dtype=float),
            bandwidth=picked["bandwidth"].to_numpy(dtype=float),
        )

    def origin(self, speeds: StationSpeeds) -> dict[str, object]:
        """Name the file the pairs were measured in.

        Args:
            speeds: what :meth:`draw` returned; not used.

        Returns:
            The file as the config names it.
        """
        return {"trace_file": self.config.trace_file}


def draw_station_speeds(
    config: TimingConfig, n_stations: int, rng: np.random.Generator
) -> StationSpeeds:
    """Draw the pairs with the option named in ``timing.option``.

    Args:
        config: the ``timing`` section.
        n_stations: how many stations need a pair.
        rng: the seed's timing stream.

    Returns:
        One (u, b) pair per station.
    """
    model: TimingModel = reg.TIMING_OPTIONS.get_entry(config.option).resolve()(config, n_stations)
    speeds = model.draw(rng)
    log_speeds(speeds, config.option, model.origin(speeds))
    return speeds
