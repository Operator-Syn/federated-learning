#!/usr/bin/env python3
"""Measure how often stations miss the deadline at each level of round-to-round noise.

The numbers in ``docs/thesis-additions/noisy-sensitivity-run.md`` come from this script. It trains
nothing: it draws the station times of many seeds, exactly as a run would before round 1, and counts
the times that end after the deadline.

It needs the number of training rows of each station, which ``ambagai data build`` writes to
``data/processed/clients/manifest.json``. It prints totals over all stations only, never the figures
of one station.

Usage:
    measure_round_noise.py [--manifest PATH] [--parameters N] [--bandwidth B] [--seeds N]
                           [--levels LEVEL [LEVEL ...]]
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.timing.draws import TimingError
from ambagai.timing.round_noise import draw_round_times
from ambagai.timing.run_timing import build_run_timing, required_model_size

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data" / "processed" / "clients" / "manifest.json"
# The default model, two hidden layers of 64 and 32 units (plan 15, Q7).
DEFAULT_PARAMETERS = 7555
DEFAULT_SEEDS = 300
# No noise, then the two levels of the sensitivity runs.
DEFAULT_LEVELS = (0.0, 0.2, 0.5)
# 90% of the draws of a normal distribution lie within this many spreads of its middle.
NINE_IN_TEN = 1.645


class MeasureError(ValueError):
    """The input is missing or cannot be used; the message says what to do."""


@dataclass(frozen=True)
class Lateness:
    """What one noise level does, averaged over the seeds.

    Attributes:
        level: ``timing.per_round_jitter``.
        late_share: the part of all station rounds that end after the deadline.
        always_late_share: the part of the seeds with a station that is late in every round.
        stations_ever_late: how many stations are late at least once in a run.
    """

    level: float
    late_share: float
    always_late_share: float
    stations_ever_late: float


def read_n_train(path: Path) -> NDArray[np.int64]:
    """Read n(s), the training rows of every station, in client order.

    Args:
        path: the client manifest that ``ambagai data build`` writes.

    Returns:
        One count per station. The station ids are dropped here, so nothing later can print them.

    Raises:
        MeasureError: when the file is missing or is not a client manifest.
    """
    try:
        counts = json.loads(path.read_text(encoding="utf-8"))["n_train"]
        return np.array(list(counts.values()), dtype=np.int64)
    except FileNotFoundError as error:
        raise MeasureError(f"{path} is missing; run `uv run ambagai data build` first") from error
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise MeasureError(f"{path} is not a client manifest; build the data again") from error


def equal_split_bandwidth(config: ResolvedConfig, n_train: NDArray[np.int64]) -> float:
    """Return the bandwidth at which a typical station trains as long as it uploads.

        b = B / (n * E * u)

    With 30,220 bytes, 191 rows, 2 epochs and 1 time unit per sample this is
    30,220 / (191 x 2 x 1) = 79 (Yash Dec 26, plan 15, Q7).

    Args:
        config: a config with the model size set.
        n_train: n(s) per station; the middle one is the typical station.

    Returns:
        A value for ``timing.median_bandwidth``.
    """
    training_time = (
        float(np.median(n_train)) * config.train.local_epochs * config.timing.median_time_per_sample
    )
    return required_model_size(config) / training_time


def late_rounds(config: ResolvedConfig, n_train: NDArray[np.int64], seed: int) -> NDArray[np.bool_]:
    """Draw one seed's station times as a run does, and mark the late ones.

    Args:
        config: the config of one noise level.
        n_train: n(s) per station.
        seed: the run's seed.

    Returns:
        Booleans of shape ``[T, stations]``.
    """
    streams = derive_streams(seed)
    timing = build_run_timing(config, n_train, streams.timing)
    return draw_round_times(config, n_train, timing, streams.round_noise).late()


def measure(config: ResolvedConfig, n_train: NDArray[np.int64], n_seeds: int) -> Lateness:
    """Average the lateness of one noise level over seeds 0 to ``n_seeds - 1``.

    Args:
        config: the config of the noise level.
        n_train: n(s) per station.
        n_seeds: how many seeds to draw.

    Returns:
        The averages.
    """
    # The part of the rounds in which each station is late, one row per seed.
    late_parts = np.array([late_rounds(config, n_train, s).mean(axis=0) for s in range(n_seeds)])
    return Lateness(
        level=config.timing.per_round_jitter,
        late_share=float(late_parts.mean()),
        always_late_share=float((late_parts == 1).any(axis=1).mean()),
        stations_ever_late=float((late_parts > 0).sum(axis=1).mean()),
    )


def table(rows: list[Lateness]) -> str:
    """Format the results as a Markdown table.

    Args:
        rows: one result per noise level.

    Returns:
        The table, ready to print or paste.
    """
    lines = [
        "| Level | Speed in 9 of 10 rounds, times the usual | Station rounds late "
        "| Seeds with a station late in every round | Stations late at least once |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        low, high = np.exp(-NINE_IN_TEN * row.level), np.exp(NINE_IN_TEN * row.level)
        lines.append(
            f"| {row.level:g} | {low:.2f} to {high:.2f} | {row.late_share:.1%} "
            f"| {row.always_late_share:.0%} | {row.stations_ever_late:.1f} |"
        )
    return "\n".join(lines)


def positive_int(text: str) -> int:
    """Read a whole number of at least 1 from the command line.

    Args:
        text: what was typed.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: when it is not one.
    """
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of at least 1")
    return int(text)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line; the defaults give the numbers in the thesis note."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--parameters", type=positive_int, default=DEFAULT_PARAMETERS)
    parser.add_argument(
        "--bandwidth", type=float, help="default: training and upload take equal time"
    )
    parser.add_argument("--seeds", type=positive_int, default=DEFAULT_SEEDS)
    parser.add_argument("--levels", type=float, nargs="+", default=list(DEFAULT_LEVELS))
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Lateness]:
    """Measure every requested level.

    Args:
        args: the parsed command line.

    Returns:
        One result per level, in the order asked for.
    """
    n_train = read_n_train(args.manifest)
    bandwidth = args.bandwidth
    if bandwidth is None:
        base = load_config().with_model_size(args.parameters)
        bandwidth = equal_split_bandwidth(base, n_train)
    results = []
    for level in args.levels:
        overrides = [f"timing.median_bandwidth={bandwidth}", f"timing.per_round_jitter={level}"]
        config = load_config(overrides=overrides).with_model_size(args.parameters)
        results.append(measure(config, n_train, args.seeds))
        # Progress goes to stderr, so the table can be piped into a file.
        print(f"measured level {level:g} over {args.seeds} seeds", file=sys.stderr)
    return results


def main(argv: list[str] | None = None) -> int:
    """Print the table; return 1 with a message when the input cannot be used."""
    args = parse_args(argv)
    try:
        print(table(run(args)))
    except (MeasureError, ConfigError, TimingError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
