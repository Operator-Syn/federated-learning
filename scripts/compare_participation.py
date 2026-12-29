#!/usr/bin/env python3
"""Compare who takes part and how long rounds last under every selection mechanism.

The tables in ``docs/mechanism_review.md``, "Who takes part, and how long a round lasts", come from
this script. It trains nothing and looks at no score. Each mechanism selects stations for the rounds
of a run, with the availability, the station times and the training rows of the study.

It needs the prepared data (``ambagai data build``). It prints averages over groups of stations and
over the seeds, never the figures of one station.

Usage:
    compare_participation.py [--k K [K ...]] [--seeds N] [--set KEY=VALUE ...]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from ambagai.config.loader import ConfigError, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import RunConditions, draw_conditions
from ambagai.engine.seeds import derive_streams
from ambagai.experiments.check4.play import Played, play
from ambagai.experiments.check4.stages import Stage
from ambagai.metrics.participation import jain_index
from ambagai.models.build import build_model
from ambagai.models.params import count_parameters
from ambagai.selection.build import BASELINE, build_selector
from ambagai.timing.round_time import round_duration
from ambagai.training.prepared import PreparedDataError, find_prepared_data, read_json
from ambagai.training.stations import read_input_shape, read_station_ids, read_zero_shares

REPO_ROOT = Path(__file__).resolve().parent.parent
MECHANISMS = (BASELINE, "f3ast", "rbcs_f", "e3cs")
FLOOR = 0.10
DEFAULT_K = (10, 5)
DEFAULT_SEEDS = 10
# How many stations count as the fastest, the slowest, and those with the fewest and most rows.
GROUP = 12


@dataclass(frozen=True)
class Stations:
    """What the prepared data says about the stations, in station order.

    Attributes:
        ids: the station ids; they are only used to match the files and are never printed.
        rows: training rows.
        zero_shares: the records that decide the tiers.
        parameters: how many parameters the study's model has.
    """

    ids: tuple[str, ...]
    rows: NDArray[np.int64]
    zero_shares: pd.DataFrame
    parameters: int


@dataclass(frozen=True)
class Outcome:
    """What one run, or the average of several, shows.

    Attributes:
        below: stations with a rate below the participation target.
        lowest: the lowest rate of a station.
        high: average rate of the high tier.
        medium: average rate of the medium tier.
        low: average rate of the low tier.
        fastest: average rate of the 12 fastest stations.
        slowest: average rate of the 12 slowest stations.
        most_rows: average rate of the 12 stations with the most training rows.
        fewest_rows: average rate of the 12 stations with the fewest.
        evenness: Jain's index over all stations.
        round_time: average round duration as a part of the deadline.
    """

    below: float
    lowest: float
    high: float
    medium: float
    low: float
    fastest: float
    slowest: float
    most_rows: float
    fewest_rows: float
    evenness: float
    round_time: float


# ------------------------------------------------------------------------------------- the inputs
def read_stations(config: ResolvedConfig, root: Path) -> Stations:
    """Read the stations from the prepared data.

    Args:
        config: the config that says which data to use.
        root: the repository root.

    Returns:
        The stations.

    Raises:
        PreparedDataError: when ``ambagai data build`` has to run first.
    """
    files = find_prepared_data(config, root)
    ids = read_station_ids(files)
    counts = read_json(files.clients / "manifest.json")["n_train"]
    model = build_model(config.model, read_input_shape(files), derive_streams(0).model_init)
    rows = np.array([counts[station] for station in ids], dtype=np.int64)
    return Stations(ids, rows, read_zero_shares(files), count_parameters(model))


def run_config(overrides: list[str], mechanism: str, k: int, rho: float) -> ResolvedConfig:
    """Return the config of one mechanism.

    Args:
        overrides: ``key=value`` settings from the command line.
        mechanism: its name.
        k: stations per round.
        rho: the participation floor.

    Returns:
        The resolved config, under scenario S2 unless an override says otherwise.
    """
    own = [f"selection.mechanism={mechanism}", f"fl.K={k}", f"selection.floor.rho={rho}"]
    return load_config(overrides=["availability.scenario=S2", *overrides, *own])


# --------------------------------------------------------------------------------------- one run
def make_stage(
    config: ResolvedConfig, stations: Stations, drawn: RunConditions, seed: int
) -> Stage:
    """Put the drawn conditions of a run into the form that ``check4.play`` plays.

    Args:
        config: the run's config.
        stations: the stations.
        drawn: who is online and how long everyone takes.
        seed: the run's seed.

    Returns:
        The stage.
    """
    online = drawn.availability.online
    times = np.array([drawn.round_times.in_round(t) for t in range(1, len(online) + 1)])
    return Stage(
        "the study's stations", drawn.availability.tiers, stations.rows, config.fl.K, online,
        times, drawn.timing.median_time, seed,
    )  # fmt: skip


def mean_round_time(config: ResolvedConfig, played: Played, deadline: float) -> float:
    """Return the average round duration (Eq 3.20) as a part of the deadline."""
    stage = played.stage
    seconds = [
        round_duration(
            np.flatnonzero(chosen).tolist(), online, times, deadline,
            config.timing.empty_round_duration,
        )
        for chosen, online, times in zip(played.selected, stage.online, stage.times, strict=True)
    ]  # fmt: skip
    return float(np.mean(seconds)) / deadline


def summarise(config: ResolvedConfig, played: Played, deadline: float) -> Outcome:
    """Work the numbers of one run out.

    Args:
        config: the run's config.
        played: what the mechanism did.
        deadline: D of the run.

    Returns:
        The numbers.
    """
    stage = played.stage
    # A round counts for a station when its update arrived (Ch3 3.5.1).
    rates = played.returned.mean(axis=0)
    tier = {name: rates[np.array(stage.groups) == name].mean() for name in set(stage.groups)}
    by_time, by_rows = np.argsort(stage.times.mean(axis=0)), np.argsort(stage.rows)
    return Outcome(
        below=float((rates < config.exp2.participation_target).sum()),
        lowest=float(rates.min()),
        high=float(tier["high"]),
        medium=float(tier["medium"]),
        low=float(tier["low"]),
        fastest=float(rates[by_time[:GROUP]].mean()),
        slowest=float(rates[by_time[-GROUP:]].mean()),
        most_rows=float(rates[by_rows[-GROUP:]].mean()),
        fewest_rows=float(rates[by_rows[:GROUP]].mean()),
        evenness=jain_index(rates) or 0.0,
        round_time=mean_round_time(config, played, deadline),
    )


def one_run(config: ResolvedConfig, stations: Stations, seed: int) -> Outcome:
    """Draw the conditions of a run, let the mechanism select, and summarise it.

    Args:
        config: the run's config.
        stations: the stations.
        seed: the run's seed.

    Returns:
        The numbers of this run.
    """
    sized = config.with_model_size(stations.parameters)
    drawn = draw_conditions(
        sized, stations.zero_shares, stations.ids, stations.rows, derive_streams(seed)
    )
    played = play(build_selector(sized), make_stage(sized, stations, drawn, seed))
    return summarise(sized, played, drawn.timing.deadline)


# ------------------------------------------------------------------------------------ the tables
def over_seeds(outcomes: list[Outcome]) -> Outcome:
    """Average the runs of all seeds; the lowest rate stays the lowest of them all."""
    values = {
        field.name: float(np.mean([getattr(one, field.name) for one in outcomes]))
        for field in fields(Outcome)
    }
    return Outcome(**(values | {"lowest": min(one.lowest for one in outcomes)}))


def as_row(name: str, k: int, rho: float, outcome: Outcome) -> dict[str, str]:
    """Write one line of the table."""
    return {
        "K": str(k),
        "Floor": f"{rho:g}",
        "Mechanism": name,
        "Below target": f"{outcome.below:.1f}",
        "Lowest": f"{outcome.lowest:.3f}",
        "High": f"{outcome.high:.2f}",
        "Medium": f"{outcome.medium:.2f}",
        "Low": f"{outcome.low:.2f}",
        "12 fastest": f"{outcome.fastest:.2f}",
        "12 slowest": f"{outcome.slowest:.2f}",
        "12 most rows": f"{outcome.most_rows:.2f}",
        "12 fewest rows": f"{outcome.fewest_rows:.2f}",
        "Evenness": f"{outcome.evenness:.2f}",
        "Round / deadline": f"{outcome.round_time:.2f}",
    }


def compare(args: argparse.Namespace, root: Path) -> pd.DataFrame:
    """Compare every mechanism with and without the floor.

    Args:
        args: the parsed command line.
        root: the repository root, with the prepared data.

    Returns:
        One row per K, floor and mechanism. The baseline never has a floor.
    """
    stations = read_stations(load_config(overrides=args.set), root)
    rows = []
    for k in args.k:
        for rho in (FLOOR, 0.0):
            for name in MECHANISMS:
                if name == BASELINE and rho > 0:
                    continue
                config = run_config(args.set, name, k, rho)
                runs = [one_run(config, stations, seed) for seed in range(args.seeds)]
                rows.append(as_row(name, k, rho, over_seeds(runs)))
                # Progress goes to stderr, so the table can be piped into a file.
                print(f"played {name}, K = {k}, floor {rho:g}", file=sys.stderr)
    return pd.DataFrame(rows)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line; the defaults give the numbers in the review."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--k", type=int, nargs="+", default=list(DEFAULT_K))
    parser.add_argument("--seeds", type=int, default=DEFAULT_SEEDS, help="seeds 0 to N - 1")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    """Print the table; return 1 with a message when the input cannot be used."""
    args = parse_args(argv)
    # Every run would log its conditions again; only warnings matter here.
    logging.getLogger("ambagai").setLevel(logging.WARNING)
    try:
        table = compare(args, root)
    except (PreparedDataError, ConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(table.to_markdown(index=False, disable_numparse=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
