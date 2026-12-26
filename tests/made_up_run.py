"""A made-up baseline run without training, for the tests of the run records.

Everything around the training is the real code: the streams, the availability, the timing, the
baseline and FedAvg. Training is replaced by adding a small fixed step to the model, which takes no
time and needs no data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ambagai.availability.draw import RunAvailability, draw_availability
from ambagai.availability.files import write_availability
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import SeedStreams, derive_streams
from ambagai.logging.final_model import write_final_model
from ambagai.logging.round_record import RoundRecord, RunFacts
from ambagai.logging.run_folder import RunFolder, start_run
from ambagai.logging.runlog import RunLog
from ambagai.logging.summary import RunSummary
from ambagai.selection.base import Params, RunContext
from ambagai.selection.build import build_selector, selection_stream
from ambagai.timing.round_noise import RoundTimes, draw_round_times
from ambagai.timing.round_noise_files import write_round_noise
from ambagai.timing.round_time import returning_stations, round_duration
from ambagai.timing.run_timing import RunTiming, build_run_timing
from ambagai.timing.timing_file import write_timing

STATIONS = 47
ROWS = np.arange(120, 120 + STATIONS)


def baseline_config(**fl: int) -> ResolvedConfig:
    """The baseline under S2 with a model of 7,555 parameters; ``fl`` sets K or T."""
    config = ResolvedConfig.model_validate(
        {"selection": {"mechanism": "baseline_fedavg"}, "fl": {"T": 12, **fl}}
    )
    return config.with_model_size(7_555)


def noisy_config(level: float) -> ResolvedConfig:
    """The same with times that change every round and late updates dropped."""
    data = baseline_config().to_dict()
    data["timing"] |= {"per_round_jitter": level, "timeout_reachable": True}
    return ResolvedConfig.model_validate(data)


def shares() -> pd.DataFrame:
    """A zero-allocation share for each of 47 made-up stations."""
    ids = [f"BHS{number:02d}" for number in range(1, STATIONS + 1)]
    return pd.DataFrame({"station_id": ids, "zero_share": np.linspace(0, 0.9, STATIONS)})


def draw_run(
    config: ResolvedConfig, streams: SeedStreams
) -> tuple[RunAvailability, RunTiming, RoundTimes]:
    """Everything random that is fixed before round 1."""
    timing = build_run_timing(config, ROWS, streams.timing)
    times = draw_round_times(config, ROWS, timing, streams.round_noise)
    return draw_availability(config, shares(), streams.availability), timing, times


def facts_of(config: ResolvedConfig, deadline: float) -> RunFacts:
    """The facts of a baseline run."""
    return RunFacts(
        n_stations=STATIONS,
        n_rounds=config.fl.T,
        deadline=deadline,
        sees_availability=False,
        timeout_reachable=config.timing.timeout_reachable,
    )


def play_rounds(
    config: ResolvedConfig, streams: SeedStreams, online: np.ndarray, times: RoundTimes
) -> tuple[RunLog, Params]:
    """Run every round and return the log and the final model."""
    selector, rng = build_selector(config), selection_stream(config, streams)
    selector.reset(RunContext(ROWS, config.fl.K, config.fl.T, streams))
    log = RunLog(facts_of(config, times.deadline))
    model: Params = [np.zeros((3, 2), np.float32), np.zeros(2, np.float32)]
    counts, everyone = np.zeros(STATIONS, dtype=int), list(range(STATIONS))
    for t in range(1, config.fl.T + 1):
        row, d = online[t - 1], times.in_round(t)
        checked_in = np.flatnonzero(row).tolist()
        selected = selector.select(t, everyone, checked_in, config.fl.K, counts, rng)
        returned = returning_stations(
            selected, row, d, times.deadline, config.timing.timeout_reachable
        )
        updates = {s: [a + np.float32(0.01 * (s + 1)) for a in model] for s in returned}
        model = selector.aggregate(model, updates, selected, returned)
        counts[selected] += 1
        selector.observe(t, selected, returned)
        log.add(
            RoundRecord(
                round=t,
                available=checked_in,
                selected=selected,
                returned=returned,
                duration=round_duration(selected, row, d, times.deadline, "deadline"),
                round_times=d,
                train_loss={s: 1.0 / (s + 1) for s in returned},
                state=selector.state_for_log(),
            )
        )
    return log, model


def model_hash(model: Params) -> str:
    """SHA-256 of the model's bytes."""
    return hashlib.sha256(b"".join(array.tobytes() for array in model)).hexdigest()


def summary_of(
    config: ResolvedConfig, seed: int, timing: RunTiming, log: RunLog, model: Params
) -> RunSummary:
    """The summary of a finished made-up run."""
    return RunSummary(
        condition_id=config.condition_id(),
        config_hash=config.config_hash(),
        seed=seed,
        T=log.n_rounds,
        D=timing.deadline,
        n_stations_d_gt_D=timing.n_slower_than_deadline,
        final_model_hash=model_hash(model),
        metrics={"total_time": log.total_time},
    )


def fill_folder(run: RunFolder, config: ResolvedConfig, seed: int) -> RunSummary:
    """Do the run and write every file except the ones ``finish`` writes."""
    streams = derive_streams(seed)
    availability, timing, times = draw_run(config, streams)
    write_availability(run.path, availability)
    write_timing(run.path, timing)
    write_round_noise(run.path, times)
    log, model = play_rounds(config, streams, availability.online, times)
    log.write(run.path, config.log.round_level)
    write_final_model(run.path, {str(i): torch.from_numpy(a) for i, a in enumerate(model)})
    return summary_of(config, seed, timing, log, model)


def do_run(out_dir: Path, config: ResolvedConfig, seed: int = 0) -> Path:
    """One complete made-up run."""
    with start_run(out_dir, config, seed, {}) as run:
        return run.finish(fill_folder(run, config, seed))
