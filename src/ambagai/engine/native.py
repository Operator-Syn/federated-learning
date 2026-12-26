"""The reference engine: plain PyTorch and NumPy, one station after another (Ch3 3.4.1 and 3.4.8).

It trains the stations of a round in this process and takes everything else from the parts all
engines share: :mod:`~ambagai.engine.simulation` (before round 1),
:mod:`~ambagai.engine.round_steps` (selection and averaging) and :mod:`~ambagai.engine.run` (the
run folder and the scores). Flower results are compared with this engine's.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.round_steps import RoundBook, close_round, open_round
from ambagai.engine.run import run_simulation
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.engine.updates import train_stations
from ambagai.logging.provenance import data_manifests
from ambagai.logging.round_record import RoundRecord
from ambagai.logging.runlog import RunLog
from ambagai.logging.summary import RunSummary
from ambagai.models.params import Params


def play_round(
    simulation: Simulation, round_number: int, params: Params, counts: NDArray[np.int64]
) -> tuple[Params, RoundRecord]:
    """Play one synchronous round (plan chapter 02).

    Args:
        simulation: the run.
        round_number: t, from 1.
        params: w(t); not changed.
        counts: c(s, t); not changed.

    Returns:
        w(t + 1) and what the log keeps about the round.
    """
    opened = open_round(simulation, round_number, counts)
    updates = train_stations(
        simulation.model,
        params,
        opened.returned,
        simulation.data.train,
        simulation.config.train,
        simulation.streams,
        round_number,
    )
    return close_round(simulation, opened, params, updates)


def run_rounds(simulation: Simulation, log: logging.Logger) -> tuple[Params, RunLog]:
    """Play rounds 1 to T.

    Args:
        simulation: the run, not used before: its random streams move forward.
        log: the run's own log, for warnings.

    Returns:
        The final global model w(T + 1) and the record of every round.
    """
    params, book = simulation.first_params, RoundBook(simulation, log)
    for round_number in range(1, simulation.config.fl.T + 1):
        params, record = play_round(simulation, round_number, params, book.counts)
        book.add(record)
    return params, book.rounds


class NativeEngine:
    """Registry entry ``native``: one run in one process, one station after another."""

    name = "native"

    def __init__(self, root: Path) -> None:
        """Create the engine.

        Args:
            root: the repository root, which holds ``data/processed``.
        """
        self.root = root

    def run(self, config: ResolvedConfig, seed: int, out_dir: Path) -> RunSummary:
        """Run one condition for one seed and write one run folder.

        Args:
            config: the resolved run config.
            seed: the run's seed.
            out_dir: the run's final folder.

        Returns:
            The run's summary.

        Raises:
            PreparedDataError: when ``data build`` has to run first.
            RunFolderError: when ``out_dir`` already holds a run.
            NotImplementedError: when the mechanism or the floor is not built yet.
            ValueError: when a setting or a value cannot be used (the message says which).
        """
        simulation = load_simulation(config, seed, self.root)
        return run_simulation(simulation, seed, out_dir, data_manifests(self.root), run_rounds)
