"""The Flower engine, the default one (Ch3 3.4.8, plan chapter 09, T-ENG-06).

It plays the same simulation as the native engine and trains the stations as Flower clients in
several worker processes. Data, availability, station times, selection, averaging, scores and the
run folder come from the modules all engines share, so with one config and seed both engines give
the same rounds and the same final model.

The Flower parts are in :mod:`ambagai.engine.flower`, the only package that imports ``flwr``.
"""

from __future__ import annotations

import logging
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.flower.runtime import simulate
from ambagai.engine.flower.station import StationJob, TrainStation, build_client_app
from ambagai.engine.flower.strategy import play_rounds
from ambagai.engine.run import run_simulation
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.logging.provenance import data_manifests
from ambagai.logging.runlog import RunLog
from ambagai.logging.summary import RunSummary
from ambagai.models.params import Params
from ambagai.training.local import local_train
from ambagai.training.prepared import find_prepared_data
from ambagai.training.sgd import training_device


class FlowerEngine:
    """Registry entry ``flower``: one run with Flower clients in several worker processes."""

    name = "flower"

    def __init__(self, root: Path, train: TrainStation = local_train) -> None:
        """Create the engine.

        Args:
            root: the repository root, which holds ``data/processed``.
            train: how a station trains; tests pass a function that fails on purpose.

        Raises:
            NotImplementedError: when Ray is not installed. Flower would end the whole program.
        """
        if find_spec("ray") is None:
            raise NotImplementedError(
                "Flower simulates the stations with the package ray, which is not installed; run "
                "`uv sync --locked`. Ray has no build for Windows with Python 3.13"
            )
        self.root = root
        self._train = train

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
            StationFailedError: when the stations cannot be reached or their program is broken. A
                station whose training fails does not stop the run (plan chapter 09).
            ValueError: when a setting or a value cannot be used (the message says which).
        """
        # A missing GPU is said here in one line, not later by every worker.
        training_device(config.train)
        simulation = load_simulation(config, seed, self.root)
        files = find_prepared_data(config, self.root)

        def play(simulation: Simulation, log: logging.Logger) -> tuple[Params, RunLog]:
            """Play the rounds with Flower."""
            with TemporaryDirectory(prefix="attempts-", ignore_cleanup_errors=True) as folder:
                job = StationJob(files, config.canonical_json(), seed, Path(folder))
                return simulate(
                    config,
                    build_client_app(job, self._train),
                    simulation.n_stations,
                    lambda grid: play_rounds(grid, simulation, log),
                    job.attempts,
                )

        return run_simulation(simulation, seed, out_dir, data_manifests(self.root), play)
