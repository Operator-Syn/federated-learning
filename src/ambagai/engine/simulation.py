"""Everything a run fixes before round 1, the same for every engine (plan chapters 02 and 09).

An engine decides only how the stations of a round are trained: in this process one after another
(:mod:`ambagai.engine.native`) or as Flower clients (:mod:`ambagai.engine.flower_adapter`). What the
run faces is prepared here once, so two engines with the same config and seed start from the same
data, availability, station times, deadline, first model and mechanism.

Stations are positions 0 to 46 in sorted station-id order in every list and array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.conditions import RunConditions, draw_conditions
from ambagai.engine.determinism import pin_determinism
from ambagai.engine.evaluate import check_every_level
from ambagai.engine.seeds import SeedStreams, derive_streams
from ambagai.logging.round_record import RunFacts
from ambagai.models.base import Classifier
from ambagai.models.build import build_model
from ambagai.models.events import log_model
from ambagai.models.params import Params, count_parameters, get_params
from ambagai.selection.base import RunContext, Selector
from ambagai.selection.build import build_selector, selection_stream
from ambagai.training.events import log_class_weights, log_prepared_data
from ambagai.training.prepared import find_prepared_data
from ambagai.training.stations import RunData, load_run_data, read_input_shape


@dataclass(frozen=True)
class Simulation:
    """Everything a run has before round 1. Nothing in it is replaced while the rounds run.

    Three parts change inside while the rounds run: the streams, the mechanism and the weights of
    ``model``. A saved point holds the first two (:mod:`ambagai.engine.run_points`).

    Attributes:
        config: the resolved config, with ``timing.model_size`` filled in.
        data: the stations' training rows and the pooled validation and test rows.
        conditions: who is online in which round, the station times and the deadline.
        streams: the seed's random streams.
        model: the network that every station trains in and that is scored. Its own weights are a
            workspace; the global model is the list of arrays passed from round to round.
        first_params: w(1), the first global model.
        selector: the mechanism, started for this run.
        selection_rng: the random stream the mechanism selects with.
    """

    config: ResolvedConfig
    data: RunData
    conditions: RunConditions
    streams: SeedStreams
    model: Classifier
    first_params: Params
    selector: Selector
    selection_rng: np.random.Generator

    @property
    def n_stations(self) -> int:
        """How many stations the run has (47 in the study)."""
        return len(self.data.station_ids)

    @property
    def facts(self) -> RunFacts:
        """What the run log checks every round against."""
        return RunFacts(
            n_stations=self.n_stations,
            n_rounds=self.config.fl.T,
            deadline=self.conditions.timing.deadline,
            sees_availability=self.selector.sees_availability,
            timeout_reachable=self.config.timing.timeout_reachable,
        )


def prepare(
    config: ResolvedConfig, data: RunData, model: Classifier, streams: SeedStreams
) -> Simulation:
    """Fix everything a run needs before round 1.

    Args:
        config: the resolved run config.
        data: the run's data, in the view the model takes.
        model: the network with its starting weights.
        streams: the seed's streams; only ``model_init`` may have been used.

    Returns:
        The simulation, ready for round 1.

    Raises:
        EvaluationError: when the validation or test rows lack a demand level.
        NotImplementedError: when the mechanism or the floor is not built yet.
        ValueError: when a setting or a count cannot be used (the message says which).
    """
    check_every_level(data.validation)
    check_every_level(data.test)
    # The upload time depends on the model's size, which is known only now (Eq 3.15).
    config = config.with_model_size(count_parameters(model))
    log_class_weights(data, config.train)
    selector = build_selector(config)
    conditions = draw_conditions(config, data.shares, data.station_ids, data.n_train, streams)
    selector.reset(
        RunContext(
            n_train=data.n_train,
            K=config.fl.K,
            T=config.fl.T,
            streams=streams,
            median_time=conditions.timing.median_time,
        )
    )
    return Simulation(
        config=config,
        data=data,
        conditions=conditions,
        streams=streams,
        model=model,
        first_params=get_params(model),
        selector=selector,
        selection_rng=selection_stream(config, streams),
    )


def load_simulation(config: ResolvedConfig, seed: int, root: Path) -> Simulation:
    """Read the prepared data and fix everything the run needs before round 1.

    Args:
        config: the resolved run config.
        seed: the run's seed.
        root: the repository root, which holds ``data/processed``.

    Returns:
        The simulation, ready for an engine to play.

    Raises:
        PreparedDataError: when ``data build`` has to run first.
        NotImplementedError: when the mechanism or the floor is not built yet.
        ValueError: when a setting or a value cannot be used (the message says which).
    """
    pin_determinism(config.engine)
    files = find_prepared_data(config, root)
    streams = derive_streams(seed)
    shape = read_input_shape(files)
    model = build_model(config.model, shape, streams.model_init)
    # Logged here and not where they are made: the stations read the data and build a model too,
    # and the log would then hold the run's own several times.
    log_prepared_data(files)
    log_model(model, config.model, shape)
    return prepare(config, load_run_data(files, model.input_kind), model, streams)
