"""The one case in which federated and centralized training must give the same model.

In general the two differ for good reasons: stations take several steps before they are averaged,
and each weighs the demand levels by its own records. A mistake in the simulator could hide behind
those reasons. Take them away and nothing may differ:

* every station takes **one** step over **all** of its records;
* no class weights.

The step of station s then follows the mean loss of its n(s) rows. Averaged with the weights
n(s) / N, the steps add up to one step over the mean loss of all N rows, which is what the pooled
model does::

    sum over s of  n(s) / N  x  (losses of s added up) / n(s)  =  (all losses added up) / N

With two stations of 3 and 1 rows and summed losses 6 and 4: 3/4 x 6/3 + 1/4 x 4/1 = 1.5 + 1 = 2.5,
and (6 + 4) / 4 = 2.5. This holds round after round, so after every round both models are the same,
up to rounding. It covers the selection of all stations, the local steps, the weights of the average
and the order of the stations.

The case is also played with averages that are wrong on purpose (:data:`WRONG_COUNTS`). A comparison
that accepted one of them would prove nothing about the right one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.native import run_rounds
from ambagai.engine.simulation import Simulation, load_simulation
from ambagai.models.params import Params, distance, get_params, set_params
from ambagai.selection.base import RunContext
from ambagai.selection.build import build_selector
from ambagai.training.examples import pool_examples
from ambagai.training.sgd import sgd_epochs

Counts = NDArray[np.int64]

ROUNDS = 20
# How far apart the models may be, as a part of how far they moved. Single precision keeps about
# seven digits, and the errors of thousands of rows and 20 steps add up.
TOLERANCE = 1e-4


@dataclass(frozen=True)
class ExactCase:
    """The outcome.

    Attributes:
        rounds: rounds played.
        moved: distance between the first and the last pooled model.
        apart: distance between the last federated and the last pooled model.
    """

    rounds: int
    moved: float
    apart: float

    @property
    def share(self) -> float:
        """How far the models are apart, as a part of how far they moved."""
        return self.apart / self.moved

    @property
    def passed(self) -> bool:
        """Whether the two models are the same up to rounding. NaN does not pass."""
        return self.moved > 0 and self.share <= TOLERANCE


def _config_for(config: ResolvedConfig) -> ResolvedConfig:
    """Return the check's config with few rounds, one local pass and no class weights."""
    data = config.model_dump()
    data["fl"]["T"] = ROUNDS
    data["selection"]["f3ast"]["beta"] = None  # derived from T, so it is worked out again
    data["train"] |= {"local_epochs": 1, "class_weights": "none", "loss_reduction": "rows"}
    data["model"]["dropout"] = 0.0
    return ResolvedConfig.model_validate(data)


def _whole_batches(simulation: Simulation) -> Simulation:
    """Let every station take one step over all of its rows.

    The config allows batches of 16 only, because the study fixes them. This changes the prepared
    simulation of this one test and no config that a run can be started with.

    Args:
        simulation: the prepared run.

    Returns:
        The same run with a batch size no station reaches.
    """
    rows = int(simulation.data.n_train.sum())
    train = simulation.config.train.model_copy(update={"batch_size": rows})
    config = simulation.config.model_copy(update={"train": train})
    return replace(simulation, config=config)


def _largest_counts_double(n_train: Counts) -> Counts:
    """Let the station with the most rows count as if it had twice as many."""
    counts = n_train.copy()
    counts[counts.argmax()] *= 2
    return counts


def _largest_left_out(n_train: Counts) -> Counts:
    """Let the station with the most rows count for nothing."""
    counts = n_train.copy()
    counts[counts.argmax()] = 0
    return counts


def _all_the_same(n_train: Counts) -> Counts:
    """Let every station count the same, whatever its rows."""
    return np.ones_like(n_train)


# Row counts that give a wrong average when the mechanism takes them for n(s).
WRONG_COUNTS: dict[str, Callable[[Counts], Counts]] = {
    "the largest station counts double": _largest_counts_double,
    "the largest station is left out": _largest_left_out,
    "every station counts the same": _all_the_same,
}


def _weigh_by(simulation: Simulation, counts: Counts) -> Simulation:
    """Let the mechanism average with other row counts than the stations have.

    Args:
        simulation: the prepared run.
        counts: one per station.

    Returns:
        The same run with a mechanism that was given these counts.
    """
    config = simulation.config
    selector = build_selector(config)
    median_time = simulation.conditions.timing.median_time
    selector.reset(RunContext(counts, config.fl.K, config.fl.T, simulation.streams, median_time))
    return replace(simulation, selector=selector)


def _train_pooled(simulation: Simulation) -> Params:
    """Take the same number of steps over all rows together, from the same first model."""
    pooled = pool_examples("pooled training records", simulation.data.train)
    set_params(simulation.model, simulation.first_params)
    steps = sgd_epochs(
        simulation.model,
        pooled,
        simulation.config.train,
        ROUNDS,
        simulation.streams.local(simulation.n_stations, 0),
    )
    for _ in steps:
        pass
    return get_params(simulation.model)


def _play(simulation: Simulation, pooled: Params) -> ExactCase:
    """Play the rounds with the simulator's own code and compare the end with the pooled model."""
    federated, _ = run_rounds(simulation)
    return ExactCase(
        rounds=ROUNDS,
        moved=distance(pooled, simulation.first_params),
        apart=distance(federated, pooled),
    )


def run_exact_case(
    config: ResolvedConfig, seed: int, root: Path
) -> tuple[ExactCase, dict[str, ExactCase]]:
    """Play the case as the simulator is, and once more for every wrong average.

    Args:
        config: the check's config, with every station selected under S0.
        seed: the seed of the first model.
        root: the root of the prepared data.

    Returns:
        How far the two models are apart, and the same per wrong average. A mistake that is none
        with these stations is left out: equal weights are right for equal stations.

    Raises:
        PreparedDataError: when ``data build`` has to run first.
    """
    simulation = _whole_batches(load_simulation(_config_for(config), seed, root))
    n_train = simulation.data.n_train
    pooled = _train_pooled(simulation)
    wrong = {mistake: counts(n_train) for mistake, counts in WRONG_COUNTS.items()}
    return _play(simulation, pooled), {
        mistake: _play(_weigh_by(simulation, counts), pooled)
        for mistake, counts in wrong.items()
        if not np.array_equal(counts * n_train.sum(), n_train * counts.sum())
    }
