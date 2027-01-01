"""An experiment with every setting decided: the user's, then those of an earlier experiment.

The plan that runs an experiment and the check that looks for its runs both start here, so they
always speak of the same runs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.catalog import find_experiment, overrides_as_meant
from ambagai.experiments.planner import Condition, Job, as_overrides, list_jobs


@dataclass(frozen=True)
class Settled:
    """An experiment whose settings are complete.

    Attributes:
        name: the experiment.
        root: the repository root.
        config: its config, in which nothing is left open.
        overrides: the ``--set`` values that lead to it.
        config_file: the user's extra YAML file, when there is one.
        from_before: the settings that an earlier experiment decided, dotted key to value.
    """

    name: str
    root: Path
    config: ResolvedConfig
    overrides: Sequence[str]
    config_file: Path | None = None
    from_before: Mapping[str, object] = field(default_factory=dict)


def settle(
    name: str, root: Path, overrides: Sequence[str], config_file: Path | None = None
) -> Settled:
    """Fill the settings that the user left open and an earlier experiment decides.

    Args:
        name: the experiment.
        root: the repository root.
        overrides: ``--set`` values of the user.
        config_file: an extra YAML file of the user.

    Returns:
        The experiment with its settings.

    Raises:
        PlanError: when the earlier experiment has not decided yet, or the user gave two values for
            one thing.
        ConfigError: when a setting is not valid.
    """
    overrides = overrides_as_meant(name, overrides, config_file)
    asked = load_config(name, config_file, overrides)
    found = find_experiment(name).settings_from_before(asked, root)
    complete = [*overrides, *as_overrides(found)]
    config = load_config(name, config_file, complete)
    return Settled(name, root, config, complete, config_file, found)


def list_settled_jobs(settled: Settled, conditions: Sequence[Condition]) -> list[Job]:
    """List the runs of some conditions of an experiment, with every one of its seeds.

    Args:
        settled: the experiment.
        conditions: what is tried.

    Returns:
        The jobs, seed by seed, each with the measures that this experiment needs from it.
    """
    experiment = find_experiment(settled.name)
    seeds = experiment.seeds(settled.config)
    jobs = list_jobs(
        settled.name, conditions, seeds, settled.root, settled.overrides, settled.config_file
    )
    return [replace(job, measures=experiment.needed_measures(job.config)) for job in jobs]
