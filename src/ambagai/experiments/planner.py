"""Turn an experiment into its list of runs (plan chapters 09, "Run unit", and 11).

An experiment is a list of conditions (settings that differ from the experiment's own YAML) times a
list of seeds. Each pair is one :class:`Job` with one run folder::

    runs/<experiment>/<condition_id>/seed_<k>/

The condition id ends in a hash of every setting, so two different conditions never share a folder.
What an experiment tries is decided in its own module (:mod:`~ambagai.experiments.tuning` and so
on) and registered in :mod:`ambagai.experiments.catalog`. This module does no training and changes
nothing on the disk.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.run_folder import run_folder_path


class PlanError(RuntimeError):
    """An experiment cannot be planned, or cannot go on. The message says why and what to do."""


@dataclass(frozen=True)
class Condition:
    """One combination of settings that an experiment tries.

    Attributes:
        label: its name for a reader, for example ``mlp 64/32, window 3, E 2, lr 0.01``.
        settings: dotted config key to value, on top of the experiment's YAML.
        used_again: another experiment whose finished runs count for this condition when all their
            settings are the same; empty when there is none.
    """

    label: str
    settings: Mapping[str, object] = field(default_factory=dict)
    used_again: str = ""


@dataclass(frozen=True)
class Job:
    """One run: one condition with one seed.

    Attributes:
        experiment: the experiment whose folder it is in. That is another one than the plan's
            for a finished run that is used again.
        condition: what is tried.
        config: the complete config of the run.
        seed: its seed.
        folder: where the finished run goes.
        measures: the fields of its ``summary.json`` that the plan's experiment needs a value for.
    """

    experiment: str
    condition: Condition
    config: ResolvedConfig
    seed: int
    folder: Path
    measures: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """The run's name for a reader."""
        return f"{self.condition.label}, seed {self.seed}"


def as_overrides(settings: Mapping[str, object]) -> list[str]:
    """Write settings the way ``--set`` takes them.

    Args:
        settings: dotted key to value, for example ``{"model.mlp.hidden": [64, 32]}``.

    Returns:
        ``key=value`` strings, for example ``["model.mlp.hidden=[64, 32]"]``.
    """
    # JSON is also valid YAML, which is how the loader reads the value back.
    return [f"{key}={json.dumps(value)}" for key, value in settings.items()]


def experiment_folder(config: ResolvedConfig, experiment: str, root: Path) -> Path:
    """Return the folder of an experiment's runs, ``<log.dir>/<experiment>``.

    Args:
        config: any config of the experiment.
        experiment: its name.
        root: the repository root, which a relative ``log.dir`` starts from.

    Returns:
        The path; nothing is created.
    """
    return root / config.log.dir / experiment


def _check_all_differ(configs: Iterable[tuple[Condition, ResolvedConfig]]) -> None:
    """Stop when two conditions come to the same settings, because their runs would share a folder.

    Args:
        configs: every condition with its config.

    Raises:
        PlanError: naming the conditions.
    """
    pairs = [(condition.label, config.config_hash()) for condition, config in configs]
    counts = Counter(value for _, value in pairs)
    twice = [label for label, value in pairs if counts[value] > 1]
    if twice:
        raise PlanError(f"these conditions have the same settings: {'; '.join(twice)}")


def _place_run(
    experiment: str, condition: Condition, config: ResolvedConfig, seed: int, runs: Path
) -> Job:
    """Decide in which experiment's folder a run is.

    The folder's name ends in the hash of every setting. A folder with the same name in another
    experiment is therefore the same run. Whether its files are whole and its data is the data of
    today is looked at later, as for every run.

    Args:
        experiment: the experiment of the plan.
        condition: what is tried.
        config: its complete config.
        seed: the seed.
        runs: the folder for all runs.

    Returns:
        The job, in the folder of ``condition.used_again`` when that experiment has finished it.
    """
    own = Job(experiment, condition, config, seed, run_folder_path(runs, experiment, config, seed))
    if not condition.used_again:
        return own
    folder = run_folder_path(runs, condition.used_again, config, seed)
    used = replace(own, experiment=condition.used_again, folder=folder)
    return used if folder.is_dir() else own


def list_jobs(
    experiment: str,
    conditions: Sequence[Condition],
    seeds: Sequence[int],
    root: Path,
    overrides: Sequence[str] = (),
    config_file: Path | None = None,
) -> list[Job]:
    """List every run of some conditions, seed by seed.

    All conditions get seed 0 first, then seed 1 and so on. A plan that is stopped half way
    therefore has some seeds of every condition instead of every seed of some.

    Args:
        experiment: the experiment's name; its YAML in ``configs/experiments/`` is the start.
        conditions: what is tried.
        seeds: the seeds of each condition.
        root: the repository root.
        overrides: ``--set`` values of the user, applied before a condition's own settings.
        config_file: an extra YAML file of the user (``--config``), applied before ``overrides``.

    Returns:
        The jobs.

    Raises:
        ConfigError: when a condition is not a valid config.
        PlanError: when two conditions have the same settings.
        RunFolderError: when the experiment's name cannot be a folder name.
    """
    configs = [
        (
            condition,
            load_config(experiment, config_file, [*overrides, *as_overrides(condition.settings)]),
        )
        for condition in conditions
    ]
    _check_all_differ(configs)
    return [
        _place_run(experiment, condition, config, seed, root / config.log.dir)
        for seed in seeds
        for condition, config in configs
    ]
