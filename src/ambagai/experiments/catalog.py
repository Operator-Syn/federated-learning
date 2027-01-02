"""What an experiment is, and which ones exist.

Every experiment is one class in its own module and one line in :data:`EXPERIMENTS`. The runner
(:mod:`ambagai.experiments.runner`) asks it four questions: what to run first, what to run next
once that is done, what came out, and which settings follow from it. Only the first and the third
have no default answer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path

from ambagai.config.loader import given_settings, parse_override
from ambagai.config.registry import Registry
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import Condition, Job, as_overrides


@dataclass(frozen=True)
class Conclusion:
    """What an experiment found.

    Attributes:
        lines: the result in a few lines, for the screen.
        freeze: settings to fix from here on, dotted key to value. Empty when nothing follows.
        evidence: why those settings, one point per line, for ``docs/decisions.md``.
        files: the tables and other files that were written.
    """

    lines: list[str]
    freeze: Mapping[str, object] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)


@dataclass(frozen=True)
class Results:
    """An experiment whose runs are all finished.

    Attributes:
        config: the experiment's own config.
        jobs: every run.
        data_roots: the root of the prepared data each of them read, in the same order.
        folder: the experiment's results folder.
        why_trial: why its numbers are not results of the study; empty when they are.
        from_before: the settings that an earlier experiment decided, dotted key to value. They are
            in the config of every job and not in ``config``, which is what the user asked for.
    """

    config: ResolvedConfig
    jobs: Sequence[Job]
    data_roots: Sequence[Path]
    folder: Path
    why_trial: Sequence[str] = ()
    from_before: Mapping[str, object] = field(default_factory=dict)

    @property
    def tables(self) -> Path:
        """The folder for its tables (plan chapter 12)."""
        return self.folder / "tables"

    @property
    def shared_folder(self) -> Path:
        """The folder of all experiments' results, with the files that several of them read."""
        # A trial has a folder of its own inside the experiment's.
        return self.folder.parents[1] if self.why_trial else self.folder.parent


class Experiment(ABC):
    """What the runner asks of every experiment."""

    # What a frozen choice is called in ``docs/decisions.md``.
    decision_title: str = ""
    # The file in the results folder that later experiments read, when it writes one.
    hands_on: str = ""
    # What stays open in the study for as long as it is not complete.
    leaves_open: str = ""
    # Settings that are only another name here for what ``as_meant`` answers.
    other_names: tuple[str, ...] = ()

    def seeds(self, config: ResolvedConfig) -> list[int]:
        """Return the seeds each condition runs with.

        Args:
            config: the experiment's own config.

        Returns:
            ``exp.seeds``, unless the experiment has seeds of its own.
        """
        return config.exp.seeds

    def as_meant(self, given: Mapping[str, object]) -> Mapping[str, object]:
        """Say where else a setting that the user gave has to be written to have its effect.

        Args:
            given: what the user gave, nested as in a config, without the defaults.

        Returns:
            Dotted key to value, added to the user's settings.

        Raises:
            PlanError: when the user gave two values for one thing.
        """
        return {}

    def settings_from_before(self, config: ResolvedConfig, root: Path) -> Mapping[str, object]:
        """Give the settings that an earlier experiment decided and the user left open.

        Args:
            config: the user's config.
            root: the repository root.

        Returns:
            Dotted key to value, laid over the user's settings before anything is planned.

        Raises:
            PlanError: when the earlier experiment is not finished.
        """
        return {}

    def why_trial(self, config: ResolvedConfig) -> list[str]:
        """Say why the numbers are no results of the study although no planned run is missing.

        Args:
            config: the user's config.

        Returns:
            One reason each, beside the settings that differ from the experiment's own.
        """
        return []

    def trial_name(self, config: ResolvedConfig) -> str:
        """Name the folder of a trial, for an experiment whose trials stand beside each other.

        Args:
            config: the experiment's config with every setting decided.

        Returns:
            A folder name inside ``trial``, or nothing when one folder is enough.
        """
        return ""

    def needed_measures(self, config: ResolvedConfig) -> tuple[str, ...]:
        """Name the measures that a run must have before its numbers can be used.

        A run from an older version can lack one that was added later. It then counts as damaged,
        so it is done again and no table stops halfway at it.

        Args:
            config: the config of one run.

        Returns:
            Fields of ``summary.json``.
        """
        return ()

    @abstractmethod
    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List what to run first.

        Args:
            config: the experiment's own config.

        Returns:
            The conditions.
        """

    def all_conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List everything that is planned, for a look at the plan before it starts.

        Args:
            config: the experiment's own config.

        Returns:
            What :meth:`conditions` gives, unless the experiment runs in stages that are known
            beforehand.
        """
        return self.conditions(config)

    def check_data(self, data_roots: Sequence[Path]) -> None:
        """Look at the prepared data before anything runs.

        Args:
            data_roots: the root of every data variant the experiment reads.

        Raises:
            PlanError: when the variants cannot be compared with each other.
        """
        return

    def follow_up(self, config: ResolvedConfig, jobs: Sequence[Job]) -> list[Condition]:
        """List what to run next, now that everything so far is finished.

        Args:
            config: the experiment's own config.
            jobs: every run so far, all finished.

        Returns:
            More conditions, or none when the experiment is over.
        """
        return []

    @abstractmethod
    def conclude(self, results: Results) -> Conclusion:
        """Write the experiment's tables and say what came out.

        Args:
            results: the finished experiment.

        Returns:
            The conclusion.
        """


EXPERIMENTS = Registry("experiment", "`ambagai exp`")
EXPERIMENTS.register("tuning", "ambagai.experiments.tuning:Tuning")
EXPERIMENTS.register("pilot", "ambagai.experiments.pilot:RoundsPilot")
EXPERIMENTS.register("exp1", "ambagai.experiments.exp1:Experiment1")
EXPERIMENTS.register("exp2", "ambagai.experiments.exp2.run:Experiment2")
EXPERIMENTS.register("exp3", "ambagai.experiments.exp3:Experiment3")
# Experiment 3 once more for every key of ``sensitivity.variants``.
_SENSITIVITY = "ambagai.experiments.sensitivity"
EXPERIMENTS.register("sensitivity_surge13", f"{_SENSITIVITY}:SURGE13")
EXPERIMENTS.register("sensitivity_surge20", f"{_SENSITIVITY}:SURGE20")
EXPERIMENTS.register("sensitivity_random_tiers", f"{_SENSITIVITY}:RANDOM_TIERS")
EXPERIMENTS.register("sensitivity_deadline_short", f"{_SENSITIVITY}:DEADLINE_SHORT")
EXPERIMENTS.register("sensitivity_deadline_long", f"{_SENSITIVITY}:DEADLINE_LONG")
EXPERIMENTS.register("sensitivity_round_noise_low", f"{_SENSITIVITY}:ROUND_NOISE_LOW")
EXPERIMENTS.register("sensitivity_round_noise_high", f"{_SENSITIVITY}:ROUND_NOISE_HIGH")


def find_experiment(name: str) -> Experiment:
    """Return an experiment by its name.

    Args:
        name: the name, also of its YAML in ``configs/experiments/``.

    Returns:
        The experiment.

    Raises:
        UnknownOptionError: when no such experiment is registered.
    """
    return EXPERIMENTS.get_entry(name).resolve()()


def overrides_as_meant(
    name: str, overrides: Sequence[str], config: str | PathLike[str] | None = None
) -> list[str]:
    """Add to the user's settings what they mean in an experiment.

    Args:
        name: the experiment.
        overrides: ``--set`` values of the user.
        config: the user's config file.

    Returns:
        The ``--set`` values, without those that are only another name for the added ones. Asking
        twice changes nothing more.

    Raises:
        PlanError: when the user gave two values for one thing.
        ConfigError: when a setting does not exist.
    """
    experiment = find_experiment(name)
    meant = experiment.as_meant(given_settings(config, overrides))
    # Left in, they and all that follows from them would be named as further reasons for a trial.
    kept = [text for text in overrides if parse_override(text)[0] not in experiment.other_names]
    return [*kept, *as_overrides(meant)]
