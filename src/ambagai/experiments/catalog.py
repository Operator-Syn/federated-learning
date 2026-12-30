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
from pathlib import Path

from ambagai.config.registry import Registry
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import Condition, Job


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
    """

    config: ResolvedConfig
    jobs: Sequence[Job]
    data_roots: Sequence[Path]
    folder: Path
    why_trial: Sequence[str] = ()

    @property
    def tables(self) -> Path:
        """The folder for its tables (plan chapter 12)."""
        return self.folder / "tables"


class Experiment(ABC):
    """What the runner asks of every experiment."""

    # What a frozen choice is called in ``docs/decisions.md``.
    decision_title: str = ""

    def seeds(self, config: ResolvedConfig) -> list[int]:
        """Return the seeds each condition runs with.

        Args:
            config: the experiment's own config.

        Returns:
            ``exp.seeds``, unless the experiment has seeds of its own.
        """
        return config.exp.seeds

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
