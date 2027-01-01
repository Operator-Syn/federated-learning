"""Is an experiment complete, and are its runs fit to be compared? (Ch3 3.5.5; T-LOG-03)

"Experimental results will be examined for completeness and consistency before statistical
analysis." The check asks four things:

1. Is every planned run there, whole and usable? The runs come from the plan itself, and each folder
   is judged by the same function that decides whether a run is done again.
2. Do further runs follow from the finished ones, as in Experiment 2 past the edge of its grid?
3. Did the runs that are compared with each other meet the same conditions?
4. Does something lie in the folder that no plan asked for?

It trains nothing and changes no file. ``ambagai results check``, ``collect`` and ``report`` all
use this one answer.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.data_variants import data_roots
from ambagai.experiments.pairing import PairingResult, compare_paired_runs
from ambagai.experiments.planner import Condition, Job, PlanError, experiment_folder
from ambagai.experiments.run_state import (
    Checked,
    RunState,
    RunVerdict,
    inspect_jobs,
    read_provenance,
)
from ambagai.experiments.runner import why_trial
from ambagai.experiments.settled import Settled, list_settled_jobs, settle
from ambagai.logging.finished_run import (
    FinishedRunError,
    open_in_place,
    run_folders,
    unfinished_runs,
)
from ambagai.logging.provenance import ProvenanceError, data_manifests, manifest_hashes

Hashes = Mapping[str, str]


@dataclass(frozen=True)
class ExtraRuns:
    """What lies in an experiment's folder and is not part of the plan.

    Attributes:
        left_out: finished runs with other settings or seeds. No report uses them.
        unfinished: such runs that were stopped or are still going.
        unusable: folders that no report can read past, with the reason.
    """

    left_out: list[str] = field(default_factory=list)
    unfinished: list[str] = field(default_factory=list)
    unusable: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Completeness:
    """What the check found.

    Attributes:
        settled: the experiment with its settings.
        checked: every planned run with the state of its folder.
        pairing: what the comparison of the finished runs showed.
        extra: what lies in the folder beside the plan.
        open_end: why it is not known yet whether more runs follow; empty when it is known.
        without_data: whether the prepared data is not on this computer in the form the runs need,
            so the runs could only be compared with each other.
        why_small: the settings that make this a small version and not the full set; empty for the
            full set.
    """

    settled: Settled
    checked: list[Checked]
    pairing: PairingResult
    extra: ExtraRuns
    open_end: str
    without_data: bool
    why_small: list[str]

    @property
    def finished(self) -> list[Job]:
        """The planned runs that can be used."""
        return [one.job for one in self.checked if one.verdict.state is RunState.finished]

    @property
    def not_usable(self) -> list[Checked]:
        """The planned runs that are missing or cannot be used as they are."""
        return [one for one in self.checked if one.verdict.state is not RunState.finished]

    @property
    def counts(self) -> dict[RunState, int]:
        """How many planned runs are in each state."""
        return dict(Counter(one.verdict.state for one in self.checked))

    @property
    def passed(self) -> bool:
        """Whether every planned run is there and all of them may be compared."""
        return not (
            self.not_usable or self.open_end or self.pairing.mismatches or self.extra.unusable
        )


# ------------------------------------------------------------------------------- the planned runs
def _data_of_most(jobs: Sequence[Job]) -> Hashes:
    """Return which prepared data most of some runs read, for a computer without that data."""
    read: list[Hashes] = []
    for job in jobs:
        try:
            read.append(read_provenance(job.folder)["data_manifests"])
        # A missing or damaged run says nothing here; its own look names it.
        except (OSError, ValueError, KeyError):
            continue
    if not read:
        return {}
    texts = [tuple(sorted(hashes.items())) for hashes in read]
    return dict(Counter(texts).most_common(1)[0][0])


def _expected_data(jobs: Sequence[Job], roots: Sequence[Path]) -> tuple[dict[Path, Hashes], bool]:
    """Say which prepared data the runs should have read.

    Args:
        jobs: the runs.
        roots: the root of the prepared data of each.

    Returns:
        The hashes for every root, and whether one of them had to be taken from the runs because
        the data is not here.
    """
    hashes: dict[Path, Hashes] = {}
    without = False
    for root in dict.fromkeys(roots):
        try:
            hashes[root] = manifest_hashes(data_manifests(root))
        except ProvenanceError:
            own = [job for job, place in zip(jobs, roots, strict=True) if place == root]
            hashes[root], without = _data_of_most(own), True
    return hashes, without


def _with_reason(one: Checked, unfinished: Sequence[str]) -> Checked:
    """Say of a missing run when it was started already."""
    name = f"{one.job.folder.parent.name}/{one.job.folder.name}"
    if one.verdict.state is not RunState.missing or name not in unfinished:
        return one
    started = RunVerdict(RunState.missing, "it was stopped or is still going")
    return Checked(one.job, one.data_root, started)


def _look_at(settled: Settled, conditions: Sequence[Condition]) -> tuple[list[Checked], bool]:
    """Look at every run of some conditions.

    Args:
        settled: the experiment.
        conditions: the conditions.

    Returns:
        Each run with the state of its folder, and whether the prepared data is not here.
    """
    jobs = list_settled_jobs(settled, conditions)
    roots = data_roots(jobs, settled.root)
    hashes, without_data = _expected_data(jobs, roots)
    folder = experiment_folder(settled.config, settled.name, settled.root)
    started = unfinished_runs(folder)
    return [_with_reason(one, started) for one in inspect_jobs(jobs, roots, hashes)], without_data


def _planned_runs(settled: Settled) -> tuple[list[Checked], str, bool]:
    """Look at every planned run, and at those that follow from what the finished ones show.

    Args:
        settled: the experiment.

    Returns:
        The runs, why it is not known whether more follow (or nothing), and whether the prepared
        data is not here.
    """
    experiment = find_experiment(settled.name)
    conditions = experiment.all_conditions(settled.config)
    checked: list[Checked] = []
    without_data = False
    while conditions:
        more, lacks_data = _look_at(settled, conditions)
        checked, without_data = [*checked, *more], without_data or lacks_data
        if any(one.verdict.state is not RunState.finished for one in checked):
            # What follows is decided by all of them, so it is asked only when they are finished.
            break
        try:
            conditions = experiment.follow_up(settled.config, [one.job for one in checked])
        except PlanError as error:
            return checked, str(error), without_data
    return checked, "", without_data


# --------------------------------------------------------------------------------- beside the plan
def _extra_runs(settled: Settled, jobs: Sequence[Job]) -> ExtraRuns:
    """Look for runs in the experiment's folder that the plan does not have.

    Args:
        settled: the experiment.
        jobs: the planned runs.

    Returns:
        What was found.
    """
    folder = experiment_folder(settled.config, settled.name, settled.root)
    planned = {f"{job.folder.parent.name}/{job.folder.name}" for job in jobs}
    own = {job.folder for job in jobs}
    extra = ExtraRuns(unfinished=[name for name in unfinished_runs(folder) if name not in planned])
    for place in run_folders(folder):
        if place in own:
            continue
        name = f"{place.parent.name}/{place.name}"
        try:
            open_in_place(place)
        except FinishedRunError as error:
            extra.unusable[name] = str(error).replace(str(settled.root), "").lstrip("/")
        else:
            extra.left_out.append(name)
    return extra


# -------------------------------------------------------------------------------- the whole check
def check_completeness(
    name: str, root: Path, overrides: Sequence[str] = (), config_file: Path | None = None
) -> Completeness:
    """Check an experiment's runs.

    Args:
        name: the experiment.
        root: the repository root.
        overrides: the ``--set`` values that were used for the runs.
        config_file: an extra YAML file that was used for the runs.

    Returns:
        What was found.

    Raises:
        PlanError: when the plan itself cannot be made, for example because Experiment 2 has not
            chosen what Experiment 3 compares.
        ConfigError: when a setting is not valid.
    """
    settled = settle(name, root, overrides, config_file)
    checked, open_end, without_data = _planned_runs(settled)
    jobs = [one.job for one in checked]
    finished = [one.job for one in checked if one.verdict.state is RunState.finished]
    return Completeness(
        settled=settled,
        checked=checked,
        pairing=compare_paired_runs(finished),
        extra=_extra_runs(settled, jobs),
        open_end=open_end,
        without_data=without_data,
        why_small=why_trial(name, overrides, config_file),
    )
