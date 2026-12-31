"""Check that runs which are compared with each other met the same conditions (Ch3 3.4.2, 3.5.5).

Under one seed, every run of an experiment starts from the same model and meets the same stations,
speeds and outages, whatever mechanism selects. Only then is the difference between two runs due to
the mechanism. The seeds make sure of that when a run starts, and here it is read again from what
the finished runs left behind.

Which runs share something follows from their settings, for every experiment alike:

- runs that differ only in the selection and in K were online at the same times;
- runs that may also differ in the scenario have the same station times, the same first model and
  the same tiers;
- the tiers come from the stations' records, so they are the same under every seed too, unless
  ``tiers.assignment`` draws them.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from ambagai.config.changes import flat_settings
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.planner import Job, PlanError
from ambagai.logging.events import log_event
from ambagai.logging.shared_conditions import (
    availability_code,
    first_model_hash,
    tiers_code,
    timing_code,
)

_LOG = logging.getLogger(__name__)

# The settings in which two compared runs may differ: which mechanism selects and how many stations.
_SELECTION = ("selection.", "fl.K")
_SCENARIO = "availability."
# So many cases or runs are written out in a message; the log has all of them.
_NAMED = 3


@dataclass(frozen=True)
class SharedPart:
    """One thing that compared runs must have in common.

    Attributes:
        name: what it is, in the plural.
        read: gives its code from a run folder; None when the run does not say.
        may_differ: how the keys start of the settings that have no influence on it.
        drawn: whether the seed decides it, for a run with these settings. What no seed decides is
            the same under all of them.
    """

    name: str
    read: Callable[[Path], str | None]
    may_differ: tuple[str, ...]
    drawn: Callable[[ResolvedConfig], bool] = lambda config: True


SHARED_PARTS = (
    SharedPart("times at which stations were online", availability_code, _SELECTION),
    SharedPart("station times", timing_code, (*_SELECTION, _SCENARIO)),
    SharedPart("first models", first_model_hash, (*_SELECTION, _SCENARIO)),
    SharedPart(
        "station tiers",
        tiers_code,
        (*_SELECTION, _SCENARIO),
        drawn=lambda config: config.tiers.assignment == "random",
    ),
)


@dataclass(frozen=True)
class Mismatch:
    """Runs that should share something and do not.

    Attributes:
        part: what differs.
        seed: their seed; None when it should be the same under every seed.
        names: the runs with each value, by its code; the value of most runs first.
    """

    part: str
    seed: int | None
    names: dict[str, list[str]]

    @property
    def text(self) -> str:
        """Say what differs, and in which runs."""
        most, *others = self.names.values()
        # A label can hold a comma itself, as in "S2, baseline".
        odd = "; ".join(name for names in others for name in names)
        usual = "; ".join(most) if len(most) <= _NAMED else f"the other {len(most)} runs"
        where = "" if self.seed is None else f"seed {self.seed}: "
        return f"{where}other {self.part} in {odd} than in {usual}"


@dataclass(frozen=True)
class PairingResult:
    """What a comparison of some runs found.

    Attributes:
        n_compared: how many runs had another one to be compared with.
        mismatches: everything that should be the same and is not.
    """

    n_compared: int
    mismatches: list[Mismatch]


# ----------------------------------------------------------------------------- who belongs together
def _what_is_fixed(config: ResolvedConfig, may_differ: tuple[str, ...]) -> str:
    """Write the settings that two runs must have in common, as one text to compare."""
    # The settings behind the config hash, so what changes no result makes no difference here.
    settings = flat_settings(json.loads(config.canonical_json()))
    fixed = {key: value for key, value in settings.items() if not key.startswith(may_differ)}
    return json.dumps(fixed, sort_keys=True)


def _group(jobs: Sequence[Job], part: SharedPart) -> list[list[Job]]:
    """Put the runs together that must share one thing.

    Args:
        jobs: the runs.
        part: the thing.

    Returns:
        The groups with more than one run.
    """
    # The seeds of a condition share one config object, so each is written out once.
    texts = {id(job.config): _what_is_fixed(job.config, part.may_differ) for job in jobs}
    groups: dict[tuple[int | None, str], list[Job]] = {}
    for job in jobs:
        seed = job.seed if part.drawn(job.config) else None
        groups.setdefault((seed, texts[id(job.config)]), []).append(job)
    return [group for group in groups.values() if len(group) > 1]


# ----------------------------------------------------------------------------------- the comparison
def _compare(group: Sequence[Job], part: SharedPart) -> Mismatch | None:
    """Compare one thing in runs that must share it.

    Args:
        group: the runs, all with one seed when the seed decides this thing.
        part: the thing.

    Returns:
        What differs, or None.
    """
    drawn = part.drawn(group[0].config)
    names: dict[str, list[str]] = {}
    for job in group:
        code = part.read(job.folder)
        if code is not None:
            names.setdefault(code, []).append(job.condition.label if drawn else job.name)
    if len(names) < 2:
        return None
    by_size = sorted(names.items(), key=lambda entry: -len(entry[1]))
    return Mismatch(part.name, group[0].seed if drawn else None, dict(by_size))


def compare_paired_runs(jobs: Sequence[Job]) -> PairingResult:
    """Look in finished runs for conditions that should be the same and are not.

    Args:
        jobs: finished runs of one experiment, with those of another one that count for it.

    Returns:
        What was compared and what differs.
    """
    groups = [(part, group) for part in SHARED_PARTS for group in _group(jobs, part)]
    found = [_compare(group, part) for part, group in groups]
    compared = {job.folder for _, group in groups for job in group}
    result = PairingResult(len(compared), [one for one in found if one is not None])
    _log(result)
    return result


def _log(result: PairingResult) -> None:
    """Log what was compared, as a warning when something differs."""
    parts = [part.name for part in SHARED_PARTS]
    differ = [one.text for one in result.mismatches]
    log_event(
        _LOG,
        "paired_runs_compared",
        f"compared the {', '.join(parts)} of {result.n_compared} runs: "
        + ("; ".join(differ) if differ else "the same wherever they have to be"),
        level=logging.WARNING if differ else logging.INFO,
        compared=result.n_compared,
        parts=parts,
        mismatches=[
            {"part": one.part, "seed": one.seed, "runs": one.names} for one in result.mismatches
        ],
    )


def name_some(texts: Iterable[str]) -> str:
    """Write the first few of several texts, and say when there are more."""
    every = list(texts)
    return "; ".join(every[:_NAMED]) + (" ..." if len(every) > _NAMED else "")


def require_paired(jobs: Sequence[Job]) -> None:
    """Stop before anything is concluded from runs that did not meet the same conditions.

    Args:
        jobs: every finished run of an experiment.

    Raises:
        PlanError: naming what differs.
    """
    mismatches = compare_paired_runs(jobs).mismatches
    if mismatches:
        raise PlanError(
            "runs that are compared with each other did not meet the same conditions: "
            f"{name_some(one.text for one in mismatches)}. Nothing is concluded from them; send "
            "the log"
        )
