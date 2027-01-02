"""Let nothing be analysed before the completeness check has looked at the runs (Ch3 3.5.5).

``ambagai results report`` gets its runs from here. The check decides in two steps:

- runs that are damaged, or that did not meet the same conditions, stop the report. No table made
  from them would mean anything;
- anything else the check finds, such as missing runs, makes the report a trial: it goes into the
  trial's folder with the reason in every file. So a look at the runs so far stays possible, and
  no result exists without a check that passed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from ambagai.experiments.completeness import Completeness, check_completeness
from ambagai.experiments.completeness_events import log_completeness
from ambagai.experiments.completeness_text import why_not_passed
from ambagai.experiments.pairing import name_some
from ambagai.experiments.run_state import RunState
from ambagai.reporting.catalog import ReportInput, read_input


class UncheckedRunsError(ValueError):
    """The runs cannot be analysed at all. The message names them and what to do."""


def require_sound(result: Completeness) -> None:
    """Stop when some runs are damaged or cannot be compared.

    Args:
        result: what the completeness check found.

    Raises:
        UncheckedRunsError: naming the runs.
    """
    damaged = [
        f"{one.job.name} is damaged, {one.verdict.reason}"
        for one in result.not_usable
        if one.verdict.state is RunState.damaged
    ]
    broken = [
        *damaged,
        *(one.text for one in result.pairing.mismatches),
        *result.extra.unusable.values(),
    ]
    if broken:
        raise UncheckedRunsError(
            f"nothing is analysed, because the completeness check found: {name_some(broken)}. "
            f"`ambagai results check {result.settled.name}` with the same settings says what to do"
        )


def input_of(
    result: Completeness, config: Path | None = None, overrides: Sequence[str] = ()
) -> ReportInput:
    """Find everything a report needs, for runs that the completeness check has looked at.

    Args:
        result: what the check found.
        config: an extra YAML file that was used for the runs.
        overrides: the ``--set`` values that were used for the runs.

    Returns:
        The input, with the reason why its numbers are no results when the check did not pass.

    Raises:
        UncheckedRunsError: when the runs cannot be analysed at all.
        FinishedRunError: when a finished run is damaged.
    """
    require_sound(result)
    data = read_input(result.settled.name, result.settled.root, config, overrides)
    return replace(data, not_passed=why_not_passed(result))


def read_checked_input(
    experiment: str, root: Path, config: Path | None = None, overrides: Sequence[str] = ()
) -> ReportInput:
    """Check an experiment's runs, then find everything its report needs.

    Args:
        experiment: the experiment's name.
        root: the repository root.
        config: an extra YAML file that was used for the runs.
        overrides: the ``--set`` values that were used for the runs.

    Returns:
        The input, with the reason why its numbers are no results when the check did not pass.

    Raises:
        UncheckedRunsError: when the runs cannot be analysed at all.
        PlanError: when an earlier experiment has not decided a setting yet.
        FinishedRunError: when a finished run is damaged.
    """
    result = check_completeness(experiment, root, overrides, config)
    log_completeness(result)
    return input_of(result, config, overrides)
