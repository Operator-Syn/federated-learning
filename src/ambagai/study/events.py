"""What the log tells about the study as a whole: each experiment, each file and each doubt."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ambagai.logging.events import log_event

if TYPE_CHECKING:
    from ambagai.study.compare import FileCheck
    from ambagai.study.origin_check import Origin
    from ambagai.study.remake import Remade
    from ambagai.study.robustness import RobustnessMade
    from ambagai.study.verify import Verified

_LOG = logging.getLogger(__name__)


def log_remade(one: Remade) -> None:
    """Log what became of one experiment when its results were made again.

    Args:
        one: the experiment.
    """
    log_event(
        _LOG,
        "experiment_remade",
        f"{one.name}: {one.state.value}, {len(one.files)} files written"
        + (f"; {one.why}" if one.why else ""),
        level=logging.INFO if one.is_whole else logging.WARNING,
        experiment=one.name,
        state=one.state.value,
        runs=len(one.result.finished) if one.result else 0,
        files=[path.name for path in one.files],
        why=one.why,
        leaves_open=one.leaves_open,
    )


def log_robustness_made(made: RobustnessMade) -> None:
    """Log which columns of the robustness tables have numbers, and why the others have none.

    Args:
        made: what became of the tables.
    """
    missing = {one.name: one.why_open for one in made.open}
    log_event(
        _LOG,
        "robustness_made",
        f"robustness tables: {len(made.sets) - len(missing)} of {len(made.sets)} sets of runs have "
        f"numbers, {len(made.files)} files written"
        + "".join(f"; {name}: {why}" for name, why in missing.items()),
        level=logging.WARNING if missing else logging.INFO,
        runs={name: len(jobs) for name, jobs in made.jobs.items()},
        without_numbers=missing,
        files=[path.name for path in made.files],
    )


def _log_checks(name: str, text: str, checks: Sequence[FileCheck]) -> None:
    """Log some files that were compared: one event for all that fit, one for each that does not.

    Args:
        name: the event.
        text: what was compared, for the reader.
        checks: the files.
    """
    fine = [check for check in checks if not check.differences]
    log_event(
        _LOG,
        name,
        f"{text}: {len(fine)} of {len(checks)} files have the same values "
        f"({sum(check.values for check in checks)} compared)",
        level=logging.INFO if len(fine) == len(checks) else logging.WARNING,
        values={check.file: check.values for check in checks},
    )
    for check in checks:
        if check.differences:
            log_event(
                _LOG,
                "results_differ",
                f"{check.file} differs from the runs at {len(check.differences)} places",
                level=logging.WARNING,
                file=check.file,
                differences=[one.text for one in check.differences],
            )


def _log_origin(origin: Origin) -> None:
    """Log where the runs come from, with every doubt and every remark."""
    log_event(
        _LOG,
        "runs_origin_checked",
        f"{origin.runs} runs: "
        + (
            "a clean checkout and the frozen settings"
            if origin.is_clean
            else "; ".join(origin.doubts)
        ),
        level=logging.INFO if origin.is_clean else logging.WARNING,
        commits=origin.versions.runs,
        changed_code=origin.versions.changed,
        frozen_settings=origin.frozen,
        doubts=origin.doubts,
        remarks=origin.remarks,
    )


def log_verified(found: Verified) -> None:
    """Log everything that the check of the results found.

    Args:
        found: what it found.
    """
    _log_checks("results_compared", "made again from the runs", found.files)
    _log_checks("numbers_counted_again", "averaged straight from the run folders", found.counted)
    _log_origin(found.origin)
    log_event(
        _LOG,
        "results_verified",
        "the results match their runs" if found.passed else "the results are not confirmed",
        level=logging.INFO if found.passed else logging.WARNING,
        passed=found.passed,
        small_version=found.is_small,
        differences=len(found.differences),
        not_checked=[one.name for one in found.not_checked],
        robustness_not_checked=[one.name for one in found.robustness_open],
        not_looked_at=found.not_looked_at,
    )
