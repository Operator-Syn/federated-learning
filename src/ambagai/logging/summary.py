"""The run-level results in ``summary.json`` (plan chapter 10, "Run-level summary fields").

Every field of chapter 10 is in the file. A field without a value is null, and only those in
:data:`MAY_BE_EMPTY` can be: an engine calls :func:`empty_metrics` before it writes the file, so a
measure that somebody forgot stops the run instead of looking like one that does not apply.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NoReturn

from ambagai.logging.events import log_event
from ambagai.logging.training_failures import FailureCounts
from ambagai.logging.whole_files import write_whole

_LOG = logging.getLogger(__name__)

SUMMARY_FILE = "summary.json"

# What every run knows by itself, in the order of the file.
RUN_FIELDS = (
    "condition_id",
    "config_hash",
    "seed",
    "T",
    "D",
    "n_stations_d_gt_D",
    "final_model_hash",
    "n_failed_attempts",
    "n_recovered_trainings",
    "n_skipped_trainings",
    "has_skipped_trainings",
)

# The metric fields of plan chapter 10, in its order.
METRIC_FIELDS = (
    "overall_test_ba",
    "overall_val_ba_final",
    "val_ba_curve",
    "per_class_recall",
    "test_confusion",
    "station_test_ba",
    "station_ba_flags",
    "tier_mean_ba",
    "tier_gap_ba",
    "tier_n_flagged",
    "tier_recall",
    "lowest10_mean_ba",
    "u",
    "min_u",
    "n_below_target",
    "n_below_rho",
    "tier_mean_u",
    "sd_u",
    "jain_u",
    "selection_rate",
    "floor_slot_share",
    "floor_violations",
    "time_to_tau",
    "reached_tau",
    "mean_round_duration",
    "total_time",
)

# The metrics that a finished run may leave empty, and why. Any other empty one is a mistake.
MAY_BE_EMPTY = {
    "tier_gap_ba": "the high or the low tier has no station with test rows",
    "jain_u": "no station was ever part of the average",
    "n_below_rho": "no participation floor is in force",
    "floor_slot_share": "no participation floor is in force",
    "floor_violations": "validation check 3 counts them (M5)",
    "time_to_tau": "tau is made from the finished S0 runs, so the analysis works this out",
    "reached_tau": "tau is made from the finished S0 runs, so the analysis works this out",
}


class SummaryError(ValueError):
    """A run summary cannot be written or read. The message names the field or the file."""


@dataclass(frozen=True)
class RunSummary:
    """What a finished run reports about itself. An engine returns it.

    Attributes:
        condition_id: the condition's readable name.
        config_hash: hash of the settings the run was asked for.
        seed: the run's seed.
        T: rounds completed.
        D: the deadline.
        n_stations_d_gt_D: stations whose usual round time d(s) is past the deadline.
        final_model_hash: SHA-256 of the final global model's parameters.
        failures: how often stations failed. A run that skipped one should be repeated before its
            numbers are used (plan chapter 09).
        metrics: values for any of :data:`METRIC_FIELDS`.
    """

    condition_id: str
    config_hash: str
    seed: int
    T: int
    D: float
    n_stations_d_gt_D: int
    final_model_hash: str
    failures: FailureCounts = FailureCounts()
    metrics: Mapping[str, object] = field(default_factory=dict)


def summary_payload(summary: RunSummary) -> dict[str, object]:
    """Turn a summary into the fields of ``summary.json``.

    Args:
        summary: the run's summary.

    Returns:
        The run's own fields, then every metric field, null where no value was given.

    Raises:
        SummaryError: when a metric has a name chapter 10 does not list, most likely a typing
            mistake that would leave the real field empty.
    """
    unknown = sorted(set(summary.metrics) - set(METRIC_FIELDS))
    if unknown:
        raise SummaryError(f"unknown summary fields {unknown}; known: {', '.join(METRIC_FIELDS)}")
    payload = {
        "condition_id": summary.condition_id,
        "config_hash": summary.config_hash,
        "seed": summary.seed,
        "T": summary.T,
        "D": summary.D,
        "n_stations_d_gt_D": summary.n_stations_d_gt_D,
        "final_model_hash": summary.final_model_hash,
        "n_failed_attempts": summary.failures.attempts,
        "n_recovered_trainings": summary.failures.recovered,
        "n_skipped_trainings": summary.failures.skipped,
        "has_skipped_trainings": summary.failures.skipped > 0,
        **{name: summary.metrics.get(name) for name in METRIC_FIELDS},
    }
    # The same check as when the file is read, so the two lists of names cannot drift apart.
    _check_names(payload)
    return payload


def _check_names(names: Collection[str]) -> None:
    """Check that a summary says which run it is and holds no field with another name.

    Args:
        names: the fields of a ``summary.json``.

    Raises:
        SummaryError: naming the fields of :data:`RUN_FIELDS` that are missing, or the unknown ones.
    """
    missing = [name for name in RUN_FIELDS if name not in names]
    if missing:
        raise SummaryError(f"the summary is damaged, it lacks {', '.join(missing)}")
    unknown = sorted(set(names) - {*RUN_FIELDS, *METRIC_FIELDS})
    if unknown:
        raise SummaryError(
            f"unknown summary fields {unknown}; the run is from a newer version, or a name was "
            "mistyped"
        )


def empty_metrics(metrics: Mapping[str, object]) -> dict[str, str]:
    """List the metrics of a finished run that have no value, each with the reason.

    Args:
        metrics: the metrics an engine worked out.

    Returns:
        Field name to reason, from :data:`MAY_BE_EMPTY`.

    Raises:
        SummaryError: when a metric that every run has is missing.
    """
    empty = [name for name in METRIC_FIELDS if metrics.get(name) is None]
    forgotten = [name for name in empty if name not in MAY_BE_EMPTY]
    if forgotten:
        raise SummaryError(f"the run did not work out {', '.join(forgotten)}")
    return {name: MAY_BE_EMPTY[name] for name in empty}


def write_summary(run_dir: Path, summary: RunSummary) -> Path:
    """Write ``summary.json``.

    Args:
        run_dir: the run folder.
        summary: the run's summary.

    Returns:
        The path of the file.

    Raises:
        SummaryError: on an unknown field, or a number that is NaN or infinite.
    """
    path = run_dir / SUMMARY_FILE
    try:
        text = json.dumps(summary_payload(summary), indent=2, allow_nan=False)
    except ValueError as error:
        if isinstance(error, SummaryError):
            raise
        raise SummaryError(f"a summary value is not a finite number: {error}") from error
    write_whole(path, (text + "\n").encode("utf-8"))
    return path


def _add_missing_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Give the metrics that a summary lacks the value None, and say so in the log.

    Args:
        summary: what the file holds.

    Returns:
        The summary with every metric field.
    """
    missing = [name for name in METRIC_FIELDS if name not in summary]
    if missing:
        run = f"{summary['condition_id']}/seed_{summary['seed']}"
        log_event(
            _LOG,
            "summary_from_older_version",
            f"the summary of {run} is from before {', '.join(missing)} existed; read as not "
            "computed",
            run=run,
            missing=missing,
        )
    return summary | dict.fromkeys(missing)


def _refuse_number(text: str) -> NoReturn:
    """Refuse NaN and infinity, which are no JSON although Python reads them. No run writes them."""
    raise ValueError(f"{text} is not a number")


def read_summary(run_dir: Path) -> dict[str, Any]:
    """Read ``summary.json`` back.

    A metric that did not exist yet when the run was made reads as None, the same as one that was
    not computed, so older runs stay usable for everything that does not need it. What does need
    it calls :func:`ambagai.logging.finished_run.require_fields` first.

    Args:
        run_dir: a finished run folder.

    Returns:
        Every field with its value, None for a metric that was not computed.

    Raises:
        SummaryError: when the file is missing or damaged, or holds an unknown field.
    """
    path = run_dir / SUMMARY_FILE
    try:
        summary = json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse_number)
    except FileNotFoundError as error:
        raise SummaryError(f"{path} does not exist, so this is not a finished run") from error
    except ValueError as error:
        raise SummaryError(f"{path} is not valid JSON: {error}") from error
    _check_names(summary)
    return _add_missing_metrics(summary)
