"""The run-level results in ``summary.json`` (plan chapter 10, "Run-level summary fields").

Every field of chapter 10 is in the file from the start. A field nobody has computed is null, so a
reader can tell "not computed" from "forgotten". M3 fills what a run knows by itself; the metrics of
M4 (T-MET-06) and the floor fields of M5 fill the rest.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ambagai.logging.training_failures import FailureCounts
from ambagai.logging.whole_files import write_whole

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
    "station_test_ba",
    "station_ba_flags",
    "tier_mean_ba",
    "lowest10_mean_ba",
    "u",
    "min_u",
    "n_below_target",
    "n_below_rho",
    "tier_mean_u",
    "jain_u",
    "selection_rate",
    "floor_slot_share",
    "floor_violations",
    "time_to_tau",
    "reached_tau",
    "mean_round_duration",
    "total_time",
)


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
    # The same check as when the file is read, so a field cannot be forgotten in one place.
    check_fields(payload)
    return payload


def check_fields(names: Collection[str]) -> None:
    """Check that a summary has every field and no other.

    Args:
        names: the fields of a ``summary.json``.

    Raises:
        SummaryError: naming the fields that are missing or unknown.
    """
    known = {*RUN_FIELDS, *METRIC_FIELDS}
    missing, unknown = sorted(known - set(names)), sorted(set(names) - known)
    if missing or unknown:
        raise SummaryError(
            f"the summary has other fields than this version writes (missing: "
            f"{', '.join(missing) or 'none'}; unknown: {', '.join(unknown) or 'none'}); it was "
            "probably written by another version, so do the run again"
        )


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


def read_summary(run_dir: Path) -> dict[str, Any]:
    """Read ``summary.json`` back and check that no field is missing.

    Args:
        run_dir: a finished run folder.

    Returns:
        Field name to value, None for a field that was not computed.

    Raises:
        SummaryError: when the file is missing or damaged, or a field is missing or unknown.
    """
    path = run_dir / SUMMARY_FILE
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SummaryError(f"{path} does not exist, so this is not a finished run") from error
    except ValueError as error:
        raise SummaryError(f"{path} is not valid JSON: {error}") from error
    check_fields(summary)
    return summary
