"""What ``data build`` logs about each stage: what went in, what was left out and why.

Each function reads the tables of one stage and logs one event, for a stage that was computed and
for one that was reused alike, so the log of every build explains the files on the disk. The tables
are never changed here. The rules are in ``docs/plan/12-logging-outputs-reporting.md``.

Workbooks are named by their medicine, because a file name can hold the name of the person who sent
it. Stations are named by id only where the event is about each station.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.data.checklog import FAIL, CheckLog
from ambagai.data.clean import NUMERIC_FIELDS
from ambagai.data.corrections import Correction
from ambagai.data.ingest import RawFile, block_table, medicine_from_filename
from ambagai.data.labels import CLASS_NAMES, REASONS
from ambagai.data.splits import SPLITS, TARGET_SPLITS
from ambagai.logging.events import log_event
from ambagai.logging.summaries import spread

if TYPE_CHECKING:
    from ambagai.data.manifests import BuildResult
    from ambagai.data.quality_run import PreparedCells

_LOG = logging.getLogger(__name__)

# Rows in one of the splits. A month outside every split has no name of its own in the table.
_NO_SPLIT = "outside every split"
# How the text of a count cell can read besides a number above 0.
_READINGS = ("blank", "text", "zero")


# ------------------------------------------------------------------------------------ small helpers
def _count_by(values: pd.Series) -> dict[str, int]:
    """Count each value of a column, in the order of the values.

    Args:
        values: the column.

    Returns:
        Value to number of rows.
    """
    return {str(value): int(n) for value, n in values.value_counts().sort_index().items()}


def _true_counts(frame: pd.DataFrame, columns: Sequence[str]) -> dict[str, int]:
    """Count the rows that are marked in each of some True or False columns."""
    return {column: int(frame[column].sum()) for column in columns}


# ---------------------------------------------------------------------------- workbooks and cells
def log_workbooks(files: Sequence[RawFile]) -> None:
    """Log which workbooks the build reads, with the hash of each.

    Args:
        files: the workbooks, already compared with ``data/lrd-manifest.json``.
    """
    log_event(
        _LOG,
        "workbooks_found",
        f"found {len(files)} workbooks",
        workbooks={raw.medicine: {"sha256": raw.sha256, "bytes": raw.n_bytes} for raw in files},
    )


def log_cells(cells: pd.DataFrame) -> None:
    """Log how many blocks and cells each workbook gave.

    Args:
        cells: the stage 1 cells.
    """
    blocks = block_table(cells)
    log_event(
        _LOG,
        "cells_read",
        f"read {len(cells):,} cells in {len(blocks):,} month blocks",
        cells=len(cells),
        blocks=len(blocks),
        cells_by_medicine=_count_by(cells["medicine"]),
        blocks_by_medicine=_count_by(blocks["medicine"]),
        stations_per_block=_count_by(blocks["n_rows"]),
    )


def _correction_facts(correction: Correction) -> dict[str, str]:
    """Name the cell of a correction and what was decided, without the workbook's file name."""
    return {
        "medicine": medicine_from_filename(Path(correction.workbook)),
        "sheet": correction.sheet,
        "cell": correction.cell,
        "action": correction.action,
    }


def log_corrections(prepared: PreparedCells) -> None:
    """Log which recorded decisions about single cells this build used.

    Args:
        prepared: the cells after corrections, with what was found and applied.
    """
    log_event(
        _LOG,
        "corrections_applied",
        f"{prepared.changed_values} cells changed by {len(prepared.corrections)} recorded "
        "corrections",
        file_found=prepared.corrections_file is not None,
        file_sha256=prepared.corrections_hash,
        cells_changed=prepared.changed_values,
        decisions=[_correction_facts(correction) for correction in prepared.corrections],
    )


# ------------------------------------------------------------------------------ clean and window
def log_cleaned(cleaned: pd.DataFrame) -> None:
    """Log how the text of the cells was read: blanks, words, zeros and changed years.

    Args:
        cleaned: the stage 2 cells.
    """
    readings = {
        field: {kind: int(cleaned[f"is_{kind}_{field}"].sum()) for kind in _READINGS}
        for field in NUMERIC_FIELDS
    }
    relabelled = cleaned[cleaned["year_relabelled"]]
    log_event(
        _LOG,
        "cells_cleaned",
        f"cleaned {len(cleaned):,} cells; {len(relabelled):,} got another year than their header",
        cells=len(cleaned),
        readings=readings,
        marks=_true_counts(
            cleaned,
            [
                "out_of_stock",
                "refused",
                "header_misspelled",
                "month_header_mismatch",
                "artefact_distributed_copy",
                "artefact_registered_blank",
            ],
        ),
        years_changed_by_medicine=_count_by(relabelled["medicine"]),
    )


def log_window(cleaned: pd.DataFrame, window: pd.DataFrame, config: ResolvedConfig) -> None:
    """Log which rows fall outside the study window and are left out.

    Args:
        cleaned: the stage 2 cells.
        window: the stage 3 rows.
        config: the resolved config (``data.window``).
    """
    first, last = config.data.window
    outside = cleaned[(cleaned["period"] < first) | (cleaned["period"] > last)]
    log_event(
        _LOG,
        "window_applied",
        f"kept {len(window):,} rows from {first} to {last}, left out {len(outside):,}",
        window=[first, last],
        rows_in=len(cleaned),
        rows_kept=len(window),
        rows_left_out=len(outside),
        left_out_by_medicine_and_year=_count_by(
            outside["medicine"] + " " + outside["year"].astype(str)
        ),
    )


# ---------------------------------------------------------------------------- labels and features
def _levels(rows: pd.DataFrame) -> dict[str, int]:
    """Count the labelled rows of each demand level."""
    return {name: int((rows["y"] == code).sum()) for code, name in enumerate(CLASS_NAMES)}


def _reasons_by(rows: pd.DataFrame, column: str) -> dict[str, list[int]]:
    """Count why months have or lack a label, for each value of a column.

    Args:
        rows: labelled rows of one split.
        column: ``station_id`` or ``medicine``.

    Returns:
        Value to one count per reason, in the order of ``REASONS``.
    """
    counts = pd.crosstab(rows[column], rows["label_reason"].astype(str))
    counts = counts.reindex(columns=list(REASONS), fill_value=0)
    return {str(value): [int(n) for n in row] for value, row in counts.iterrows()}


def log_labels(labelled: pd.DataFrame, config: ResolvedConfig) -> None:
    """Log the labels: how many months of each level, and why the others have none.

    Args:
        labelled: the stage 4 rows.
        config: the resolved config (``labels`` and ``splits``).
    """
    split = labelled["split"].fillna(_NO_SPLIT)
    with_label = labelled[labelled["y"].notna()]
    log_event(
        _LOG,
        "months_labelled",
        f"labelled {len(with_label):,} of {len(labelled):,} station-medicine-months",
        settings={"labels": config.labels.model_dump(), "splits": config.splits.model_dump()},
        rows=len(labelled),
        labelled=len(with_label),
        levels_by_split={name: _levels(labelled[split == name]) for name in SPLITS},
        reasons_by_split={
            name: _count_by(labelled.loc[split == name, "label_reason"].astype(str))
            for name in SPLITS
        },
        outside_every_split=int((split == _NO_SPLIT).sum()),
    )
    _log_missing_labels({name: labelled[split == name] for name in TARGET_SPLITS})


def _log_missing_labels(rows_of: dict[str, pd.DataFrame]) -> None:
    """Log why a station or a medicine has few rows to train on or to be scored on.

    With 20 training rows out of 240, the counts [20, 0, 210, 10] say that this is no mistake: the
    station was not supplied in 210 of the months (``zero_excluded``).

    Args:
        rows_of: the stage 4 rows of each split that gives a model rows.
    """
    log_event(
        _LOG,
        "labels_by_station_and_medicine",
        "counted for every station and medicine why its months have or lack a label",
        reasons=REASONS,
        by_station={name: _reasons_by(rows, "station_id") for name, rows in rows_of.items()},
        by_medicine={name: _reasons_by(rows, "medicine") for name, rows in rows_of.items()},
    )


def log_features(labelled: pd.DataFrame, flat: pd.DataFrame, meta: dict[str, object]) -> None:
    """Log the rows a model can use, and how many of their inputs were missing and filled in.

    Args:
        labelled: the stage 4 rows.
        flat: the stage 5 rows.
        meta: the content of ``features_<hash>.json``.
    """
    names = meta["flat_features"]
    assert isinstance(names, list)
    missing = _true_counts(flat, [name for name in names if str(name).startswith("missing_")])
    log_event(
        _LOG,
        "features_built",
        f"{len(flat):,} rows with {len(names)} inputs; the other {len(labelled) - len(flat):,} "
        "months serve as history or have no label",
        feature_hash=meta["feature_hash"],
        rows_in=len(labelled),
        rows=len(flat),
        inputs=len(names),
        input_window=meta["input_window"],
        scaling=meta["scaling"],
        uses_pooled_statistics=meta["uses_pooled_statistics"],
        filled_in=missing,
    )


def log_clients(flat: pd.DataFrame, sizes: pd.DataFrame) -> None:
    """Log how many rows each station trains on and is scored on.

    Args:
        flat: the stage 5 rows.
        sizes: rows per station and split, from ``client_sizes``.
    """
    log_event(
        _LOG,
        "stations_written",
        f"{len(sizes)} stations with {int(sizes['train'].min())} to "
        f"{int(sizes['train'].max())} training rows",
        stations=len(sizes),
        rows_by_split={name: int(sizes[name].sum()) for name in TARGET_SPLITS},
        training_rows=spread(sizes["train"]),
        rows_by_station={
            str(station): [int(row[name]) for name in TARGET_SPLITS]
            for station, row in sizes.iterrows()
        },
        without_all_levels_in_training=_stations_lacking_a_level(flat),
    )


def _stations_lacking_a_level(flat: pd.DataFrame) -> dict[str, int]:
    """Count the stations that have no training row of a level, for each level.

    Such a station can never teach the model that level.
    """
    train = flat[flat["split"] == "train"]
    stations = train["station_id"].nunique()
    return {
        name: stations - train.loc[train["y"] == code, "station_id"].nunique()
        for code, name in enumerate(CLASS_NAMES)
    }


# ---------------------------------------------------------------------------------------- checks
def log_quality_summary(summary: dict[str, object]) -> None:
    """Log how many cells the quality report lists, by kind.

    Args:
        summary: the summary written into the report.
    """
    log_event(
        _LOG,
        "quality_reported",
        "wrote the quality report",
        flags=summary["flags"],
        far_above_usual_by_tier=summary["far_above_usual_by_tier"],
    )


def log_checks(log: CheckLog) -> None:
    """Log the outcome of the data checks, with a warning for each one that failed.

    Args:
        log: the cleaning log after every check ran.
    """
    for check in log.failures:
        log_event(
            _LOG,
            "check_failed",
            f"check failed: {check.stage}: {check.name}: expected {check.expected}, "
            f"found {check.found}",
            level=logging.WARNING,
            stage=check.stage,
            check=check.name,
            expected=check.expected,
            found=check.found,
            source=check.source,
        )
    counts = log.counts()
    log_event(
        _LOG,
        "checks_finished",
        f"{sum(counts.values())} checks, {counts[FAIL]} failed; cleaning_log.md lists them all",
        counts=counts,
    )


def log_build(result: BuildResult) -> None:
    """Log what the build did, as its last event.

    Args:
        result: the build, after its checks.
    """
    failed = len(result.log.failures)
    outcome = f"is written, but {failed} checks failed" if failed else "is ready"
    log_event(
        _LOG,
        "build_finished",
        f"prepared data {result.feature_hash} {outcome}",
        feature_hash=result.feature_hash,
        stages_run=result.ran,
        stages_reused=result.skipped,
        failed_checks=failed,
    )
