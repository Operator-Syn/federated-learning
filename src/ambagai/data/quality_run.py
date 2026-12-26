"""Run the typo handling inside ``data build``: corrections in, stops raised, flags reported.

Two calls from :func:`ambagai.data.pipeline.build`:

1. :func:`prepare_cells`, right after ingestion: find the corrections file in the dataset
   folder, apply its confirmed corrections to the cell table, then stop the build on any cell
   that cannot be read without a decision (an unreadable header or an unknown station name).
2. :func:`report_quality`, after the window: flag suspicious cells (medicine labels, text in
   count cells, odd numbers, counts far above usual), mark the ones already decided, write
   ``data/processed/quality_report.{md,json}`` and add a summary to the cleaning log.

With no corrections file the cell table passes through unchanged, so the build's outputs are
the same as without this feature; the report then says that no corrections were found.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.data import quality
from ambagai.data.checklog import FAIL, SKIP, CheckLog
from ambagai.data.corrections import (
    Correction,
    apply_corrections,
    cell_index,
    corrected_fields,
    find_corrections_file,
    load_corrections,
)
from ambagai.data.ingest import sha256_of
from ambagai.data.paths import DataPaths

NO_CORRECTIONS = "none"


@dataclass(frozen=True)
class PreparedCells:
    """The cell table after corrections, with what was found and applied."""

    cells: pd.DataFrame
    corrections_file: Path | None
    corrections: list[Correction] = field(default_factory=list)
    applied: list[Correction] = field(default_factory=list)
    stops: list[quality.Flag] = field(default_factory=list)
    fields: dict[tuple[str, str, str], str] = field(default_factory=dict)

    @property
    def changed_values(self) -> int:
        """How many applied corrections changed a value (``correct``; ``accept`` changes none)."""
        return sum(1 for c in self.applied if c.action == "correct")

    @property
    def only_counts_changed(self) -> bool:
        """True when every applied correction changed a count cell (none a header or station)."""
        return all(self.fields.get(c.key) in quality.COUNT_COLUMNS for c in self.applied)

    @property
    def corrections_hash(self) -> str:
        """SHA-256 of the corrections file, or ``none``; a stage input of the clean stage."""
        return sha256_of(self.corrections_file) if self.corrections_file else NO_CORRECTIONS


def prepare_cells(cells: pd.DataFrame, config: ResolvedConfig, paths: DataPaths) -> PreparedCells:
    """Apply the recorded corrections, then stop on any cell that still needs a decision.

    Args:
        cells: The cell table as read from the workbooks.
        config: Resolved config (``data`` and ``data.quality``).
        paths: Data paths (the corrections file is searched for under ``paths.raw``).

    Returns:
        The corrected cells and the corrections found and applied.

    Raises:
        CorrectionError: When the corrections file is malformed or a correction no longer
            matches its cell.
        QualityError: When a header or station name cannot be read and no correction covers it.
    """
    path = find_corrections_file(paths.raw, config.data.quality.corrections_file_name)
    corrections = load_corrections(path)
    corrected, applied = apply_corrections(cells, corrections)
    fields = corrected_fields(cell_index(cells), applied) if applied else {}
    stops = [
        *quality.unreadable_corrections(corrected, applied, fields, config.data),
        *quality.unreadable_headers(corrected, config.data),
        *quality.misplaced_headers(corrected, config.data),
        *quality.unknown_stations(corrected, config.data.quality),
        *quality.repeated_stations(corrected, config.data.quality),
    ]
    stops = quality.mark_confirmed(stops, corrections)
    quality.raise_on_stops(stops)
    return PreparedCells(corrected, path, corrections, applied, stops, fields)


def report_quality(
    prepared: PreparedCells,
    window: pd.DataFrame,
    groups: pd.DataFrame,
    tiers: pd.DataFrame,
    config: ResolvedConfig,
    paths: DataPaths,
) -> dict[str, object]:
    """Flag the suspicious cells, write the quality report and return its summary.

    Args:
        prepared: Output of :func:`prepare_cells`.
        window: Window rows (after cleaning), the rows the study uses.
        groups: ``medicine_groups.csv`` (known medicine names and label aliases).
        tiers: Station tiers, for the per-tier flag rates.
        config: Resolved config (``data.quality``).
        paths: Data paths (the report goes to ``paths.processed``).

    Returns:
        The summary written into the report (also used for the cleaning log).
    """
    located = quality.window_addresses(window, prepared.cells)
    counts, judged = quality.count_flags(located, config.data.quality)
    flags = [
        *prepared.stops,
        *quality.medicine_label_flags(prepared.cells, groups),
        *quality.unexpected_text_flags(located),
        *quality.odd_number_flags(located),
        *counts,
    ]
    flags = quality.mark_confirmed(flags, prepared.corrections)
    summary = quality.summarize(flags, judged, tiers, prepared.applied, prepared.corrections_file)
    paths.processed.mkdir(parents=True, exist_ok=True)
    quality.write_report(paths.processed, flags, summary)
    return summary


def log_quality(log: CheckLog, summary: dict[str, object]) -> None:
    """Record the quality summary in the cleaning log (no station names, only counts)."""
    log.info(
        "quality",
        "corrections file",
        "found in the dataset folder" if summary["corrections_file"] else "none found",
        "corrections live with the workbooks and are never committed",
    )
    log.info("quality", "corrections applied", summary["corrections_applied"])
    flags = summary["flags"]
    assert isinstance(flags, dict)
    log.info(
        "quality",
        "reported cells by kind (open / with a decision)",
        {kind: f"{n[quality.OPEN]} / {n[quality.CONFIRMED]}" for kind, n in flags.items()},
        "see data/processed/quality_report.md",
    )
    log.info("quality", "far above usual, by tier", summary["far_above_usual_by_tier"])


# Reference checks whose found value a count correction can move. Everything else (the raw
# workbooks, headers, blocks, cells, stations, medicines, client files, feature rows) stays an
# assertion whatever was corrected. A check missing here is never relaxed, the safe side.
_COUNT_DEPENDENT_STAGES = ("tiers", "labels")
_COUNT_DEPENDENT_CHECKS = {
    ("window", name)
    for name in (
        "distributed numeric",
        "distributed Out of Stock",
        "distributed Refused",
        "Out of Stock with positive allocation",
        "allocation numeric",
        "allocation positive",
        "distributed equals allocation (both numeric)",
        "both numeric (distributed, allocation)",
        "registered zero where allocation zero",
        "allocation zero",
        "registered numeric",
        "registered positive",
        "blank or non-numeric registered",
        "allocation positive share (%)",
        "Telmisartan 40mg 2025-10 flagged cells with blank registered",
    )
} | {("clients", "clients with no training row")}


def is_count_dependent(stage: str, name: str) -> bool:
    """True for a reference check whose found value a corrected count can move."""
    return stage in _COUNT_DEPENDENT_STAGES or (stage, name) in _COUNT_DEPENDENT_CHECKS


def relax_reference_checks(log: CheckLog, prepared: PreparedCells) -> None:
    """Turn count-total failures into skips when confirmed count corrections changed values.

    The expected counts of plan 05 describe the workbooks as typed. A confirmed correction of a
    count can move a count total by design, so such a total no longer applies and its failure
    is logged as skipped with the reason, the way a non-default data config is. Nothing else is
    relaxed: a check that a count cannot move stays an assertion, and after a correction of a
    header or a station name every check stays an assertion.

    Args:
        log: The cleaning log after every check ran.
        prepared: What :func:`prepare_cells` applied.
    """
    if prepared.changed_values == 0 or not prepared.only_counts_changed:
        return
    note = (
        f"{prepared.changed_values} confirmed count correction(s) changed values; "
        "the reference counts describe the workbooks as typed"
    )
    for check in log.checks:
        if check.status == FAIL and is_count_dependent(check.stage, check.name):
            check.status = SKIP
            check.note = note
