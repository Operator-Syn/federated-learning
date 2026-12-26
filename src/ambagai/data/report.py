"""``ambagai data report``: T-data-1, T-data-2 and T-data-3 from the processed data.

The tables go to ``results/tables/`` as CSV and Markdown. That folder is git-ignored because every
table there is derived from partner records. The report takes the label settings from the build
it describes (``label_settings.json``), not from its own config options.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ambagai.availability.tiers import assign_tiers_by_records, zero_allocation_shares
from ambagai.config.schema import ResolvedConfig
from ambagai.data import checks
from ambagai.data.characterize import characterize, class_shares
from ambagai.data.ingest import sha256_of
from ambagai.data.paths import LABEL_SETTINGS_FILE, DataPaths
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)

LABELLED_FILE = "labelled.parquet"


class ReportError(RuntimeError):
    """``data report`` was run before ``data build``."""


def station_tiers(window: pd.DataFrame, config: ResolvedConfig) -> pd.DataFrame:
    """Availability tiers by zero-allocation share (Ch3 3.3.4), shared by build and report.

    Args:
        window: Stage 3 window rows.
        config: Resolved config; ``tiers.sizes`` gives the station count per tier.

    Returns:
        One row per station with its zero-allocation share and tier.
    """
    return assign_tiers_by_records(zero_allocation_shares(window), config.tiers.sizes)


def _load_report_inputs(paths: DataPaths) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Read the labelled rows, the window rows and the label settings of the last build.

    Args:
        paths: Data paths.

    Returns:
        ``(labelled, window, settings)``; ``settings`` holds the ``labels`` and ``splits``
        sections and the ``window`` the build used.

    Raises:
        ReportError: When a file is missing, that is ``data build`` has not run (or ran before
            the settings file existed).
    """
    labelled_path = paths.processed / LABELLED_FILE
    window_path = paths.interim / "window.parquet"
    settings_path = paths.processed / LABEL_SETTINGS_FILE
    if not all(p.is_file() for p in (labelled_path, window_path, settings_path)):
        raise ReportError("no processed data yet: run `ambagai data build` first")
    settings = json.loads(settings_path.read_text())
    return pd.read_parquet(labelled_path), pd.read_parquet(window_path), settings


def _summary_table(
    settings: dict[str, Any], labelled: pd.DataFrame, window: pd.DataFrame, shares: pd.DataFrame
) -> pd.DataFrame:
    """T-data-1: the prepared dataset summary as ``item, value`` rows.

    Args:
        settings: The build's label settings (window and label rules shown in the table).
        labelled: Labelled rows.
        window: Window rows (for the record counts).
        shares: T-data-2, for the labelled months per split.

    Returns:
        The summary, every value as text so numbers and strings share one column.
    """
    counts = checks.window_counts(window)
    labels = settings["labels"]
    summary_rows = [
        ("Medicines (workbooks)", counts["medicines"]),
        ("Barangay health stations", counts["stations"]),
        ("Months in the window", labelled["period"].nunique()),
        ("Window", f"{settings['window'][0]} to {settings['window'][1]}"),
        ("Month blocks", counts["window blocks"]),
        ("Station-medicine-month records", counts["window cells"]),
        ("Allocation numeric", counts["allocation numeric"]),
        ("Allocation positive", counts["allocation positive"]),
        ("Allocation zero", counts["allocation zero"]),
        ("Distributed numeric", counts["distributed numeric"]),
        ("Distributed Out of Stock", counts["distributed Out of Stock"]),
        ("Distributed Refused", counts["distributed Refused"]),
        ("Registered patients numeric", counts["registered numeric"]),
        ("Registered patients positive", counts["registered positive"]),
        ("Registered patients blank", counts["blank or non-numeric registered"]),
        ("Label series", labels["series"]),
        ("Positive months needed in the previous 12", labels["min_positive_history"]),
        ("Cut-offs (lower, upper) x median", f"{labels['lower_ratio']}, {labels['upper_ratio']}"),
    ]
    # One "Labelled months" row per split, in the order T-data-2 lists them.
    for row in shares.itertuples():
        summary_rows.append((f"Labelled months, {row.split}", row.labelled))
    summary = pd.DataFrame(summary_rows, columns=["item", "value"])
    # The column mixes counts and text (the window, the label series), so cast it all to text.
    summary["value"] = summary["value"].astype(str)
    return summary


def _characterization_table(
    config: ResolvedConfig, labelled: pd.DataFrame, window: pd.DataFrame
) -> pd.DataFrame:
    """T-data-3: the per-station client characterization with each station's tier (RQ2).

    Args:
        config: Resolved config (tier sizes).
        labelled: Labelled rows.
        window: Window rows (for the zero-allocation shares behind the tiers).

    Returns:
        One row per station.
    """
    return characterize(labelled, station_tiers(window, config))


def _write_table(tables: Path, name: str, frame: pd.DataFrame, title: str) -> Path:
    """Write one table as ``<name>.csv`` and ``<name>.md`` (titled, floats to 3 places).

    Args:
        tables: Output folder (must exist).
        name: File stem.
        frame: Table to write.
        title: Markdown heading.

    Returns:
        The Markdown path.
    """
    frame.to_csv(tables / f"{name}.csv", index=False)
    md_path = tables / f"{name}.md"
    md_path.write_text(f"# {title}\n\n{frame.to_markdown(index=False, floatfmt='.3f')}\n")
    return md_path


def report(config: ResolvedConfig, root: Path) -> dict[str, Path]:
    """Write T-data-1, T-data-2 and T-data-3 as CSV and Markdown; return their paths.

    Args:
        config: Resolved run config.
        root: Repository root.

    Returns:
        Table name to its Markdown path, in table order.

    Raises:
        ReportError: When ``data build`` has not produced the processed data yet.
    """
    paths = DataPaths.from_config(config, root)
    labelled, window, settings = _load_report_inputs(paths)
    # T-data-2 is computed once: it is a table of its own and feeds the T-data-1 split rows.
    shares = class_shares(labelled)
    tables = (
        (
            "t_data_1_dataset_summary",
            _summary_table(settings, labelled, window, shares),
            "T-data-1 Prepared dataset summary",
        ),
        ("t_data_2_class_shares", shares, "T-data-2 Class shares and excluded months per split"),
        (
            "client_characterization",
            _characterization_table(config, labelled, window),
            "T-data-3 Client characterization (47 stations)",
        ),
    )
    paths.tables.mkdir(parents=True, exist_ok=True)
    written = {
        name: _write_table(paths.tables, name, frame, title) for name, frame, title in tables
    }
    log_event(
        _LOG,
        "tables_written",
        f"wrote {len(written)} tables",
        # The hash names the build that the tables describe.
        labelled_sha256=sha256_of(paths.processed / LABELLED_FILE),
        rows={name: len(frame) for name, frame, _ in tables},
    )
    return written
