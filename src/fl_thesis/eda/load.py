"""Read the processed data and the data report tables.

Only ``data/processed/`` and ``results/tables/`` are opened here. The raw workbooks and the interim
stage files belong to the pipeline, so the analysis cannot drift from what the pipeline produced.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

LABELLED_FILE = "data/processed/labelled.parquet"
CLEANING_LOG_FILE = "data/processed/cleaning_log.json"
REPORT_TABLES = {
    "summary": "results/tables/t_data_1_dataset_summary.csv",
    "class_shares": "results/tables/t_data_2_class_shares.csv",
    "stations": "results/tables/client_characterization.csv",
}
# Columns holding the partner's station names; they are dropped as soon as the table is read.
STATION_NAME_COLUMNS = ["station", "station_raw"]


class MissingInputError(FileNotFoundError):
    """A file the notebook needs has not been produced yet."""


def require_file(path: Path, command: str) -> Path:
    """Return ``path``, or fail naming the ``command`` that writes it."""
    if not path.is_file():
        raise MissingInputError(f"{path} is missing: run `{command}` first")
    return path


def read_labelled(root: Path) -> pd.DataFrame:
    """Read the labelled table: one row per station, medicine and month, without station names."""
    path = require_file(root / LABELLED_FILE, "ambagai data build")
    return pd.read_parquet(path).drop(columns=STATION_NAME_COLUMNS, errors="ignore")


def read_cleaning_log(root: Path) -> pd.DataFrame:
    """Read the pipeline's cleaning log: one row per check, in the order the checks ran."""
    path = require_file(root / CLEANING_LOG_FILE, "ambagai data build")
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["checks"])


def read_report_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Read the three ``ambagai data report`` tables, keyed as in :data:`REPORT_TABLES`."""
    return {
        name: pd.read_csv(require_file(root / relative, "ambagai data report"))
        for name, relative in REPORT_TABLES.items()
    }


def add_group(labelled: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Return ``labelled`` with a ``therapeutic_group`` column from the medicine group table."""
    mapping = dict(zip(groups["medicine"], groups["group"], strict=True))
    return labelled.assign(therapeutic_group=labelled["medicine"].map(mapping))
