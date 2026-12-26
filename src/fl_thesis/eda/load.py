"""Read the processed data and the data report tables.

Only ``data/processed/`` and ``results/tables/`` are opened here. The raw workbooks and the interim
stage files belong to the pipeline, so the analysis cannot drift from what the pipeline produced.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
# Columns the analysis cannot do without; a table that lacks one came from another pipeline version.
REQUIRED_COLUMNS = [
    "medicine",
    "station_id",
    "period",
    "year",
    "month",
    "allocation",
    "distributed",
    "registered",
    "year_relabelled",
    "x",
    "m12",
    "n_positive",
    "y",
    "label_reason",
    "split",
]


class MissingInputError(FileNotFoundError):
    """A file the notebook needs has not been produced yet."""


class UnexpectedDataError(ValueError):
    """The processed data lacks something the analysis relies on."""


def require_file(path: Path, command: str) -> Path:
    """Return ``path``, or fail naming the ``command`` that writes it."""
    if not path.is_file():
        raise MissingInputError(f"{path} is missing: run `{command}` first")
    return path


def require_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame``, or fail listing the columns it lacks."""
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise UnexpectedDataError(
            f"{LABELLED_FILE} lacks {missing}: rebuild it with `ambagai data build --force`"
        )
    return frame


def read_labelled(root: Path) -> pd.DataFrame:
    """Read the labelled table: one row per station, medicine and month, without station names."""
    path = require_file(root / LABELLED_FILE, "ambagai data build")
    frame = pd.read_parquet(path).drop(columns=STATION_NAME_COLUMNS, errors="ignore")
    return require_columns(frame)


def read_cleaning_log(root: Path) -> pd.DataFrame:
    """Read the pipeline's cleaning log: one row per check, in the order the checks ran."""
    path = require_file(root / CLEANING_LOG_FILE, "ambagai data build")
    return pd.DataFrame(json.loads(path.read_text(encoding="utf-8"))["checks"])


def logged_value(log: pd.DataFrame, name: str) -> Any:
    """Return what the check called ``name`` found, or fail saying that the log lacks it."""
    found = log.loc[log["name"] == name, "found"]
    if found.empty:
        raise UnexpectedDataError(f"the cleaning log has no check named {name!r}")
    return found.iloc[0]


def read_report_tables(root: Path) -> dict[str, pd.DataFrame]:
    """Read the three ``ambagai data report`` tables, keyed as in :data:`REPORT_TABLES`."""
    return {
        name: pd.read_csv(require_file(root / relative, "ambagai data report"))
        for name, relative in REPORT_TABLES.items()
    }


def add_group(labelled: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Return ``labelled`` with a ``therapeutic_group`` column from the medicine group table.

    A medicine without a group stops the run, because a missing group would silently drop the
    medicine from every grouped table.
    """
    mapping = dict(zip(groups["medicine"], groups["group"], strict=True))
    unknown = sorted(set(labelled["medicine"]) - set(mapping))
    if unknown:
        raise UnexpectedDataError(f"no therapeutic group for {unknown}: add them to the group file")
    return labelled.assign(therapeutic_group=labelled["medicine"].map(mapping))
