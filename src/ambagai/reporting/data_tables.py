"""Say where the three data tables come from: ``<name>.meta.json`` beside each (plan chapter 12).

T-data-1, T-data-2 and T-data-3 are made from the prepared data and not from runs. So their record
names no run but the build: its name, the hash of every manifest, the settings that made the labels
and the splits, and the hash of the two files that the tables are read from. A run keeps the same
three manifest hashes in ``provenance.json``, which tells whether it trained on the data that the
tables describe.

This is not part of :mod:`ambagai.data.report`, because the source of that package is part of the
prepared data's name: a change there would give the same data another name.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ambagai.config.changes import flat_settings
from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.data.ingest import sha256_of
from ambagai.data.paths import LABEL_SETTINGS_FILE, DataPaths
from ambagai.data.report import LABELLED_FILE
from ambagai.logging.events import log_event
from ambagai.logging.provenance import data_manifests
from ambagai.reporting.origin import write_origin

_LOG = logging.getLogger(__name__)

WINDOW_FILE = "window.parquet"


def _own_settings() -> dict[str, Any]:
    """Return what the study's own config says about the settings behind the tables."""
    config = load_config()
    # Through JSON, because the settings of a build are read from a JSON file, without tuples.
    return json.loads(
        json.dumps(
            {
                "labels": config.labels.model_dump(),
                "splits": config.splits.model_dump(),
                "window": config.data.window,
                "tiers": {"sizes": config.tiers.sizes},
            }
        )
    )


def _used_settings(config: ResolvedConfig, paths: DataPaths) -> dict[str, Any]:
    """Return the settings behind the tables: those of the build, and the tier sizes.

    Args:
        config: the config of the report, which gives the tier sizes only.
        paths: where the build is.

    Returns:
        The settings by section.
    """
    build = json.loads((paths.processed / LABEL_SETTINGS_FILE).read_text(encoding="utf-8"))
    return build | {"tiers": {"sizes": list(config.tiers.sizes)}}


def _not_the_studys_own(used: Mapping[str, Any]) -> list[str]:
    """Name every setting behind the tables that the study has another value for."""
    own, found = flat_settings(_own_settings()), flat_settings(used)
    return [
        f"{key} is {found.get(key)}, and the study's own setting is {own.get(key)}"
        for key in sorted(own.keys() | found.keys())
        if own.get(key) != found.get(key)
    ]


def _build_record(paths: DataPaths, settings: Mapping[str, Any]) -> dict[str, object]:
    """Describe the build that the tables are read from.

    Args:
        paths: where it is.
        settings: the settings behind the tables.

    Returns:
        Its name, its manifests, the two files that the tables read, and the settings. What is not
        there is None: the tables need none of the manifests, so they are right without them.
    """
    manifests = data_manifests(paths.root)
    clients = manifests["clients"]
    found = json.loads(clients.read_text(encoding="utf-8")) if clients.is_file() else {}
    return {
        "feature_hash": found.get("feature_hash"),
        "manifests": {
            name: sha256_of(path) if path.is_file() else None for name, path in manifests.items()
        },
        "files": {
            LABELLED_FILE: sha256_of(paths.processed / LABELLED_FILE),
            WINDOW_FILE: sha256_of(paths.interim / WINDOW_FILE),
        },
        "settings": settings,
    }


def _title_of(table: Path) -> str:
    """Read a table's title from the first line of its Markdown file."""
    with table.open(encoding="utf-8") as file:
        return file.readline().removeprefix("#").strip()


def _log_records(written: Sequence[Path], build: Mapping[str, Any], changed: Sequence[str]) -> None:
    """Log which build the tables describe, as a warning when something about it is unusual.

    Args:
        written: the records.
        build: what they say about the build.
        changed: the settings that are not the study's own.
    """
    missing = [name for name, code in build["manifests"].items() if code is None]
    remarks = [
        *([f"these manifests are missing: {', '.join(missing)}"] if missing else []),
        *changed,
    ]
    log_event(
        _LOG,
        "data_tables_recorded",
        f"wrote where {len(written)} data tables come from: the prepared data "
        f"{build['feature_hash'] or 'without a name'}"
        + (f" ({'; '.join(remarks)})" if remarks else ""),
        level=logging.WARNING if remarks else logging.INFO,
        files=[path.name for path in written],
        feature_hash=build["feature_hash"],
        manifests=build["manifests"],
        missing_manifests=missing,
        why_trial=list(changed),
    )


def record_data_tables(
    tables: Mapping[str, Path], config: ResolvedConfig, root: Path
) -> list[Path]:
    """Write ``<name>.meta.json`` beside every data table.

    Args:
        tables: the Markdown file of each table by its name, as ``data report`` returns them.
        config: the config the tables were made with.
        root: the repository root.

    Returns:
        The files that were written.
    """
    paths = DataPaths.from_config(config, root)
    settings = _used_settings(config, paths)
    build, changed = _build_record(paths, settings), _not_the_studys_own(settings)
    written = [
        write_origin(path.parent, name, _title_of(path), (), changed, build)
        for name, path in tables.items()
    ]
    _log_records(written, build, changed)
    return written
