"""``ambagai data build`` and ``ambagai data report``: the M1 stage chain (plan chapter 05).

Stages and outputs (all git-ignored)::

    1 ingest    data/interim/cells.parquet
    2 clean     data/interim/clean.parquet, data/interim/station_ids.csv  (clean + relabel)
    3 window    data/interim/window.parquet
    4 labels    data/processed/labelled.parquet, label_settings.json      (labels + split)
    5 features  data/processed/features_<hash>.parquet, sequence_<hash>.npz, features_<hash>.json
    6 clients   data/processed/clients/                                   (47 folders + pooled)
    checks      data/processed/cleaning_log.md and cleaning_log.json

Each stage writes a ``<stage>.manifest.json`` beside its output with the row count, a hash of the
config it used (which also covers the source code of the data package, so a code change rebuilds)
and hashes of its inputs and outputs. When none of these changed the stage is skipped and its
output is read back (``--force`` rebuilds everything). The checks run on every build, skipped
stages included, so the cleaning log always describes the files on disk.

``data report`` reads the processed data and writes T-data-1, T-data-2 and T-data-3 (the client
characterization) as CSV and Markdown under ``results/tables/``, which is git-ignored because every
table there is derived from partner records. It takes the label settings from the build it
describes (``label_settings.json``), not from its own config options.

This module holds ``build`` and the stage functions. The paths live in ``paths``, the manifests
and the stage runner in ``manifests`` and the tables in ``report``; their public names are
re-exported here, so ``from ambagai.data.pipeline import ...`` keeps working for all of them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.availability.tiers import tier_summary
from ambagai.config.schema import ResolvedConfig
from ambagai.data import checks, stage_events
from ambagai.data.clean import clean, flag_artefacts, station_ids
from ambagai.data.clients import client_sizes, write_clients
from ambagai.data.features import SEQ_STEP_FIELDS, FeatureSet, build_features
from ambagai.data.ingest import (
    IngestError,
    RawFile,
    find_workbooks,
    ingest,
    require_manifest_workbooks,
    sha256_of,
)
from ambagai.data.labels import compute_labels
from ambagai.data.manifests import STAGE_VERSION, BuildResult, code_hash, hash_config, run_stage
from ambagai.data.paths import LABEL_SETTINGS_FILE, MANIFEST_FILE, DataPaths
from ambagai.data.quality_run import (
    PreparedCells,
    log_quality,
    prepare_cells,
    relax_reference_checks,
    report_quality,
)
from ambagai.data.relabel import relabel
from ambagai.data.report import ReportError, report, station_tiers
from ambagai.data.splits import TARGET_SPLITS, assign_split, is_target
from ambagai.data.window import apply_window, months_between

# The names this module offers; the ones defined elsewhere are re-exported for older imports
# (the CLI, the tests and the EDA notebook import them from here).
__all__ = [
    "LABEL_SETTINGS_FILE",
    "MANIFEST_FILE",
    "STAGE_VERSION",
    "BuildResult",
    "DataPaths",
    "ReportError",
    "build",
    "code_hash",
    "feature_hash",
    "load_groups",
    "report",
]


@dataclass(frozen=True)
class _FeatureSpec:
    """What the features stage needs before it runs: groups, hash and output paths.

    Attributes:
        groups_path: Path of ``medicine_groups.csv``.
        groups_sha: SHA-256 of that file, an input of the features stage.
        group_map: Medicine file name to therapeutic group.
        fhash: Feature hash naming the three output files.
        flat: ``features_<hash>.parquet`` (flat view, MLP).
        sequence: ``sequence_<hash>.npz`` (sequence view, LSTM).
        meta: ``features_<hash>.json`` (feature names, window, scaling).
    """

    groups_path: Path
    groups_sha: str
    group_map: dict[str, str]
    fhash: str
    flat: Path
    sequence: Path
    meta: Path

    @property
    def outputs(self) -> list[Path]:
        """The three feature files; the first one carries the stage manifest."""
        return [self.flat, self.sequence, self.meta]


@dataclass(frozen=True)
class _StageOutputs:
    """The stage outputs read back from disk, which the checks run on.

    Attributes:
        cells: Stage 1 cells, one row per raw block cell.
        relabelled: Stage 2 cleaned and relabelled cells (all years).
        window: Stage 3 rows inside the study window.
        labelled: Stage 4 rows with ``y``, ``label_reason`` and ``split``.
        station_list: Stable station ids, in ``station_ids.csv`` order.
        flat: Stage 5 flat feature rows.
        client_manifest: Stage 6 ``clients/manifest.json`` contents.
    """

    cells: pd.DataFrame
    relabelled: pd.DataFrame
    window: pd.DataFrame
    labelled: pd.DataFrame
    station_list: list[str]
    flat: pd.DataFrame
    client_manifest: dict[str, object]


# --- small shared helpers ------------------------------------------------------------------------


def _require_listed_workbooks(paths: DataPaths, files: list[RawFile]) -> None:
    """Stop early, naming each file, when the workbooks differ from ``data/lrd-manifest.json``.

    Without this, one missing workbook would surface only as dozens of failed totals in the
    cleaning log. A clone with no manifest file skips the comparison (the count checks still
    run).

    Args:
        paths: Data paths (the manifest sits at ``<root>/data/lrd-manifest.json``).
        files: The workbooks found under the raw directory.

    Raises:
        IngestError: When a listed workbook is missing or renamed, or an unlisted one is present.
    """
    manifest_file = paths.root / MANIFEST_FILE
    if manifest_file.is_file():
        require_manifest_workbooks(files, json.loads(manifest_file.read_text()))


def _unknown_medicines_message(unknown: list[str], groups_file: Path) -> str:
    """Explain, for a non-programmer, what to do about medicines the groups file does not list.

    Args:
        unknown: Medicine names (from workbook file names) missing from the groups file.
        groups_file: The medicine groups file.

    Returns:
        The message: each name, then the two usual causes and their fixes.
    """
    lines = [f"{len(unknown)} medicine name(s) are not listed in {groups_file.name}:"]
    lines.extend(f"  - {name!r}" for name in unknown)
    lines.append(
        "The medicine name comes from the workbook's file name. If a file was renamed (for "
        'example " (1)" added by a second download), rename it back; if it is a new medicine, '
        f"add a row for it to {groups_file}."
    )
    return "\n".join(lines)


def _require_known_medicines(
    config: ResolvedConfig, paths: DataPaths, files: list[RawFile]
) -> None:
    """Stop before reading when a workbook's file name gives a medicine the groups file lacks.

    Without this, a renamed workbook is read in full and the build stops much later, at the
    feature stage.

    Args:
        config: Resolved config (``data.medicine_groups_file``).
        paths: Data paths.
        files: The workbooks found under the raw directory.

    Raises:
        IngestError: Naming each unknown medicine and what to do about it.
    """
    groups_file = paths.groups_file(config)
    known = set(load_groups(groups_file)["medicine"])
    unknown = sorted({raw.medicine for raw in files} - known)
    if unknown:
        raise IngestError(_unknown_medicines_message(unknown, groups_file))


def _require_filename_medicines(config: ResolvedConfig) -> None:
    """Refuse ``data.medicine_name_from: block_label``, which the pipeline does not implement.

    Plan 05 names each medicine from its file name; the block labels disagree with the file
    names in places (a block reads "Captopril 25mg" in the file named "Captorpil 25mg"), so a
    silent switch would change medicine names without anyone noticing.

    Args:
        config: Resolved config.

    Raises:
        IngestError: When the config asks for block-label names.
    """
    if config.data.medicine_name_from != "filename":
        raise IngestError(
            "data.medicine_name_from: block_label is not implemented; medicines are named from "
            "their file names (plan 05), so set it to filename"
        )


def _save(frame: pd.DataFrame, path: Path) -> int:
    """Write ``frame`` as Parquet (no index), creating the folder.

    Args:
        frame: Table to write.
        path: Target ``.parquet`` path.

    Returns:
        The row count, which ``run_stage`` stores in the manifest.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return len(frame)


def _read_json(path: Path) -> dict[str, object]:
    """Parse a JSON file that holds one object.

    Args:
        path: File to read.

    Returns:
        The parsed object.
    """
    return json.loads(path.read_text())


# --- public helpers ------------------------------------------------------------------------------


def load_groups(path: Path) -> pd.DataFrame:
    """``medicine_groups.csv``: medicine, display_name, group (plan 05, therapeutic groups).

    Args:
        path: The groups CSV.

    Returns:
        The table, every column read as text.

    Raises:
        ValueError: When any of the three columns is missing.
    """
    groups = pd.read_csv(path, dtype=str)
    missing = {"medicine", "display_name", "group"} - set(groups.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    return groups


def feature_hash(config: ResolvedConfig, groups_sha: str) -> str:
    """Short hash naming the feature files for this config.

    It covers the data, labels, features and splits config plus the groups file hash, so any
    change there gives new file names and the old feature files are left as they were.

    Args:
        config: Resolved run config.
        groups_sha: SHA-256 of ``medicine_groups.csv``.

    Returns:
        The first 12 hex characters of the config hash.
    """
    parts = (
        config.data.model_dump(),
        config.labels.model_dump(),
        config.features.model_dump(),
        config.splits.model_dump(),
        groups_sha,
    )
    # hash_config also salts with the code hash, so a code change renames the feature files.
    return hash_config(*parts)[:12]


# --- stage 1: ingest -----------------------------------------------------------------------------


def _ingest_stage(
    result: BuildResult,
    paths: DataPaths,
    files: list[RawFile],
    file_hashes: dict[str, str],
    expected_stations: int | None,
    force: bool,
) -> pd.DataFrame:
    """Stage 1: read every workbook block into ``cells.parquet`` (plan 05 section 1).

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        files: Workbooks found under the raw folder.
        file_hashes: Medicine to workbook SHA-256, the stage inputs.
        expected_stations: Stations every block must list (None skips the assert).
        force: Rerun even when fresh.

    Returns:
        The cells read back from disk.
    """
    cells_path = paths.interim / "cells.parquet"
    run_stage(
        result,
        "ingest",
        [cells_path],
        hash_config("ingest", expected_stations),
        file_hashes,
        force,
        lambda: _save(ingest(files, expected_stations), cells_path),
    )
    return pd.read_parquet(cells_path)


# --- stage 2: clean and relabel ------------------------------------------------------------------


def _cleaned_cells(cells: pd.DataFrame, config: ResolvedConfig, ids: pd.DataFrame) -> pd.DataFrame:
    """Clean the cells, relabel their years and flag the known artefacts (plan 05 sections 2, 3).

    Args:
        cells: Stage 1 cells.
        config: Resolved config (``data`` section).
        ids: Station name to stable station id, from ``station_ids``.

    Returns:
        The cleaned and relabelled cells, all years.
    """
    # Typed numerics first, then the year relabel table, then the Metformin and Telmisartan
    # artefact flags, which need the relabelled year and month.
    return flag_artefacts(relabel(clean(cells, config.data, ids), config.data), config.data)


def _write_clean(
    cells: pd.DataFrame, config: ResolvedConfig, clean_path: Path, ids_path: Path
) -> int:
    """Compute stage 2: write the station id table, then the cleaned cells.

    Args:
        cells: Stage 1 cells.
        config: Resolved config (``data`` section).
        clean_path: Where the cleaned cells go.
        ids_path: Where the station id table goes.

    Returns:
        Rows written to ``clean_path``.
    """
    # The ids are numbered from the distinct trimmed station names; empty name cells are skipped.
    ids = station_ids(cells["station_raw"].dropna())
    ids.to_csv(ids_path, index=False)
    return _save(_cleaned_cells(cells, config, ids), clean_path)


def _clean_stage(
    result: BuildResult,
    paths: DataPaths,
    prepared: PreparedCells,
    config: ResolvedConfig,
    force: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Stage 2: clean and relabel the cells (plan 05 sections 2 and 3).

    The corrections file is an input of this stage, so recording a correction reruns it and
    every stage after it.

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        prepared: Stage 1 cells with the recorded corrections applied.
        config: Resolved config.
        force: Rerun even when fresh.

    Returns:
        The relabelled cells and the station ids in ``station_ids.csv`` order.
    """
    clean_path, ids_path = paths.interim / "clean.parquet", paths.interim / "station_ids.csv"
    run_stage(
        result,
        "clean",
        [clean_path, ids_path],
        hash_config(config.data.model_dump()),
        {
            "cells": sha256_of(paths.interim / "cells.parquet"),
            "corrections": prepared.corrections_hash,
        },
        force,
        lambda: _write_clean(prepared.cells, config, clean_path, ids_path),
    )
    ids = pd.read_csv(ids_path, dtype=str)
    return pd.read_parquet(clean_path), ids["station_id"].tolist()


# --- stage 3: window -----------------------------------------------------------------------------


def _window_stage(
    result: BuildResult,
    paths: DataPaths,
    relabelled: pd.DataFrame,
    config: ResolvedConfig,
    force: bool,
) -> pd.DataFrame:
    """Stage 3: keep the rows inside ``data.window`` (plan 05 stage 4).

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        relabelled: Stage 2 cells.
        config: Resolved config.
        force: Rerun even when fresh.

    Returns:
        The window rows read back from disk.
    """
    window_path = paths.interim / "window.parquet"
    run_stage(
        result,
        "window",
        [window_path],
        hash_config(config.data.model_dump()),
        {"clean": sha256_of(paths.interim / "clean.parquet")},
        force,
        lambda: _save(apply_window(relabelled, config.data.window), window_path),
    )
    return pd.read_parquet(window_path)


# --- stage 4: labels and splits ------------------------------------------------------------------


def _labelled_rows(window: pd.DataFrame, config: ResolvedConfig, months: list[str]) -> pd.DataFrame:
    """Demand labels (Ch3 Eq 3.1 to 3.4) and the split of each row's month.

    Args:
        window: Stage 3 window rows.
        config: Resolved config (``labels`` and ``splits`` sections).
        months: Every month of the window, in order.

    Returns:
        The window rows with ``y``, ``label_reason`` and ``split``.
    """
    frame = compute_labels(window, config.labels, months)
    # The split comes from the row's calendar month alone (plan 05 section 6).
    frame["split"] = assign_split(frame["period"], config.splits)
    return frame


def _write_label_settings(config: ResolvedConfig, path: Path) -> None:
    """Record the label, split and window settings a build used, for ``data report``.

    The report describes the build on disk, so it reads these settings back instead of taking
    them from its own config options (a report after an allocation build must say allocation).

    Args:
        config: Resolved config the labels were computed with.
        path: Where the JSON goes (``data/processed/label_settings.json``).
    """
    settings = {
        "labels": config.labels.model_dump(),
        "splits": config.splits.model_dump(),
        "window": list(config.data.window),
    }
    path.write_text(json.dumps(settings, indent=2, default=str) + "\n")


def _write_labels(
    window: pd.DataFrame,
    config: ResolvedConfig,
    months: list[str],
    labelled_path: Path,
    settings_path: Path,
) -> int:
    """Compute stage 4: label the window rows, then write the settings file and the labels.

    Args:
        window: Stage 3 window rows.
        config: Resolved config (``labels`` and ``splits`` sections).
        months: Every month of the window, in order.
        labelled_path: Where the labelled rows go.
        settings_path: Where the label settings go.

    Returns:
        Rows written to ``labelled_path``.
    """
    frame = _labelled_rows(window, config, months)
    _write_label_settings(config, settings_path)
    return _save(frame, labelled_path)


def _labels_stage(
    result: BuildResult,
    paths: DataPaths,
    window: pd.DataFrame,
    config: ResolvedConfig,
    months: list[str],
    force: bool,
) -> pd.DataFrame:
    """Stage 4: labels and splits (plan 05 sections 4 and 6).

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        window: Stage 3 window rows.
        config: Resolved config.
        months: Every month of the window, in order.
        force: Rerun even when fresh.

    Returns:
        The labelled rows read back from disk.
    """
    labelled_path = paths.processed / "labelled.parquet"
    settings_path = paths.processed / LABEL_SETTINGS_FILE
    run_stage(
        result,
        "labels",
        [labelled_path, settings_path],
        hash_config(config.labels.model_dump(), config.splits.model_dump(), months),
        {"window": sha256_of(paths.interim / "window.parquet")},
        force,
        lambda: _write_labels(window, config, months, labelled_path, settings_path),
    )
    return pd.read_parquet(labelled_path)


# --- stage 5: features ---------------------------------------------------------------------------


def _feature_spec(config: ResolvedConfig, paths: DataPaths) -> _FeatureSpec:
    """Load the therapeutic groups and name the feature files by the feature hash.

    The groups file is read on every build, skipped stages included, so a malformed file is
    always reported.

    Args:
        config: Resolved config.
        paths: Data paths.

    Returns:
        The groups, hash and output paths for the features stage.

    Raises:
        ValueError: From ``load_groups`` when the groups file lacks a column.
    """
    groups_path = paths.groups_file(config)
    groups = load_groups(groups_path)
    groups_sha = sha256_of(groups_path)
    fhash = feature_hash(config, groups_sha)
    return _FeatureSpec(
        groups_path=groups_path,
        groups_sha=groups_sha,
        group_map=dict(zip(groups["medicine"], groups["group"], strict=True)),
        fhash=fhash,
        flat=paths.processed / f"features_{fhash}.parquet",
        sequence=paths.processed / f"sequence_{fhash}.npz",
        meta=paths.processed / f"features_{fhash}.json",
    )


def _check_groups_cover(spec: _FeatureSpec, labelled: pd.DataFrame) -> None:
    """Refuse to build features when a medicine in the data has no therapeutic group.

    Args:
        spec: Feature spec (the groups, and the groups file name for the message).
        labelled: Stage 4 labelled rows.

    Raises:
        IngestError: When a medicine in the data is missing from the groups file.
    """
    unknown = sorted(set(labelled["medicine"]) - set(spec.group_map))
    if unknown:
        raise IngestError(_unknown_medicines_message(unknown, spec.groups_path))


def _feature_set(
    spec: _FeatureSpec, labelled: pd.DataFrame, config: ResolvedConfig, months: list[str]
) -> FeatureSet:
    """Build the flat and sequence views of the target rows (plan 05 section 5).

    Args:
        spec: Feature spec (the groups).
        labelled: Stage 4 labelled rows.
        config: Resolved config (``features`` section).
        months: Every month of the window, in order.

    Returns:
        The built feature set.
    """
    # The medicine list comes from the groups file, sorted, so the medicine columns keep one
    # order whatever the data holds.
    medicines = sorted(spec.group_map)
    return build_features(
        labelled, config.features, months, medicines, spec.group_map, is_target(labelled)
    )


def _feature_meta(
    spec: _FeatureSpec, features: FeatureSet, config: ResolvedConfig
) -> dict[str, object]:
    """The ``features_<hash>.json`` content: feature names, window and scaling.

    Args:
        spec: Feature spec (for the hash).
        features: Built feature set.
        config: Resolved config (``features.input_window``).

    Returns:
        The JSON-ready dictionary, in the key order written to disk.
    """
    return {
        "feature_hash": spec.fhash,
        "flat_features": features.flat_features,
        "sequence_step_features": list(SEQ_STEP_FIELDS),
        "static_features": features.static_features,
        "input_window": config.features.input_window,
        "scaling": features.scaling.name,
        "uses_pooled_statistics": features.scaling.uses_pooled_statistics,
        "rows": len(features.flat),
    }


def _write_sequence(path: Path, features: FeatureSet) -> None:
    """Write the sequence view (LSTM input) as ``sequence_<hash>.npz``.

    Args:
        path: Target ``.npz`` path.
        features: Built feature set.
    """
    # row_id ties every sequence row back to its flat row (plan 05 section 5, two views).
    np.savez_compressed(
        path,
        sequence=features.sequence,
        static=features.static,
        row_id=features.flat["row_id"].to_numpy(),
    )


def _write_feature_files(spec: _FeatureSpec, features: FeatureSet, config: ResolvedConfig) -> None:
    """Write the three feature files: flat Parquet, sequence NPZ and metadata JSON.

    Args:
        spec: Feature spec (output paths and hash).
        features: Built feature set.
        config: Resolved config (for the metadata).
    """
    features.flat.to_parquet(spec.flat, index=False)
    _write_sequence(spec.sequence, features)
    spec.meta.write_text(json.dumps(_feature_meta(spec, features, config), indent=2) + "\n")


def _write_features(
    spec: _FeatureSpec, labelled: pd.DataFrame, config: ResolvedConfig, months: list[str]
) -> int:
    """Compute stage 5: check the groups, build the features and write the three files.

    Args:
        spec: Feature spec (groups and output paths).
        labelled: Stage 4 labelled rows.
        config: Resolved config (``features`` section).
        months: Every month of the window, in order.

    Returns:
        Number of target rows in the flat view.

    Raises:
        ValueError: When a medicine in the data is missing from the groups file.
    """
    _check_groups_cover(spec, labelled)
    features = _feature_set(spec, labelled, config, months)
    _write_feature_files(spec, features, config)
    return len(features.flat)


def _features_stage(
    result: BuildResult,
    paths: DataPaths,
    spec: _FeatureSpec,
    labelled: pd.DataFrame,
    config: ResolvedConfig,
    months: list[str],
    force: bool,
) -> pd.DataFrame:
    """Stage 5: features (plan 05 section 5); the feature hash doubles as the config hash.

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        spec: Feature spec.
        labelled: Stage 4 labelled rows.
        config: Resolved config.
        months: Every month of the window, in order.
        force: Rerun even when fresh.

    Returns:
        The flat feature rows read back from disk.
    """
    run_stage(
        result,
        "features",
        spec.outputs,
        spec.fhash,
        {"labelled": sha256_of(paths.processed / "labelled.parquet"), "groups": spec.groups_sha},
        force,
        lambda: _write_features(spec, labelled, config, months),
    )
    return pd.read_parquet(spec.flat)


# --- stage 6: clients ----------------------------------------------------------------------------


def _write_client_sets(
    flat: pd.DataFrame, station_list: list[str], paths: DataPaths, fhash: str
) -> int:
    """Compute stage 6: write the station folders and the pooled sets.

    Args:
        flat: Stage 5 flat feature rows.
        station_list: Station ids.
        paths: Data paths.
        fhash: Feature hash, recorded in the clients manifest.

    Returns:
        The number of clients written.
    """
    manifest = write_clients(flat, station_list, paths.clients, fhash)
    return int(manifest["n_clients"])  # type: ignore[arg-type]


def _client_files(clients: Path, station_list: list[str]) -> list[Path]:
    """Every file the clients stage writes besides its manifest.

    Listing them as stage outputs means a deleted or edited client file makes the stage stale,
    so the next build rewrites it (T-DATA-16, T-DATA-19).

    Args:
        clients: The clients folder.
        station_list: Station ids.

    Returns:
        ``<station>/{train,val,test}.parquet`` for every station, then the two pooled sets.
    """
    station_files = [
        clients / station / f"{split}.parquet"
        for station in station_list
        for split in TARGET_SPLITS
    ]
    pooled = [clients / f"pooled_{split}.parquet" for split in ("val", "test")]
    return [*station_files, *pooled]


def _clients_stage(
    result: BuildResult,
    paths: DataPaths,
    spec: _FeatureSpec,
    flat: pd.DataFrame,
    station_list: list[str],
    force: bool,
) -> dict[str, object]:
    """Stage 6: per-station client datasets (plan 05 sections 6 to 8).

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        spec: Feature spec (hash and flat file).
        flat: Stage 5 flat feature rows.
        station_list: Station ids.
        force: Rerun even when fresh.

    Returns:
        The clients manifest read back from disk.
    """
    clients_manifest = paths.clients / "manifest.json"
    run_stage(
        result,
        "clients",
        [clients_manifest, *_client_files(paths.clients, station_list)],
        spec.fhash,
        {"features": sha256_of(spec.flat)},
        force,
        lambda: _write_client_sets(flat, station_list, paths, spec.fhash),
    )
    return _read_json(clients_manifest)


# --- checks and the cleaning log -----------------------------------------------------------------


def _run_checks(
    log: checks.CheckLog,
    config: ResolvedConfig,
    paths: DataPaths,
    stages: _StageOutputs,
    file_hashes: dict[str, str],
) -> None:
    """Run every data check (plan 05 stage 10) on the stage outputs and add them to ``log``.

    The raw check compares the workbook hashes with ``data/lrd-manifest.json`` when that file is
    present; otherwise it gets None and handles the missing manifest itself.

    Args:
        log: Check log to fill.
        config: Resolved config.
        paths: Data paths.
        stages: Outputs of every stage.
        file_hashes: Medicine to workbook SHA-256.
    """
    manifest_file = paths.root / MANIFEST_FILE
    lrd = _read_json(manifest_file) if manifest_file.is_file() else None
    checks.check_raw(log, stages.cells, file_hashes, lrd)
    checks.check_window(log, stages.relabelled, stages.window, config.data)
    tiers = station_tiers(stages.window, config)
    checks.check_tiers(log, tiers, tier_summary(tiers), config.data, config.tiers)
    checks.check_labels(log, stages.labelled, config.labels, config.data, stages.station_list)
    checks.check_clients(log, stages.client_manifest, stages.flat)


def _log_features(log: checks.CheckLog, meta_path: Path) -> None:
    """Add the feature shape and scaling lines to the log, read from ``features_<hash>.json``.

    Args:
        log: Check log to add to.
        meta_path: The feature metadata file.
    """
    meta = json.loads(meta_path.read_text())
    log.info(
        "features",
        "flat features / sequence steps x fields / static",
        f"{len(meta['flat_features'])} / {meta['input_window']} x "
        f"{len(meta['sequence_step_features'])} / {len(meta['static_features'])}",
    )
    # global_zscore pools statistics across stations, which plan 05 section 5 asks to flag.
    log.info(
        "features",
        "scaling",
        meta["scaling"],
        "uses statistics pooled across stations"
        if meta["uses_pooled_statistics"]
        else "no statistics pooled across stations",
    )


def _write_log(log: checks.CheckLog, paths: DataPaths) -> Path:
    """Write the cleaning log as Markdown and JSON under ``data/processed``.

    Args:
        log: Filled check log.
        paths: Data paths.

    Returns:
        The Markdown path.
    """
    md_path = paths.processed / "cleaning_log.md"
    log.to_markdown(md_path)
    log.to_json(paths.processed / "cleaning_log.json")
    return md_path


# --- build ---------------------------------------------------------------------------------------


def build(
    config: ResolvedConfig,
    root: Path,
    force: bool = False,
    expected_stations: int | None = 47,
    strict: bool = True,
) -> BuildResult:
    """Run the stage chain, then every check; raise when a check fails and ``strict``.

    Args:
        config: Resolved run config.
        root: Repository root.
        force: Rebuild every stage even when its manifest says it is fresh.
        expected_stations: Stations every block must list (None skips that assert).
        strict: Raise when any check failed; otherwise only record the failures.

    Returns:
        Which stages ran or were skipped, the check log, the feature hash and the main outputs.

    Raises:
        IngestError: When ``data.medicine_name_from`` is not ``filename``, the raw folder is
            missing or holds no workbook, or a block does not list ``expected_stations``
            stations.
        RelabelError: When a block header is not ``<Month> <year>`` (clean stage).
        DuplicateCellError: When the window holds the same cell twice (window stage).
        ClientError: When a station has no training rows (clients stage).
        ValueError: When a station name has no id, the groups file lacks a column or misses a
            medicine, or ``tiers.sizes`` does not cover the stations. ``RelabelError``,
            ``DuplicateCellError`` and ``ClientError`` are ``ValueError`` subclasses.
        CorrectionError: When the corrections file is malformed or a correction no longer
            matches the text of its cell.
        QualityError: When a header or station name cannot be read, a header names the wrong
            month, a station is listed twice in a block, or a correction's new value would
            itself be a slip.
        DataCheckError: When ``strict`` and any check failed (the log is written first).
    """
    paths = DataPaths.from_config(config, root)
    result = BuildResult()
    _require_filename_medicines(config)
    files = find_workbooks(paths.raw)
    _require_listed_workbooks(paths, files)
    _require_known_medicines(config, paths, files)
    stage_events.log_workbooks(files)
    file_hashes = {f.medicine: f.sha256 for f in files}
    months = months_between(*config.data.window)

    # Each stage reads its output back from disk, so a skipped stage feeds the next one the same
    # way a computed one does. It is also what each stage's event is counted from.
    cells = _ingest_stage(result, paths, files, file_hashes, expected_stations, force)
    stage_events.log_cells(cells)
    # Recorded corrections go in before cleaning; a cell that still needs a decision stops here.
    prepared = prepare_cells(cells, config, paths)
    stage_events.log_corrections(prepared)
    relabelled, station_list = _clean_stage(result, paths, prepared, config, force)
    stage_events.log_cleaned(relabelled)
    window = _window_stage(result, paths, relabelled, config, force)
    stage_events.log_window(relabelled, window, config)
    labelled = _labels_stage(result, paths, window, config, months, force)
    stage_events.log_labels(labelled, config)
    spec = _feature_spec(config, paths)
    result.feature_hash = spec.fhash
    flat = _features_stage(result, paths, spec, labelled, config, months, force)
    stage_events.log_features(labelled, flat, _read_json(spec.meta))
    client_manifest = _clients_stage(result, paths, spec, flat, station_list, force)
    stage_events.log_clients(flat, client_sizes(flat, station_list))

    # The checks run on every build, skipped stages included.
    stages = _StageOutputs(
        cells=cells,
        relabelled=relabelled,
        window=window,
        labelled=labelled,
        station_list=station_list,
        flat=flat,
        client_manifest=client_manifest,
    )
    _run_checks(result.log, config, paths, stages, file_hashes)
    relax_reference_checks(result.log, prepared)
    _log_features(result.log, spec.meta)
    groups = load_groups(paths.groups_file(config))
    summary = report_quality(prepared, window, groups, station_tiers(window, config), config, paths)
    log_quality(result.log, summary)
    stage_events.log_quality_summary(summary)
    stage_events.log_checks(result.log)
    result.outputs = {
        "cleaning_log": _write_log(result.log, paths),
        "features": spec.flat,
        "clients": paths.clients,
    }
    stage_events.log_build(result)
    if strict:
        result.log.raise_if_failed()
    return result
