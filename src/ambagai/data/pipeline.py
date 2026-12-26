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
"""

from __future__ import annotations

import hashlib
import json
from typing import Any
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.availability.tiers import assign_tiers_by_records, tier_summary, zero_allocation_shares
from ambagai.config.schema import ResolvedConfig
from ambagai.data import checks
from ambagai.data.characterize import characterize, class_shares
from ambagai.data.clean import clean, flag_artefacts, station_ids
from ambagai.data.clients import write_clients
from ambagai.data.features import SEQ_STEP_FIELDS, FeatureSet, build_features
from ambagai.data.ingest import IngestError, RawFile, find_workbooks, ingest, sha256_of
from ambagai.data.labels import compute_labels
from ambagai.data.relabel import relabel
from ambagai.data.splits import TARGET_SPLITS, assign_split, is_target
from ambagai.data.window import apply_window, months_between

MANIFEST_FILE = "data/lrd-manifest.json"
LABEL_SETTINGS_FILE = "label_settings.json"
STAGE_VERSION = "m1-1"


@dataclass(frozen=True)
class DataPaths:
    """Every path the data stages read or write, anchored at the repository root.

    Attributes:
        root: Repository root; every relative path in the config is read against it.
        raw: Folder that holds the partner workbooks (``data.raw_dir``).
    """

    root: Path
    raw: Path

    @classmethod
    def from_config(cls, config: ResolvedConfig, root: Path) -> DataPaths:
        """Build the paths for ``config``, resolving a relative ``data.raw_dir`` under ``root``.

        Args:
            config: Resolved run config; only ``data.raw_dir`` is read here.
            root: Repository root.

        Returns:
            The paths object for this build or report.
        """
        raw = Path(config.data.raw_dir)
        return cls(root=root, raw=raw if raw.is_absolute() else root / raw)

    @property
    def interim(self) -> Path:
        """``data/interim``: outputs of ingest, clean and window."""
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        """``data/processed``: labels, features, clients and the cleaning log."""
        return self.root / "data" / "processed"

    @property
    def clients(self) -> Path:
        """``data/processed/clients``: one folder per station plus the pooled sets."""
        return self.processed / "clients"

    @property
    def tables(self) -> Path:
        """``results/tables``: where ``data report`` writes T-data-1 to T-data-3."""
        return self.root / "results" / "tables"

    def groups_file(self, config: ResolvedConfig) -> Path:
        """Path of ``medicine_groups.csv`` (``data.medicine_groups_file``), relative to ``root``.

        Args:
            config: Resolved run config.

        Returns:
            The configured path, joined to ``root`` when it is relative.
        """
        path = Path(config.data.medicine_groups_file)
        return path if path.is_absolute() else self.root / path


@dataclass
class BuildResult:
    """What ``data build`` did.

    Attributes:
        ran: Stages that were computed, in chain order.
        skipped: Stages whose manifest showed nothing changed, in chain order.
        log: Every check and info line written to the cleaning log.
        feature_hash: Short hash that names the feature files of this config.
        outputs: Main output paths (cleaning log, flat features, clients folder).
    """

    ran: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    log: checks.CheckLog = field(default_factory=checks.CheckLog)
    feature_hash: str = ""
    outputs: dict[str, Path] = field(default_factory=dict)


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


# --- hashing and manifests -----------------------------------------------------------------------


def code_hash() -> str:
    """Hash of the data package's source files (and the tier code it uses).

    Every ``*.py`` file of ``ambagai.data`` (sorted by name) plus ``availability/tiers.py`` is fed
    into one SHA-256, file name then bytes, so any code change gives a new hash and every stage
    rebuilds.

    Returns:
        The hex digest.
    """
    package = Path(__file__).resolve().parent
    files = [*sorted(package.glob("*.py")), package.parent / "availability" / "tiers.py"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _config_hash(*parts: object) -> str:
    """Hash of a stage's config parts, salted with the stage version and the code hash.

    The hashed text is::

        "<STAGE_VERSION>:<code_hash()>:<parts as JSON with sorted keys>"

    so a stage reruns when its config, the data package code or ``STAGE_VERSION`` changes.
    ``code_hash`` is looked up at call time on purpose: the tests monkeypatch the module-level
    name to fake a code change.

    Args:
        *parts: JSON-serialisable config pieces (other values go through ``str``).

    Returns:
        The hex digest.
    """
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(f"{STAGE_VERSION}:{code_hash()}:{text}".encode()).hexdigest()


def _manifest_path(output: Path) -> Path:
    """``<output>.manifest.json`` beside a stage's first output.

    Args:
        output: The stage's first output path.

    Returns:
        The manifest path.
    """
    return output.with_name(f"{output.name}.manifest.json")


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


def _output_key(output: Path, first: Path) -> str:
    """Name an output in the manifest by its path relative to the first output's folder.

    Outputs in the same folder keep their bare file name (``clean.parquet``); the client files
    get ``BHS01/train.parquet`` and so on, so the 47 ``train.parquet`` files do not collide.

    Args:
        output: One output path.
        first: The stage's first output, whose folder holds the manifest.

    Returns:
        The manifest key for ``output``.
    """
    return output.relative_to(first.parent).as_posix()


def _fresh(outputs: list[Path], config_hash: str, inputs: dict[str, str]) -> bool:
    """Whether a stage can be skipped because nothing it depends on changed.

    A stage is fresh when its manifest and every output exist, the stored config hash and input
    hashes equal the current ones, and every output file still has the hash stored for it
    (folders, such as the clients folder, are not hashed).

    Args:
        outputs: The stage's outputs; the first one carries the manifest.
        config_hash: Current config hash of the stage.
        inputs: Current input name to SHA-256.

    Returns:
        True when the stage is up to date.
    """
    manifest = _manifest_path(outputs[0])
    if not manifest.is_file() or not all(p.exists() for p in outputs):
        return False
    stored = json.loads(manifest.read_text())
    if stored.get("config_hash") != config_hash or stored.get("inputs") != inputs:
        return False
    hashes = stored.get("outputs", {})
    return all(
        hashes.get(_output_key(p, outputs[0])) == sha256_of(p) for p in outputs if p.is_file()
    )


def _write_manifest(
    stage: str, outputs: list[Path], config_hash: str, inputs: dict[str, str], rows: int
) -> None:
    """Write the stage manifest: stage name, rows, config hash, input and output hashes.

    Args:
        stage: Stage name as listed in ``BuildResult.ran``.
        outputs: The stage's outputs; the first one names the manifest file.
        config_hash: Config hash the stage ran with.
        inputs: Input name to SHA-256.
        rows: Row count the stage reported.
    """
    payload = {
        "stage": stage,
        "rows": rows,
        "config_hash": config_hash,
        "inputs": inputs,
        "outputs": {_output_key(p, outputs[0]): sha256_of(p) for p in outputs if p.is_file()},
    }
    _manifest_path(outputs[0]).write_text(json.dumps(payload, indent=2) + "\n")


def _run(
    result: BuildResult,
    stage: str,
    outputs: list[Path],
    config_hash: str,
    inputs: dict[str, str],
    force: bool,
    compute: Callable[[], int],
) -> None:
    """Run one stage unless it is fresh, then record it as ran or skipped.

    Args:
        result: Build result; ``stage`` is appended to ``ran`` or ``skipped``.
        stage: Stage name.
        outputs: The stage's outputs; the first one's folder is created before ``compute``.
        config_hash: Config hash of the stage.
        inputs: Input name to SHA-256.
        force: Rerun even when the stage is fresh.
        compute: Writes the outputs and returns the row count for the manifest.
    """
    if not force and _fresh(outputs, config_hash, inputs):
        result.skipped.append(stage)
        return
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    rows = compute()
    _write_manifest(stage, outputs, config_hash, inputs, rows)
    result.ran.append(stage)


def _save(frame: pd.DataFrame, path: Path) -> int:
    """Write ``frame`` as Parquet (no index), creating the folder.

    Args:
        frame: Table to write.
        path: Target ``.parquet`` path.

    Returns:
        The row count, which ``_run`` stores in the manifest.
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


def _tiers(window: pd.DataFrame, config: ResolvedConfig) -> pd.DataFrame:
    """Availability tiers by zero-allocation share (Ch3 3.3.4), shared by build and report.

    Args:
        window: Stage 3 window rows.
        config: Resolved config; ``tiers.sizes`` gives the station count per tier.

    Returns:
        One row per station with its zero-allocation share and tier.
    """
    return assign_tiers_by_records(zero_allocation_shares(window), config.tiers.sizes)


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
    return _config_hash(*parts)[:12]


# --- build: one helper per stage -----------------------------------------------------------------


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
    _run(
        result,
        "ingest",
        [cells_path],
        _config_hash("ingest", expected_stations),
        file_hashes,
        force,
        lambda: _save(ingest(files, expected_stations), cells_path),
    )
    return pd.read_parquet(cells_path)


def _clean_cells(
    cells: pd.DataFrame, config: ResolvedConfig, clean_path: Path, ids_path: Path
) -> int:
    """Compute stage 2: station ids, then clean, relabel years and flag artefacts.

    Args:
        cells: Stage 1 cells.
        config: Resolved config (``data`` section).
        clean_path: Where the cleaned cells go.
        ids_path: Where the station id table goes.

    Returns:
        Rows written to ``clean_path``.
    """
    ids = station_ids(cells["station_raw"].dropna())
    ids.to_csv(ids_path, index=False)
    # Plan 05 sections 2 and 3: typed numerics first, then the year relabel table, then the
    # Metformin and Telmisartan artefact flags, which need the relabelled year and month.
    frame = flag_artefacts(relabel(clean(cells, config.data, ids), config.data), config.data)
    return _save(frame, clean_path)


def _clean_stage(
    result: BuildResult, paths: DataPaths, cells: pd.DataFrame, config: ResolvedConfig, force: bool
) -> tuple[pd.DataFrame, list[str]]:
    """Stage 2: clean and relabel the cells (plan 05 sections 2 and 3).

    Args:
        result: Build result to record the stage in.
        paths: Data paths.
        cells: Stage 1 cells.
        config: Resolved config.
        force: Rerun even when fresh.

    Returns:
        The relabelled cells and the station ids in ``station_ids.csv`` order.
    """
    clean_path, ids_path = paths.interim / "clean.parquet", paths.interim / "station_ids.csv"
    _run(
        result,
        "clean",
        [clean_path, ids_path],
        _config_hash(config.data.model_dump()),
        {"cells": sha256_of(paths.interim / "cells.parquet")},
        force,
        lambda: _clean_cells(cells, config, clean_path, ids_path),
    )
    ids = pd.read_csv(ids_path, dtype=str)
    return pd.read_parquet(clean_path), ids["station_id"].tolist()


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
    _run(
        result,
        "window",
        [window_path],
        _config_hash(config.data.model_dump()),
        {"clean": sha256_of(paths.interim / "clean.parquet")},
        force,
        lambda: _save(apply_window(relabelled, config.data.window), window_path),
    )
    return pd.read_parquet(window_path)


def _label_window(
    window: pd.DataFrame, config: ResolvedConfig, months: list[str], labelled_path: Path
) -> int:
    """Compute stage 4: demand labels (Ch3 Eq 3.1 to 3.4) and the split of each month.

    Args:
        window: Stage 3 window rows.
        config: Resolved config (``labels`` and ``splits`` sections).
        months: Every month of the window, in order.
        labelled_path: Where the labelled rows go.

    Returns:
        Rows written.
    """
    frame = compute_labels(window, config.labels, months)
    frame["split"] = assign_split(frame["period"], config.splits)
    _write_label_settings(config, labelled_path.with_name(LABEL_SETTINGS_FILE))
    return _save(frame, labelled_path)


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
    _run(
        result,
        "labels",
        [labelled_path, paths.processed / LABEL_SETTINGS_FILE],
        _config_hash(config.labels.model_dump(), config.splits.model_dump(), months),
        {"window": sha256_of(paths.interim / "window.parquet")},
        force,
        lambda: _label_window(window, config, months, labelled_path),
    )
    return pd.read_parquet(labelled_path)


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


def _write_features(
    spec: _FeatureSpec, labelled: pd.DataFrame, config: ResolvedConfig, months: list[str]
) -> int:
    """Compute stage 5: build the flat and sequence views and write the three feature files.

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
    medicines = sorted(spec.group_map)
    unknown = sorted(set(labelled["medicine"]) - set(medicines))
    if unknown:
        raise ValueError(f"medicines missing from {spec.groups_path.name}: {unknown}")
    features = build_features(
        labelled, config.features, months, medicines, spec.group_map, is_target(labelled)
    )
    features.flat.to_parquet(spec.flat, index=False)
    # row_id ties every sequence row back to its flat row (plan 05 section 5, two views).
    np.savez_compressed(
        spec.sequence,
        sequence=features.sequence,
        static=features.static,
        row_id=features.flat["row_id"].to_numpy(),
    )
    spec.meta.write_text(json.dumps(_feature_meta(spec, features, config), indent=2) + "\n")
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
    _run(
        result,
        "features",
        spec.outputs,
        spec.fhash,
        {"labelled": sha256_of(paths.processed / "labelled.parquet"), "groups": spec.groups_sha},
        force,
        lambda: _write_features(spec, labelled, config, months),
    )
    return pd.read_parquet(spec.flat)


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
    _run(
        result,
        "clients",
        [clients_manifest, *_client_files(paths.clients, station_list)],
        spec.fhash,
        {"features": sha256_of(spec.flat)},
        force,
        lambda: _write_client_sets(flat, station_list, paths, spec.fhash),
    )
    return _read_json(clients_manifest)


# --- build: checks and the cleaning log ----------------------------------------------------------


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
    tiers = _tiers(stages.window, config)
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
        DataCheckError: When ``strict`` and any check failed (the log is written first).
        ValueError: When the groups file lacks a column or misses a medicine.
    """
    paths = DataPaths.from_config(config, root)
    result = BuildResult()
    _require_filename_medicines(config)
    files = find_workbooks(paths.raw)
    file_hashes = {f.medicine: f.sha256 for f in files}
    months = months_between(*config.data.window)

    # Each stage reads its output back from disk, so a skipped stage feeds the next one the same
    # way a computed one does.
    cells = _ingest_stage(result, paths, files, file_hashes, expected_stations, force)
    relabelled, station_list = _clean_stage(result, paths, cells, config, force)
    window = _window_stage(result, paths, relabelled, config, force)
    labelled = _labels_stage(result, paths, window, config, months, force)
    spec = _feature_spec(config, paths)
    result.feature_hash = spec.fhash
    flat = _features_stage(result, paths, spec, labelled, config, months, force)
    client_manifest = _clients_stage(result, paths, spec, flat, station_list, force)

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
    _log_features(result.log, spec.meta)
    result.outputs = {
        "cleaning_log": _write_log(result.log, paths),
        "features": spec.flat,
        "clients": paths.clients,
    }
    if strict:
        result.log.raise_if_failed()
    return result


# --- report --------------------------------------------------------------------------------------


class ReportError(RuntimeError):
    """``data report`` was run before ``data build``."""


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
    labelled_path = paths.processed / "labelled.parquet"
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
    return characterize(labelled, _tiers(window, config))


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
    return {name: _write_table(paths.tables, name, frame, title) for name, frame, title in tables}
