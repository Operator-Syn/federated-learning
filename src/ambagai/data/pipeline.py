"""``ambagai data build`` and ``ambagai data report``: the M1 stage chain (plan chapter 05).

Stages and outputs (all git-ignored)::

    1 ingest    data/interim/cells.parquet
    2 clean     data/interim/clean.parquet, data/interim/station_ids.csv  (clean + relabel)
    3 window    data/interim/window.parquet
    4 labels    data/processed/labelled.parquet                           (labels + split)
    5 features  data/processed/features_<hash>.parquet, sequence_<hash>.npz, features_<hash>.json
    6 clients   data/processed/clients/                                   (47 folders + pooled)
    checks      data/processed/cleaning_log.md and cleaning_log.json

Each stage writes a ``<stage>.manifest.json`` beside its output with the row count, a hash of the
config it used (which also covers the source code of the data package, so a code change rebuilds)
and hashes of its inputs and outputs. When none of these changed the stage is skipped and its output is read back (``--force`` rebuilds everything). The checks run on every
build, skipped stages included, so the cleaning log always describes the files on disk.

``data report`` reads the processed data and writes T-data-1, T-data-2 and T-data-3 (the client
characterization) as CSV and Markdown under ``results/tables/``, which is git-ignored because every
table there is derived from partner records.
"""

from __future__ import annotations

import hashlib
import json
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
from ambagai.data.features import build_features
from ambagai.data.ingest import find_workbooks, ingest
from ambagai.data.labels import compute_labels
from ambagai.data.relabel import relabel
from ambagai.data.splits import assign_split, is_target
from ambagai.data.window import apply_window, months_between

MANIFEST_FILE = "data/lrd-manifest.json"
STAGE_VERSION = "m1-1"


@dataclass(frozen=True)
class DataPaths:
    """Every path the data stages read or write, anchored at the repository root."""

    root: Path
    raw: Path

    @classmethod
    def from_config(cls, config: ResolvedConfig, root: Path) -> DataPaths:
        raw = Path(config.data.raw_dir)
        return cls(root=root, raw=raw if raw.is_absolute() else root / raw)

    @property
    def interim(self) -> Path:
        return self.root / "data" / "interim"

    @property
    def processed(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def clients(self) -> Path:
        return self.processed / "clients"

    @property
    def tables(self) -> Path:
        return self.root / "results" / "tables"

    def groups_file(self, config: ResolvedConfig) -> Path:
        path = Path(config.data.medicine_groups_file)
        return path if path.is_absolute() else self.root / path


@dataclass
class BuildResult:
    """What ``data build`` did."""

    ran: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    log: checks.CheckLog = field(default_factory=checks.CheckLog)
    feature_hash: str = ""
    outputs: dict[str, Path] = field(default_factory=dict)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def code_hash() -> str:
    """Hash of the data package's source files (and the tier code it uses)."""
    package = Path(__file__).resolve().parent
    files = [*sorted(package.glob("*.py")), package.parent / "availability" / "tiers.py"]
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _config_hash(*parts: object) -> str:
    text = json.dumps(parts, sort_keys=True, default=str)
    return hashlib.sha256(f"{STAGE_VERSION}:{code_hash()}:{text}".encode()).hexdigest()


def _manifest_path(output: Path) -> Path:
    return output.with_name(f"{output.name}.manifest.json")


def _fresh(outputs: list[Path], config_hash: str, inputs: dict[str, str]) -> bool:
    manifest = _manifest_path(outputs[0])
    if not manifest.is_file() or not all(p.exists() for p in outputs):
        return False
    stored = json.loads(manifest.read_text())
    if stored.get("config_hash") != config_hash or stored.get("inputs") != inputs:
        return False
    hashes = stored.get("outputs", {})
    return all(hashes.get(p.name) == _sha(p) for p in outputs if p.is_file())


def _write_manifest(stage: str, outputs: list[Path], config_hash: str, inputs: dict[str, str],
                    rows: int) -> None:
    payload = {
        "stage": stage,
        "rows": rows,
        "config_hash": config_hash,
        "inputs": inputs,
        "outputs": {p.name: _sha(p) for p in outputs if p.is_file()},
    }
    _manifest_path(outputs[0]).write_text(json.dumps(payload, indent=2) + "\n")


def _run(result: BuildResult, stage: str, outputs: list[Path], config_hash: str,
         inputs: dict[str, str], force: bool, compute: Callable[[], int]) -> None:
    if not force and _fresh(outputs, config_hash, inputs):
        result.skipped.append(stage)
        return
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    rows = compute()
    _write_manifest(stage, outputs, config_hash, inputs, rows)
    result.ran.append(stage)


def load_groups(path: Path) -> pd.DataFrame:
    """``medicine_groups.csv``: medicine, display_name, group (plan 05, therapeutic groups)."""
    groups = pd.read_csv(path, dtype=str)
    missing = {"medicine", "display_name", "group"} - set(groups.columns)
    if missing:
        raise ValueError(f"{path} lacks columns {sorted(missing)}")
    return groups


def feature_hash(config: ResolvedConfig, groups_sha: str) -> str:
    """Short hash naming the feature files for this config."""
    parts = (config.data.model_dump(), config.labels.model_dump(), config.features.model_dump(),
             config.splits.model_dump(), groups_sha)
    return _config_hash(*parts)[:12]


def build(config: ResolvedConfig, root: Path, force: bool = False,
          expected_stations: int | None = 47, strict: bool = True) -> BuildResult:
    """Run the stage chain, then every check; raise when a check fails and ``strict``."""
    paths = DataPaths.from_config(config, root)
    result = BuildResult()
    log = result.log
    files = find_workbooks(paths.raw)
    file_hashes = {f.medicine: f.sha256 for f in files}
    months = months_between(*config.data.window)

    cells_path = paths.interim / "cells.parquet"
    _run(result, "ingest", [cells_path], _config_hash("ingest", expected_stations), file_hashes,
         force, lambda: _save(ingest(files, expected_stations), cells_path))
    cells = pd.read_parquet(cells_path)

    clean_path, ids_path = paths.interim / "clean.parquet", paths.interim / "station_ids.csv"

    def do_clean() -> int:
        ids = station_ids(cells["station_raw"].dropna())
        ids.to_csv(ids_path, index=False)
        frame = flag_artefacts(relabel(clean(cells, config.data, ids), config.data), config.data)
        return _save(frame, clean_path)

    _run(result, "clean", [clean_path, ids_path], _config_hash(config.data.model_dump()),
         {"cells": _sha(cells_path)}, force, do_clean)
    relabelled = pd.read_parquet(clean_path)
    ids = pd.read_csv(ids_path, dtype=str)
    station_list = ids["station_id"].tolist()

    window_path = paths.interim / "window.parquet"
    _run(result, "window", [window_path], _config_hash(config.data.model_dump()),
         {"clean": _sha(clean_path)}, force,
         lambda: _save(apply_window(relabelled, config.data.window), window_path))
    window = pd.read_parquet(window_path)

    labelled_path = paths.processed / "labelled.parquet"

    def do_labels() -> int:
        frame = compute_labels(window, config.labels, months)
        frame["split"] = assign_split(frame["period"], config.splits)
        return _save(frame, labelled_path)

    _run(result, "labels", [labelled_path],
         _config_hash(config.labels.model_dump(), config.splits.model_dump(), months),
         {"window": _sha(window_path)}, force, do_labels)
    labelled = pd.read_parquet(labelled_path)

    groups_path = paths.groups_file(config)
    groups = load_groups(groups_path)
    group_map = dict(zip(groups["medicine"], groups["group"], strict=True))
    fhash = feature_hash(config, _sha(groups_path))
    result.feature_hash = fhash
    flat_path = paths.processed / f"features_{fhash}.parquet"
    seq_path = paths.processed / f"sequence_{fhash}.npz"
    meta_path = paths.processed / f"features_{fhash}.json"

    def do_features() -> int:
        medicines = sorted(group_map)
        unknown = sorted(set(labelled["medicine"]) - set(medicines))
        if unknown:
            raise ValueError(f"medicines missing from {groups_path.name}: {unknown}")
        features = build_features(labelled, config.features, months, medicines, group_map,
                                  is_target(labelled))
        features.flat.to_parquet(flat_path, index=False)
        np.savez_compressed(seq_path, sequence=features.sequence, static=features.static,
                            row_id=features.flat["row_id"].to_numpy())
        meta = {
            "feature_hash": fhash,
            "flat_features": features.flat_features,
            "sequence_step_features": list(_seq_fields()),
            "static_features": features.static_features,
            "input_window": config.features.input_window,
            "scaling": features.scaling.name,
            "uses_pooled_statistics": features.scaling.uses_pooled_statistics,
            "rows": len(features.flat),
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
        return len(features.flat)

    _run(result, "features", [flat_path, seq_path, meta_path], fhash,
         {"labelled": _sha(labelled_path), "groups": _sha(groups_path)}, force, do_features)
    flat = pd.read_parquet(flat_path)

    clients_manifest = paths.clients / "manifest.json"

    def do_clients() -> int:
        manifest = write_clients(flat, station_list, paths.clients, fhash)
        return int(manifest["n_clients"])  # type: ignore[arg-type]

    _run(result, "clients", [clients_manifest], fhash, {"features": _sha(flat_path)}, force,
         do_clients)
    client_manifest = json.loads(clients_manifest.read_text())

    # checks (always)
    manifest_file = paths.root / MANIFEST_FILE
    lrd = json.loads(manifest_file.read_text()) if manifest_file.is_file() else None
    checks.check_raw(log, cells, file_hashes, lrd)
    checks.check_window(log, relabelled, window, config.data)
    tiers = assign_tiers_by_records(zero_allocation_shares(window), config.tiers.sizes)
    checks.check_tiers(log, tiers, tier_summary(tiers), config.data, config.tiers)
    checks.check_labels(log, labelled, config.labels, config.data, station_list)
    checks.check_clients(log, client_manifest, flat)
    meta = json.loads(meta_path.read_text())
    log.info("features", "flat features / sequence steps x fields / static",
             f"{len(meta['flat_features'])} / {meta['input_window']} x "
             f"{len(meta['sequence_step_features'])} / {len(meta['static_features'])}")
    log.info("features", "scaling", meta["scaling"],
             "uses statistics pooled across stations" if meta["uses_pooled_statistics"] else
             "no statistics pooled across stations")
    log.to_markdown(paths.processed / "cleaning_log.md")
    log.to_json(paths.processed / "cleaning_log.json")
    result.outputs = {"cleaning_log": paths.processed / "cleaning_log.md",
                      "features": flat_path, "clients": paths.clients}
    if strict:
        log.raise_if_failed()
    return result


def _seq_fields() -> tuple[str, ...]:
    from ambagai.data.features import SEQ_STEP_FIELDS

    return SEQ_STEP_FIELDS


def _save(frame: pd.DataFrame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)
    return len(frame)


class ReportError(RuntimeError):
    """``data report`` was run before ``data build``."""


def report(config: ResolvedConfig, root: Path) -> dict[str, Path]:
    """Write T-data-1, T-data-2 and T-data-3 as CSV and Markdown; return their paths."""
    paths = DataPaths.from_config(config, root)
    labelled_path = paths.processed / "labelled.parquet"
    window_path = paths.interim / "window.parquet"
    if not labelled_path.is_file() or not window_path.is_file():
        raise ReportError("no processed data yet: run `ambagai data build` first")
    labelled = pd.read_parquet(labelled_path)
    window = pd.read_parquet(window_path)
    tiers = assign_tiers_by_records(zero_allocation_shares(window), config.tiers.sizes)
    counts = checks.window_counts(window)
    shares = class_shares(labelled)
    summary_rows = [
        ("Medicines (workbooks)", counts["medicines"]),
        ("Barangay health stations", counts["stations"]),
        ("Months in the window", labelled["period"].nunique()),
        ("Window", f"{config.data.window[0]} to {config.data.window[1]}"),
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
        ("Label series", config.labels.series),
        ("Positive months needed in the previous 12", config.labels.min_positive_history),
        ("Cut-offs (lower, upper) x median", f"{config.labels.lower_ratio}, "
                                             f"{config.labels.upper_ratio}"),
    ]
    for row in shares.itertuples():
        summary_rows.append((f"Labelled months, {row.split}", row.labelled))
    summary = pd.DataFrame(summary_rows, columns=["item", "value"])
    summary["value"] = summary["value"].astype(str)
    table3 = characterize(labelled, tiers)
    paths.tables.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, frame, title in (
        ("t_data_1_dataset_summary", summary, "T-data-1 Prepared dataset summary"),
        ("t_data_2_class_shares", shares, "T-data-2 Class shares and excluded months per split"),
        ("client_characterization", table3, "T-data-3 Client characterization (47 stations)"),
    ):
        csv_path = paths.tables / f"{name}.csv"
        md_path = paths.tables / f"{name}.md"
        frame.to_csv(csv_path, index=False)
        md_path.write_text(f"# {title}\n\n{frame.to_markdown(index=False, floatfmt='.3f')}\n")
        written[name] = md_path
    return written
