"""Find the files of the last ``ambagai data build`` and refuse them when they cannot be trusted.

A run reads files that another command wrote, possibly weeks earlier. Four things can go wrong, and
each would give plausible but wrong results: the build was made with other settings, it was stopped
half way, a file was changed afterwards, or it ended with failed checks. :func:`find_prepared_data`
stops on every one of them and says what to do.

This module sits outside ``ambagai.data`` on purpose. That package's source code is part of the
build's own hash, so changing how a run *reads* the data does not force a rebuild.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ambagai.config.schema import ResolvedConfig
from ambagai.data.ingest import sha256_of
from ambagai.data.paths import DataPaths
from ambagai.data.pipeline import feature_hash

_REBUILD = "run `ambagai data build` with the same --config and --set data settings as this run"


class PreparedDataError(ValueError):
    """The prepared data is missing, stale or damaged; the message says what to run."""


@dataclass(frozen=True)
class PreparedFiles:
    """The files a run reads, all from one finished build.

    Attributes:
        feature_hash: names the build's data, label, feature and split settings.
        window: the records inside the study window, for the zero-allocation shares.
        meta: feature names and input window (``features_<hash>.json``).
        sequence: the LSTM view of every row (``sequence_<hash>.npz``).
        clients: the folder with one folder per station and the pooled sets.
        client_manifest: the station list and row counts.
        stage_manifests: the build's own record of every stage, in build order.
    """

    feature_hash: str
    window: Path
    meta: Path
    sequence: Path
    clients: Path
    client_manifest: Path
    stage_manifests: tuple[Path, ...]


def _stage_manifest(output: Path) -> Path:
    """Return where the build records the stage that wrote ``output`` first.

    Args:
        output: the stage's first output.

    Returns:
        ``<output>.manifest.json``.
    """
    return output.with_name(f"{output.name}.manifest.json")


def read_json(path: Path) -> dict[str, Any]:
    """Read one of the build's JSON files.

    Args:
        path: the file.

    Returns:
        Its content.

    Raises:
        PreparedDataError: when the file is missing or cut off.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PreparedDataError(
            f"prepared data not found: {path} is missing; {_REBUILD}"
        ) from error
    except ValueError as error:  # covers cut-off JSON and undecodable text
        raise PreparedDataError(f"{path} is not readable ({error}); {_REBUILD}") from error


def _check_settings(files: PreparedFiles) -> None:
    """Stop when the station files were built for other settings.

    Args:
        files: the files this run's settings point at.

    Raises:
        PreparedDataError: when the stored feature hash is another one.
    """
    built = read_json(files.client_manifest).get("feature_hash")
    if built != files.feature_hash:
        raise PreparedDataError(
            f"the prepared data was built with other settings or an older version of the data code "
            f"(built {built}, needed {files.feature_hash}); {_REBUILD}"
        )


def _for_a_message(manifest: Path, name: str, names: Iterable[str]) -> str:
    """Name a file of a stage, and a station's own file by the station's position.

    The message ends up in the run's log, where stations are positions and never ids.

    Args:
        manifest: the stage's manifest.
        name: the file as the manifest names it, for example ``BHS13/train.parquet``.
        names: every file of the stage.

    Returns:
        The path, or ``train.parquet of station 12 in <folder>`` with a word on how to count.
    """
    station, _, file = name.rpartition("/")
    if not station:
        return str(manifest.parent / name)
    position = sorted({other.rpartition("/")[0] for other in names} - {""}).index(station)
    return (
        f"{file} of station {position} (counted from 0 in the order of the folders) "
        f"in {manifest.parent}"
    )


def _check_unchanged(manifest: Path) -> None:
    """Stop when a file of one stage is missing or differs from what the build wrote.

    Args:
        manifest: the stage's manifest, whose folder holds the files it names.

    Raises:
        PreparedDataError: naming the first such file.
    """
    outputs = read_json(manifest)["outputs"]
    for name, expected in outputs.items():
        path = manifest.parent / name
        if not path.is_file():
            which = _for_a_message(manifest, name, outputs)
            raise PreparedDataError(f"prepared data not found: {which} is missing; {_REBUILD}")
        if sha256_of(path) != expected:
            which = _for_a_message(manifest, name, outputs)
            raise PreparedDataError(f"{which} changed after the build wrote it; {_REBUILD}")


def _check_linked(earlier: Path, later: Path) -> None:
    """Stop when a stage was not computed from the current files of the stage before it.

    A build that was stopped half way leaves new files from the first stages beside old files from
    the later ones. Each stage records the hash of what it read, so the gap shows here.

    Args:
        earlier: manifest of the earlier stage.
        later: manifest of the stage that read its first output.

    Raises:
        PreparedDataError: when the later stage read another version.
    """
    first_output = next(iter(read_json(earlier)["outputs"].values()))
    if first_output not in read_json(later)["inputs"].values():
        raise PreparedDataError(
            f"the last build stopped half way: {later.name} was made from an older version of the "
            f"files in {earlier.name}; {_REBUILD}"
        )


def _check_passed(cleaning_log: Path) -> None:
    """Stop when the last build ended with failed data checks.

    Args:
        cleaning_log: ``cleaning_log.json``.

    Raises:
        PreparedDataError: with the number of failed checks.
    """
    failed = read_json(cleaning_log)["counts"]["fail"]
    if failed:
        raise PreparedDataError(
            f"the last `ambagai data build` ended with {failed} failed checks; "
            f"see {cleaning_log.with_suffix('.md')}"
        )


def _locate(config: ResolvedConfig, paths: DataPaths) -> PreparedFiles:
    """Name the files the build writes for this config, without opening them.

    Args:
        config: the resolved run config.
        paths: the data folders.

    Returns:
        The paths, which may not exist.

    Raises:
        PreparedDataError: when the medicine groups file is missing.
    """
    groups = paths.groups_file(config)
    if not groups.is_file():
        raise PreparedDataError(f"data.medicine_groups_file not found: {groups}")
    fhash = feature_hash(config, sha256_of(groups))
    window = paths.interim / "window.parquet"
    labelled = paths.processed / "labelled.parquet"
    flat = paths.processed / f"features_{fhash}.parquet"
    client_manifest = paths.clients / "manifest.json"
    stages = (window, labelled, flat, client_manifest)
    return PreparedFiles(
        feature_hash=fhash,
        window=window,
        meta=paths.processed / f"features_{fhash}.json",
        sequence=paths.processed / f"sequence_{fhash}.npz",
        clients=paths.clients,
        client_manifest=client_manifest,
        stage_manifests=tuple(_stage_manifest(output) for output in stages),
    )


def find_prepared_data(config: ResolvedConfig, root: Path) -> PreparedFiles:
    """Locate the prepared data for this config and check that one finished build wrote all of it.

    Args:
        config: the resolved run config.
        root: the repository root.

    Returns:
        The files, ready to read.

    Raises:
        PreparedDataError: when a file is missing, changed, from another build or from a build
            with failed checks.
    """
    paths = DataPaths.from_config(config, root)
    files = _locate(config, paths)
    # The settings come first: that message helps most when a run simply uses another variant.
    _check_settings(files)
    for manifest in files.stage_manifests:
        _check_unchanged(manifest)
    for earlier, later in zip(files.stage_manifests, files.stage_manifests[1:], strict=False):
        _check_linked(earlier, later)
    _check_passed(paths.processed / "cleaning_log.json")
    return files
