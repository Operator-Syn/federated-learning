"""Prepared data for every run of a plan, also when its runs need different data.

``ambagai data build`` keeps one variant in ``data/processed``: one input window, one label rule. A
tuning grid with two input windows needs two at the same time. The variant that is built there is
read from there. Every other one gets a folder of its own, built when it is needed first::

    data/variants/<feature hash>/data/raw/         a copy of the workbooks
                                /data/interim/
                                /data/processed/

It has the same layout as the repository, so a run reads it with the same code. The folder is
git-ignored like the rest of the data, and can be deleted at any time.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, sleep

from ambagai.config.schema import ResolvedConfig
from ambagai.data.ingest import sha256_of
from ambagai.data.paths import MANIFEST_FILE, DataPaths
from ambagai.data.pipeline import build, feature_hash
from ambagai.experiments.planner import Job, PlanError
from ambagai.logging.command_log import command_log
from ambagai.logging.events import log_event
from ambagai.logging.file_lock import FileLock, LockTakenError
from ambagai.training.prepared import PreparedDataError, find_prepared_data, read_json

_LOG = logging.getLogger(__name__)

VARIANTS_FOLDER = Path("data/variants")
# How long to wait for another program that builds the same variant. A build takes about 15 seconds.
_WAIT_SECONDS = 600.0
_LOOK_SECONDS = 0.5


# -------------------------------------------------------------------------------- which data, where
def variant_hash(config: ResolvedConfig, root: Path) -> str:
    """Name the prepared data a config needs.

    Args:
        config: the resolved run config.
        root: the repository root.

    Returns:
        The feature hash of the data, label, feature and split settings.

    Raises:
        PreparedDataError: when the medicine groups file is missing.
    """
    groups = DataPaths.from_config(config, root).groups_file(config)
    if not groups.is_file():
        raise PreparedDataError(f"data.medicine_groups_file not found: {groups}")
    return feature_hash(config, sha256_of(groups))


def _built_variant(root: Path) -> str | None:
    """Return the feature hash of the data in ``<root>/data/processed``, or None without any."""
    try:
        return read_json(root / "data/processed/clients/manifest.json").get("feature_hash")
    except PreparedDataError:
        return None


def data_root(config: ResolvedConfig, root: Path) -> Path:
    """Say from which root a run reads its prepared data.

    Args:
        config: the resolved run config.
        root: the repository root.

    Returns:
        The repository root when its own prepared data is the one this config needs, otherwise the
        variant's folder, which need not exist yet.
    """
    name = variant_hash(config, root)
    return root if _built_variant(root) == name else root / VARIANTS_FOLDER / name


# ------------------------------------------------------------------------------- building a variant
@contextmanager
def _only_builder(folder: Path) -> Iterator[None]:
    """Hold the lock of a variant's folder, and wait for another program that holds it.

    Args:
        folder: the variant's folder; the lock file is beside it.

    Yields:
        Nothing; the lock is held inside the block.

    Raises:
        PlanError: when the other program does not finish in time.
    """
    folder.parent.mkdir(parents=True, exist_ok=True)
    place, give_up = folder.with_name(folder.name + ".lock"), monotonic() + _WAIT_SECONDS
    while True:
        try:
            lock = FileLock(place)
            break
        except LockTakenError as error:
            if monotonic() > give_up:
                raise PlanError(
                    f"another program has been building {folder} for over "
                    f"{_WAIT_SECONDS / 60:.0f} minutes; stop it and start again"
                ) from error
            sleep(_LOOK_SECONDS)
    try:
        yield
    finally:
        lock.release()


def _copy_inputs(config: ResolvedConfig, root: Path, variant: Path) -> None:
    """Give a variant's folder its own copy of what a build reads.

    The copy is made anew each time, so a workbook or a correction that changed since the last build
    is not missed. A path outside the repository is read where it is.

    Args:
        config: the resolved run config.
        root: the repository root.
        variant: the variant's folder.

    Raises:
        PreparedDataError: when the workbooks are not there.
    """
    ours, theirs = DataPaths.from_config(config, root), DataPaths.from_config(config, variant)
    if ours.raw != theirs.raw:
        if not ours.raw.is_dir():
            raise PreparedDataError(f"the folder with the workbooks is missing: {ours.raw}")
        shutil.rmtree(theirs.raw, ignore_errors=True)
        shutil.copytree(ours.raw, theirs.raw)
    files = [(ours.groups_file(config), theirs.groups_file(config))]
    files.append((root / MANIFEST_FILE, variant / MANIFEST_FILE))
    for source, target in files:
        if source != target and source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)


def _is_ready(config: ResolvedConfig, place: Path) -> bool:
    """Whether a root holds complete and unchanged prepared data for a config."""
    try:
        find_prepared_data(config, place)
    except PreparedDataError:
        return False
    return True


def build_variant(config: ResolvedConfig, root: Path) -> None:
    """Build the prepared data of a config in the variant's own folder, unless it is there.

    Args:
        config: the resolved run config.
        root: the repository root.

    Raises:
        PlanError: when another program keeps the folder for too long.
        PreparedDataError: when the workbooks or the medicine groups are missing.
        ValueError: when the build finds a problem in the data; its log says more.
    """
    variant = root / VARIANTS_FOLDER / variant_hash(config, root)
    with _only_builder(variant):
        if _is_ready(config, variant):
            return
        _copy_inputs(config, root, variant)
        processed = DataPaths.from_config(config, variant).processed
        with command_log(processed, "data-build", config, {"variant": variant.name}):
            build(config, variant)


def one_job_per_variant(jobs: Iterable[Job], root: Path) -> dict[str, Job]:
    """Pick one run for every variant of the prepared data that some runs need.

    Args:
        jobs: the runs.
        root: the repository root.

    Returns:
        Feature hash to the first run that needs it.
    """
    picked: dict[str, Job] = {}
    # The seeds of a condition share one config object, so each condition is looked at once.
    for job in {id(job.config): job for job in jobs}.values():
        picked.setdefault(variant_hash(job.config, root), job)
    return picked


def data_roots(jobs: Sequence[Job], root: Path) -> list[Path]:
    """Say for every run from which root it reads its prepared data.

    Args:
        jobs: the runs.
        root: the repository root.

    Returns:
        One root per run, in the same order.
    """
    known: dict[int, Path] = {}
    for job in jobs:
        if id(job.config) not in known:
            known[id(job.config)] = data_root(job.config, root)
    return [known[id(job.config)] for job in jobs]


def log_variant(name: str, place: Path, root: Path, hashes: Mapping[str, str]) -> None:
    """Log where the runs of one variant read their data.

    Args:
        name: the feature hash.
        place: the root it is read from.
        root: the repository root.
        hashes: the hashes of its manifests.
    """
    where = place.relative_to(root).as_posix() if place != root else "data/processed"
    log_event(
        _LOG,
        "data_variant_ready",
        f"prepared data {name} is ready in {where}",
        feature_hash=name,
        folder=where,
        manifests=hashes,
    )
