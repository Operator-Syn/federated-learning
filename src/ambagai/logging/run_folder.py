"""One run, one folder: ``<runs>/<experiment>/<condition_id>/seed_<k>/`` (plan chapter 12).

A run works in ``unfinished_seed_<k>``, beside the final place. Only :meth:`RunFolder.finish` gives
the folder its final name, in one step, after checking that every expected file is there. So a
folder named ``seed_<k>`` is always a complete run, and a run that was stopped at any point leaves
only an ``unfinished_`` folder. Starting that run again begins from an empty folder.

A finished run is never overwritten: starting it again stops with a message, whatever the settings.
Two processes cannot work in one folder either: the first one holds ``unfinished_seed_<k>.lock``,
beside the folder. The run gives the lock up when it ends, and the system does it when the process
is killed. The lock file is outside the folder because Windows does not rename a folder with an open
file in it; for the same reason ``log.txt`` is closed just before the rename.

Use it as a context manager::

    with start_run(out_dir, config, seed, data_manifests(root)) as run:
        write_availability(run.path, drawn)
        ...
        run.finish(summary)
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType

from ambagai.availability.files import AVAILABILITY_FILE, TIERS_FILE
from ambagai.config.loader import RESOLVED_FILENAME, save_resolved_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.file_lock import FileLock, LockTakenError
from ambagai.logging.final_model import FINAL_MODEL_FILE
from ambagai.logging.provenance import (
    PROVENANCE_FILE,
    start_provenance,
    utc_now,
    write_provenance,
)
from ambagai.logging.runlog import round_files
from ambagai.logging.summary import SUMMARY_FILE, RunSummary, write_summary
from ambagai.timing.round_noise_files import ROUND_NOISE_FILE, ROUND_TIMES_FILE
from ambagai.timing.timing_file import TIMING_FILENAME

LOG_FILE = "log.txt"
UNFINISHED_PREFIX = "unfinished_"
LOCK_SUFFIX = ".lock"
_EXPERIMENT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


class RunFolderError(RuntimeError):
    """A run folder cannot be started or finished. The message says why and what to do."""


# ---------------------------------------------------------------------------------- where and what
def run_folder_path(runs_dir: Path, experiment: str, config: ResolvedConfig, seed: int) -> Path:
    """Return the final folder of a run, ``<runs>/<experiment>/<condition_id>/seed_<k>``.

    Args:
        runs_dir: the folder for all runs (``log.dir``).
        experiment: the experiment's name, for example ``exp1``.
        config: the run's config.
        seed: k.

    Returns:
        The path; nothing is created.

    Raises:
        RunFolderError: when the experiment's name could lead outside ``runs_dir`` or the seed is
            negative.
    """
    if not _EXPERIMENT_NAME.fullmatch(experiment):
        raise RunFolderError(f"experiment name {experiment!r} may hold only letters, digits, _.-")
    if seed < 0:
        raise RunFolderError(f"the seed must be 0 or more, got {seed}")
    return runs_dir / experiment / config.condition_id() / f"seed_{seed}"


def expected_files(config: ResolvedConfig) -> list[str]:
    """Name the files a complete run folder has under these settings.

    Args:
        config: the run's config.

    Returns:
        The file names. The noise files are expected only with ``timing.per_round_jitter`` above 0
        and the model only with ``log.save_final_model``.
    """
    names = [RESOLVED_FILENAME, PROVENANCE_FILE, AVAILABILITY_FILE, TIERS_FILE, TIMING_FILENAME]
    if config.timing.per_round_jitter > 0:
        names += [ROUND_TIMES_FILE, ROUND_NOISE_FILE]
    names += round_files(config.log.round_level)
    if config.log.save_final_model:
        names.append(FINAL_MODEL_FILE)
    return [*names, SUMMARY_FILE, LOG_FILE]


def missing_files(folder: Path, config: ResolvedConfig) -> list[str]:
    """Return the expected files that are not in a folder or are empty.

    Args:
        folder: a run folder.
        config: the run's config.

    Returns:
        The names, empty for a complete folder.
    """

    def is_there(path: Path) -> bool:
        """Whether the file exists and holds something."""
        return path.is_file() and path.stat().st_size > 0

    return [name for name in expected_files(config) if not is_there(folder / name)]


# --------------------------------------------------------------------------------------- the disk
def _refuse_existing(final: Path) -> None:
    """Stop when something is already in the run's final place.

    Raises:
        RunFolderError: when the path is a file or a folder with anything in it.
    """
    if final.is_dir() and not any(final.iterdir()):
        return
    if final.exists():
        raise RunFolderError(
            f"{final} already holds a run and is never overwritten; to run it again, move or "
            "remove that folder first, or choose another output folder"
        )


def _remove_empty_folder(folder: Path) -> None:
    """Remove a folder with nothing in it, if there is one.

    Windows does not rename a folder onto an existing one, even when that one is empty.

    Raises:
        OSError: when the folder has something in it; the system never removes such a folder here.
    """
    if folder.is_dir():
        folder.rmdir()


def _working_folder(final: Path) -> Path:
    """Return the folder a run works in, ``unfinished_<name>`` beside its final folder."""
    return final.with_name(UNFINISHED_PREFIX + final.name)


def _lock_working_folder(working: Path) -> FileLock:
    """Reserve a working folder for this process.

    Args:
        working: the ``unfinished_`` folder; it does not have to exist yet.

    Returns:
        The lock, held until it is released or the process ends.

    Raises:
        RunFolderError: when another process is working in the folder.
    """
    working.parent.mkdir(parents=True, exist_ok=True)
    try:
        return FileLock(working.with_name(working.name + LOCK_SUFFIX))
    except LockTakenError as error:
        raise RunFolderError(f"another process is running this run in {working}") from error


def _empty_folder(folder: Path) -> None:
    """Create a folder, clearing what a stopped run left there.

    Args:
        folder: the working folder, already locked by this process.

    Raises:
        RunFolderError: when the old content cannot be removed, for example because a file is open
            in another program on Windows.
    """
    try:
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir()
    except OSError as error:
        raise RunFolderError(
            f"could not clear {folder}, left by a stopped run; close any program that has a file "
            f"of it open: {error}"
        ) from error


def _flush_file(path: Path) -> None:
    """Make the system write a file to the disk now instead of some seconds later."""
    # Opened for writing too, because Windows only flushes a file that can be written.
    descriptor = os.open(path, os.O_RDWR)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _flush_names(folder: Path) -> None:
    """Make the system write a folder's list of names to the disk now.

    Windows cannot open a folder for this and looks after the list itself, so nothing is done there.
    """
    if sys.platform == "win32":
        return
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _flush_folder(folder: Path) -> None:
    """Flush every file of a folder and the folder itself.

    Without it a power cut just after the last step could leave the final name on empty files.
    """
    for path in sorted(folder.iterdir()):
        _flush_file(path)
    _flush_names(folder)


# ---------------------------------------------------------------------------------------- log.txt
def _open_log(folder: Path) -> logging.Logger:
    """Return a logger that adds to ``log.txt`` and writes nowhere else, with times in UTC."""
    handler = logging.FileHandler(folder / LOG_FILE, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    # Created directly, so parallel runs in one process never share a logger.
    logger = logging.Logger("ambagai.run", level=logging.INFO)
    logger.addHandler(handler)
    return logger


def _close_log(logger: logging.Logger) -> None:
    """Close the file behind a logger from :func:`_open_log`. Safe to call twice."""
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


# ------------------------------------------------------------------------------------- the folder
class RunFolder:
    """The folder of a run in progress. Create it with :func:`start_run`.

    Attributes:
        path: where to write the run's files; the final folder once the run is finished.
        log: writes lines to ``log.txt``.
    """

    def __init__(
        self,
        final: Path,
        config: ResolvedConfig,
        record: dict[str, object],
        lock: FileLock,
    ) -> None:
        """Wrap a prepared working folder.

        Args:
            final: the final folder; its ``unfinished_`` folder exists and is empty.
            config: the run's config.
            record: the run's provenance so far.
            lock: the lock on the working folder, released when the run ends.
        """
        self.path = _working_folder(final)
        self.log = _open_log(self.path)
        self._lock = lock
        self._final = final
        self._config = config
        self._provenance = record

    @property
    def finished(self) -> bool:
        """Whether the folder has its final name."""
        return self.path == self._final

    def finish(self, summary: RunSummary) -> Path:
        """Complete the run: write the summary and the end time, check, and take the final name.

        Args:
            summary: the run's summary.

        Returns:
            The final folder.

        Raises:
            RunFolderError: when a file is missing, the summary belongs to another run, or another
                process finished the same run first. The folder then stays unfinished.
        """
        self._check_summary(summary)
        write_summary(self.path, summary)
        self._provenance["ended_at"] = utc_now()
        write_provenance(self.path, self._provenance)
        self.log.info("finished %d rounds", summary.T)
        missing = missing_files(self.path, self._config)
        if missing:
            raise RunFolderError(f"the run folder is incomplete, missing: {', '.join(missing)}")
        self._take_final_name()
        self._lock.release()
        return self.path

    def _check_summary(self, summary: RunSummary) -> None:
        """Check that the summary describes this run and all its rounds.

        Raises:
            RunFolderError: when the hash, the seed or the number of rounds differs.
        """
        expected = (self._provenance["config_hash"], self._provenance["seed"], self._config.fl.T)
        if (summary.config_hash, summary.seed, summary.T) != expected:
            raise RunFolderError(
                "the summary's config_hash, seed and T do not match the run: expected "
                f"{expected}, got {(summary.config_hash, summary.seed, summary.T)}"
            )

    def _take_final_name(self) -> None:
        """Rename the working folder, after its content is safely on the disk.

        Raises:
            RunFolderError: when the final place was filled in the meantime, or the system refuses.
        """
        _refuse_existing(self._final)
        # Closed first: its last line has to be flushed, and Windows keeps a folder with an open
        # file where it is.
        _close_log(self.log)
        try:
            _flush_folder(self.path)
            _remove_empty_folder(self._final)
            os.rename(self.path, self._final)
        except OSError as error:
            # The run stays unfinished, and its log has to say why.
            self.log = _open_log(self.path)
            raise RunFolderError(f"could not move the run to {self._final}: {error}") from error
        _flush_names(self._final.parent)
        self.path = self._final

    def __enter__(self) -> RunFolder:
        """Return the folder."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Note in ``log.txt`` why an unfinished run ended, close the log and give up the lock.

        Args:
            kind: the type of the error that stopped the run, or None.
            error: the error; it is raised again afterwards.
            trace: not used.

        Raises:
            RunFolderError: when the block ended normally without :meth:`finish`.
        """
        if kind is not None and not self.finished:
            self.log.error("stopped: %s: %s", kind.__name__, error)
        _close_log(self.log)
        self._lock.release()
        if kind is None and not self.finished:
            raise RunFolderError(f"the run ended without finish(); it stays in {self.path}")


def start_run(
    out_dir: Path, config: ResolvedConfig, seed: int, manifests: Mapping[str, Path]
) -> RunFolder:
    """Start a run's folder with its config, provenance and log.

    Args:
        out_dir: the run's final folder, normally from :func:`run_folder_path`.
        config: the resolved config with ``timing.model_size`` filled in.
        seed: the run's seed.
        manifests: the data manifests, from :func:`ambagai.logging.provenance.data_manifests`; empty
            for a run on made-up data.

    Returns:
        The folder, ready for the run's files.

    Raises:
        RunFolderError: when ``out_dir`` already holds a run or another process is running it.
        ProvenanceError: when a data manifest is missing. Nothing is created then.
    """
    _refuse_existing(out_dir)
    record = start_provenance(config, seed, manifests)
    working = _working_folder(out_dir)
    lock = _lock_working_folder(working)
    try:
        # Looked at again under the lock: another process may have finished this run between the
        # first look and the lock, and the whole run would be done for nothing.
        _refuse_existing(out_dir)
        _empty_folder(working)
        save_resolved_config(config, working)
        write_provenance(working, record)
        run = RunFolder(out_dir, config, record, lock)
    except BaseException:
        # Nobody has the run yet to close it, so the lock is given up here.
        lock.release()
        raise
    run.log.info("started %s, seed %d", record["condition_id"], seed)
    return run
