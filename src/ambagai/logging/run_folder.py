"""One run, one folder: ``<runs>/<experiment>/<condition_id>/seed_<k>/`` (plan chapter 12).

A run works in ``unfinished_seed_<k>``, beside the final place. Only :meth:`RunFolder.finish` gives
the folder its final name, in one step, after checking that every expected file is there. So a
folder named ``seed_<k>`` is always a complete run, and a run that was stopped at any point leaves
only an ``unfinished_`` folder. Starting that run again clears the folder except for two things: the
logs of the stopped tries, which stay in ``earlier_tries/<number>/``, and ``saved_points/``, from
which the run goes on (:mod:`ambagai.engine.run_points`). A finished run has no saved points left.

A finished run is never overwritten: starting it again stops with a message, whatever the settings.
Two processes cannot work in one folder either: the first one holds ``unfinished_seed_<k>.lock``,
beside the folder. The run gives the lock up when it ends, and the system does it when the process
is killed. The lock file is outside the folder because Windows does not rename a folder with an open
file in it; for the same reason the log is closed just before the rename.

The folder and its log are there from the first moment, before the data is read. A run that cannot
even start therefore leaves a log that says why.

Use it as a context manager::

    with start_run(out_dir, config, seed) as run:
        simulation = load_simulation(config, seed, root)
        run.describe(simulation.config, data_manifests(root))
        ...
        run.finish(summary)
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import TracebackType

from ambagai.availability.files import AVAILABILITY_FILE, TIERS_FILE
from ambagai.config.loader import RESOLVED_FILENAME, save_resolved_config
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.command_events import log_command_end, log_command_start
from ambagai.logging.events import log_event, log_stop
from ambagai.logging.file_lock import FileLock, LockTakenError
from ambagai.logging.final_model import FINAL_MODEL_FILE
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE, LogFiles
from ambagai.logging.provenance import (
    PROVENANCE_FILE,
    start_provenance,
    utc_now,
    write_provenance,
)
from ambagai.logging.runlog import round_files
from ambagai.logging.stopwatch import Stopwatch
from ambagai.logging.summary import SUMMARY_FILE, RunSummary, write_summary
from ambagai.logging.whole_files import flush_file, flush_names
from ambagai.timing.round_noise_files import ROUND_NOISE_FILE, ROUND_TIMES_FILE
from ambagai.timing.timing_file import TIMING_FILENAME

_LOG = logging.getLogger(__name__)

COMMAND = "run"
EARLIER_TRIES = "earlier_tries"
SAVED_POINTS = "saved_points"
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


# With these values of ``log.level`` a run in which nothing went wrong logs nothing.
_LEVELS_OF_A_QUIET_LOG = ("WARNING", "ERROR")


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
    return [*names, SUMMARY_FILE, LOG_FILE, EVENTS_FILE]


def missing_files(folder: Path, config: ResolvedConfig) -> list[str]:
    """Return the expected files that are not in a folder or are empty.

    A run that logs warnings only and had none leaves two empty log files, which is as it should be.

    Args:
        folder: a run folder.
        config: the run's config.

    Returns:
        The names, empty for a complete folder.
    """

    quiet = config.log.level in _LEVELS_OF_A_QUIET_LOG

    def is_there(path: Path) -> bool:
        """Whether the file exists and holds something, or may be empty."""
        may_be_empty = quiet and path.name in (LOG_FILE, EVENTS_FILE)
        return path.is_file() and (may_be_empty or path.stat().st_size > 0)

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


def earlier_tries(folder: Path) -> list[Path]:
    """List the folders with the logs of stopped tries of a run, oldest first.

    Args:
        folder: the run's folder, finished or not.

    Returns:
        ``earlier_tries/1``, ``earlier_tries/2`` and so on; empty for a run that was never stopped.
    """
    kept = folder / EARLIER_TRIES
    return sorted(kept.iterdir(), key=lambda path: int(path.name)) if kept.is_dir() else []


def _keep_logs(folder: Path) -> None:
    """Move the logs of a stopped try out of the way of the new ones.

    Args:
        folder: the working folder the try left.
    """
    logs = [folder / name for name in (LOG_FILE, EVENTS_FILE) if (folder / name).is_file()]
    if not logs:
        return
    place = folder / EARLIER_TRIES / str(len(earlier_tries(folder)) + 1)
    place.mkdir(parents=True)
    for log in logs:
        log.rename(place / log.name)


def _remove_results(folder: Path) -> None:
    """Delete everything a stopped try left except the logs of the tries and the saved points."""
    for path in folder.iterdir():
        if path.name in (EARLIER_TRIES, SAVED_POINTS):
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def _clear_folder(folder: Path) -> None:
    """Create a folder, or clear what a stopped run left there and keep its logs.

    Args:
        folder: the working folder, already locked by this process.

    Raises:
        RunFolderError: when the old content cannot be removed, for example because a file is open
            in another program on Windows.
    """
    try:
        folder.mkdir(exist_ok=True)
        _keep_logs(folder)
        _remove_results(folder)
    except OSError as error:
        raise RunFolderError(
            f"could not clear {folder}, left by a stopped run; close any program that has a file "
            f"of it open: {error}"
        ) from error


def _flush_folder(folder: Path) -> None:
    """Flush every file of a folder, the folders in it and the folder itself.

    Without it a power cut just after the last step could leave the final name on empty files.
    """
    for path in sorted(folder.iterdir()):
        if path.is_dir():
            _flush_folder(path)
        else:
            flush_file(path)
    flush_names(folder)


# ------------------------------------------------------------------------------------- the folder
class RunFolder:
    """The folder of a run in progress. Create it with :func:`start_run`.

    Attributes:
        path: where to write the run's files; the final folder once the run is finished.
    """

    def __init__(self, final: Path, logs: LogFiles, seed: int, lock: FileLock) -> None:
        """Wrap a prepared working folder.

        Args:
            final: the final folder; its ``unfinished_`` folder exists and holds no results.
            logs: the run's log, already open.
            seed: the run's seed.
            lock: the lock on the working folder, released when the run ends.
        """
        self.path = _working_folder(final)
        self._final = final
        self._logs = logs
        self._seed = seed
        self._lock = lock
        self._watch = Stopwatch()
        self._started_at = utc_now()
        # Known once the data is read and the model is built, see describe().
        self._config: ResolvedConfig | None = None
        self._provenance: dict[str, object] = {}

    @property
    def points_folder(self) -> Path:
        """Where the saved points of the run are; it exists once the first one is written."""
        return self.path / SAVED_POINTS

    @property
    def try_number(self) -> int:
        """Which try of the run this is, from 1."""
        return len(earlier_tries(self.path)) + 1

    @property
    def provenance(self) -> Mapping[str, object]:
        """Where the run comes from; empty before :meth:`describe`."""
        return self._provenance

    @property
    def finished(self) -> bool:
        """Whether the folder has its final name."""
        return self.path == self._final

    def describe(self, config: ResolvedConfig, manifests: Mapping[str, Path]) -> None:
        """Write the run's settings and where it comes from, before round 1.

        Args:
            config: the resolved config with ``timing.model_size`` filled in.
            manifests: the data manifests, from :func:`ambagai.logging.provenance.data_manifests`;
                empty for a run on made-up data.

        Raises:
            ProvenanceError: when a data manifest is missing.
        """
        self._provenance = start_provenance(config, self._seed, manifests, self._started_at)
        self._config = config
        save_resolved_config(config, self.path)
        write_provenance(self.path, self._provenance)
        # The message has none of the values: it is compared between runs on different computers.
        log_event(
            _LOG,
            "arithmetic_noted",
            "noted which processor and instructions this run calculates with",
            clock={"arithmetic": self._provenance["arithmetic"]},
        )

    def note_continued(self, continued: Sequence[Mapping[str, object]]) -> None:
        """Record from which saved points the run went on.

        Args:
            continued: one entry per time, the first one first; empty for a run without a break.
        """
        self._provenance["continued"] = [dict(entry) for entry in continued]
        write_provenance(self.path, self._provenance)

    def _described(self) -> ResolvedConfig:
        """Return the run's config.

        Raises:
            RunFolderError: when :meth:`describe` was not called.
        """
        if self._config is None:
            raise RunFolderError("call describe() before finish(); the run has no settings yet")
        return self._config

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
        config = self._described()
        self._check_summary(summary, config)
        write_summary(self.path, summary)
        self._provenance["ended_at"] = utc_now()
        write_provenance(self.path, self._provenance)
        missing = missing_files(self.path, config)
        if missing:
            raise RunFolderError(f"the run folder is incomplete, missing: {', '.join(missing)}")
        self._take_final_name()
        self._lock.release()
        return self.path

    def _check_summary(self, summary: RunSummary, config: ResolvedConfig) -> None:
        """Check that the summary describes this run and all its rounds.

        Raises:
            RunFolderError: when the hash, the seed or the number of rounds differs.
        """
        expected = (config.config_hash(), self._seed, config.fl.T)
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
        log_command_end(COMMAND, self._watch)
        # Closed first: its last line has to be flushed, and Windows keeps a folder with an open
        # file where it is.
        self._logs.close()
        try:
            _flush_folder(self.path)
            # Now that every result is on the disk. Before the rename, so that a folder with the
            # final name never has points in it.
            shutil.rmtree(self.points_folder, ignore_errors=True)
            _remove_empty_folder(self._final)
            os.rename(self.path, self._final)
        except BaseException as error:
            if not self.path.exists():
                # Stopped just after the rename: the run is complete.
                raise
            # The run stays unfinished, and its log has to say why, also after a stop signal.
            self._logs.open()
            if not isinstance(error, OSError):
                raise
            raise RunFolderError(f"could not move the run to {self._final}: {error}") from error
        self.path = self._final
        flush_names(self._final.parent)

    def __enter__(self) -> RunFolder:
        """Return the folder."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Log why an unfinished run ended, close the log and give up the lock.

        Args:
            kind: not used.
            error: the error that stopped the run, or None; it is raised again afterwards.
            trace: not used; the error holds it.

        Raises:
            RunFolderError: when the block ended normally without :meth:`finish`.
        """
        forgotten = None
        if error is None and not self.finished:
            forgotten = RunFolderError(f"the run ended without finish(); it stays in {self.path}")
        try:
            if (reason := error or forgotten) and self.path.exists() and not self.finished:
                log_stop(_LOG, reason)
        finally:
            self._logs.close()
            self._lock.release()
        if forgotten:
            raise forgotten


def _open_run(out_dir: Path, config: ResolvedConfig, seed: int, lock: FileLock) -> RunFolder:
    """Clear the working folder and open its log.

    Args:
        out_dir: the run's final folder.
        config: the resolved config.
        seed: the run's seed.
        lock: the lock on the working folder.

    Returns:
        The folder.

    Raises:
        RunFolderError: when the folder cannot be cleared or its log cannot be opened.
    """
    working = _working_folder(out_dir)
    _clear_folder(working)
    logs = LogFiles(working, config.log.level)
    try:
        logs.open()
    except OSError as error:
        raise RunFolderError(f"could not open the log of the run: {error}") from error
    try:
        condition, tries = config.condition_id(), len(earlier_tries(working)) + 1
        options = {"condition_id": condition, "seed": seed, "try": tries}
        log_command_start(COMMAND, config, options, f"{condition}, seed {seed}")
        return RunFolder(out_dir, logs, seed, lock)
    except BaseException as error:
        # Nobody has the run yet to say why it ended, for example a stop in its first moment.
        log_stop(_LOG, error)
        logs.close()
        raise


def start_run(out_dir: Path, config: ResolvedConfig, seed: int) -> RunFolder:
    """Start a run's folder and its log, before anything else of the run happens.

    Args:
        out_dir: the run's final folder, normally from :func:`run_folder_path`.
        config: the resolved config; ``timing.model_size`` may still be empty.
        seed: the run's seed.

    Returns:
        The folder. Call :meth:`RunFolder.describe` once the model is built.

    Raises:
        RunFolderError: when ``out_dir`` already holds a run, another process is running it, or its
            folder or log cannot be used. Nothing of a finished run is touched.
    """
    _refuse_existing(out_dir)
    lock = _lock_working_folder(_working_folder(out_dir))
    try:
        # Looked at again under the lock: another process may have finished this run between the
        # first look and the lock, and the whole run would be done for nothing.
        _refuse_existing(out_dir)
        return _open_run(out_dir, config, seed, lock)
    except BaseException:
        # Nobody has the run yet to close it, so the lock is given up here.
        lock.release()
        raise


def log_of_stopped_run(out_dir: Path) -> Path | None:
    """Find the log that says why a run was stopped.

    Args:
        out_dir: the run's final folder.

    Returns:
        ``log.txt`` in its ``unfinished_`` folder, or None when there is none.
    """
    log = _working_folder(out_dir) / LOG_FILE
    return log if log.is_file() else None
