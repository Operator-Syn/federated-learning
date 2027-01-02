"""Say where a table or a figure comes from: ``<name>.meta.json`` beside it (plan chapter 12).

With it every number in the thesis can be followed back to its runs. It names a run by its condition
and seed, which is also where its folder is. A table made from the prepared data and not from runs
names the build instead (:mod:`ambagai.reporting.data_tables`). It also has the hash of each file it
is for, so a number that somebody changes later is noticed (``ambagai results trace``). No path of
this computer and no time goes in, so the same runs and code give the same bytes; the log of the
command has the time.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.provenance import code_version
from ambagai.logging.whole_files import write_whole

META_SUFFIX = ".meta.json"
# Written in front of every title that must not be taken for a result.
TRIAL_MARK = "TRIAL, NOT A RESULT"
# The kinds of file that are texts, and those that go into the record with their hash.
_TEXTS = (".csv", ".md")
_HASHED = (*_TEXTS, ".png", ".pdf", ".parquet")


def marked_title(title: str, why_trial: Sequence[str]) -> str:
    """Put the trial mark in front of a title when there is a reason for it.

    Args:
        title: the title.
        why_trial: why the numbers are not results; empty for results.

    Returns:
        The title to show.
    """
    return f"{TRIAL_MARK}: {title}" if why_trial else title


def _run_record(run: FinishedRun) -> dict[str, object]:
    """Name one run, the engine that made it, its settings and its result."""
    return {
        "condition_id": run.condition_id,
        "seed": run.seed,
        "engine": run.config.engine.name,
        "config_hash": run.config_hash,
        "final_model_hash": run.summary["final_model_hash"],
        "has_skipped_trainings": run.summary["has_skipped_trainings"],
    }


def content_hash(path: Path) -> str:
    """Return the SHA-256 of a result file, the same on every system.

    Args:
        path: the file.

    Returns:
        The hash. In a text, the line ends of Windows count as those of every other system, because
        Git for Windows writes them when it checks a table out.
    """
    content = path.read_bytes()
    if path.suffix in _TEXTS:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _hashes(folder: Path, name: str, also: Sequence[str]) -> dict[str, str]:
    """Hash the files that one origin is for: those with its name, and the ones named besides."""
    own = [path for path in folder.glob(f"{name}.*") if path.suffix in _HASHED]
    files = sorted({*(path.name for path in own), *also})
    return {file: content_hash(folder / file) for file in files}


def write_origin(
    folder: Path,
    name: str,
    title: str,
    runs: Sequence[FinishedRun],
    why_trial: Sequence[str],
    data: Mapping[str, object] | None = None,
    drawn: Mapping[str, object] | None = None,
    also: Sequence[str] = (),
) -> Path:
    """Write ``<name>.meta.json``.

    Args:
        folder: the folder of the table or figure.
        name: its file name without an ending.
        title: its title, without the trial mark.
        runs: every run its numbers come from.
        why_trial: why the numbers are not results; empty for results.
        data: the build of the prepared data, for a table that is read from it and not from runs.
        drawn: the seed and the settings, for a check that draws its own numbers and trains nothing.
        also: files with other names that belong to it. Those with its own name need no mention, and
            all of them have to be written before, because their hashes go into the record.

    Returns:
        The path of the file.
    """
    record: dict[str, object] = {
        "title": title,
        "trial": bool(why_trial),
        "why_trial": list(why_trial),
        "code": code_version(Path(__file__).resolve()),
        "runs": [_run_record(run) for run in runs],
        "files": _hashes(folder, name, also),
    }
    if data is not None:
        record["data"] = dict(data)
    if drawn is not None:
        record["drawn"] = dict(drawn)
    path = folder / f"{name}{META_SUFFIX}"
    text = json.dumps(record, indent=2, allow_nan=False)
    write_whole(path, (text + "\n").encode("utf-8"))
    return path
