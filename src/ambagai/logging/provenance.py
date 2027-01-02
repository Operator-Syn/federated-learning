"""Where a run's numbers came from: code, packages, computer, settings and data (chapter 12).

``provenance.json`` answers "what produced this?" for a number in the thesis. It is written when the
run starts, without an end time, and again when the run is finished.

It names no person: no user name, e-mail address, folder path or computer name. The computer is
known by a short code made from its name, enough to tell two computers apart.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.whole_files import write_whole

PROVENANCE_FILE = "provenance.json"

# Packages that can change a result, or that the study may switch to.
PACKAGES = (
    "AmbagAI",
    "numpy",
    "pandas",
    "pyarrow",
    "pydantic",
    "scikit-learn",
    "scipy",
    "torch",
    "flwr",
    "ray",
    "nvflare",
)


# Folders of the repository that no run reads or imports. A change there, such as the tables of the
# experiment before or a notebook that was opened, leaves the code of a run as its commit has it.
NO_PART_OF_A_RUN = ("docs", "notebooks", "presentation", "results", "thesis")
# What decides a run's numbers, beside its settings and its data.
CODE_PATHS = ("src/ambagai", "configs", "pyproject.toml", "uv.lock")


class ProvenanceError(RuntimeError):
    """A run's origin cannot be recorded. The message says what is missing."""


# ----------------------------------------------------------------------------------------- code
def _git(folder: Path, *arguments: str) -> str | None:
    """Run a read-only git command in a folder.

    Args:
        folder: where to run it.
        *arguments: the command after ``git``.

    Returns:
        Its output without the last line break, or None when git is missing or refuses.
    """
    # Inside a git hook these variables point at the hook's repository, not at this folder.
    environment = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    try:
        done = subprocess.run(
            ["git", "--no-optional-locks", *arguments],
            cwd=folder,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def code_version(source: Path) -> dict[str, object]:
    """Return the git commit of the code and whether files differ from it.

    Args:
        source: a source file of the running code.

    Returns:
        ``commit`` and ``dirty``. Both are None when the file is not tracked by git, for example in
        a downloaded copy: the commit of some other repository around it would be wrong. ``dirty``
        counts new files that git does not ignore, because a run could import them, and leaves out
        :data:`NO_PART_OF_A_RUN`.
    """
    folder = source.parent
    if _git(folder, "ls-files", "--error-unmatch", source.name) is None:
        return {"commit": None, "dirty": None}
    left_out = [f":(top,exclude){name}" for name in NO_PART_OF_A_RUN]
    changes = _git(folder, "status", "--porcelain", "--", ":(top)", *left_out)
    return {
        "commit": _git(folder, "rev-parse", "HEAD"),
        "dirty": None if changes is None else bool(changes),
    }


def changed_code(source: Path, one: str, other: str) -> list[str] | None:
    """List the files that differ between two commits and can change a run.

    Args:
        source: a source file of the running code, which says what repository is meant.
        one: a commit.
        other: another one.

    Returns:
        Their paths from the repository root; None when git is missing or does not know a commit.
    """
    paths = [f":(top){path}" for path in CODE_PATHS]
    text = _git(source.parent, "diff", "--name-only", one, other, "--", *paths)
    return None if text is None else text.splitlines()


# ------------------------------------------------------------------------- packages and computer
def _package_version(name: str) -> str | None:
    """Return an installed package's version, or None when it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def library_versions() -> dict[str, str | None]:
    """Return the versions of Python and of every package in :data:`PACKAGES`."""
    return {
        "python": platform.python_version(),
        **{name: _package_version(name) for name in PACKAGES},
    }


def host_record() -> dict[str, object]:
    """Describe the computer without naming it.

    Returns:
        ``id`` (the first 12 characters of the SHA-256 of the computer's name), ``system``,
        ``machine`` and ``cpu_count``.
    """
    return {
        "id": hashlib.sha256(platform.node().encode("utf-8")).hexdigest()[:12],
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }


# ----------------------------------------------------------------------------------------- data
def data_manifests(root: Path) -> dict[str, Path]:
    """Name the manifests that pin down the data a run trains on.

    Args:
        root: the repository root.

    Returns:
        ``raw`` lists the hash of every workbook, ``clients`` the training rows per station, and
        ``clients_stage`` the hash of every station file and pooled set.
    """
    clients = root / "data" / "processed" / "clients"
    return {
        "raw": root / "data" / "lrd-manifest.json",
        "clients": clients / "manifest.json",
        "clients_stage": clients / "manifest.json.manifest.json",
    }


def manifest_hashes(manifests: Mapping[str, Path]) -> dict[str, str]:
    """Return the SHA-256 of each manifest.

    Args:
        manifests: path per name, as :func:`data_manifests` gives them.

    Returns:
        Hash per name. The paths themselves are not kept.

    Raises:
        ProvenanceError: when a manifest is missing.
    """
    missing = [name for name, path in manifests.items() if not path.is_file()]
    if missing:
        raise ProvenanceError(
            f"data manifests are missing: {', '.join(missing)}; run `ambagai data build` first"
        )
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in manifests.items()}


# --------------------------------------------------------------------------------------- record
def utc_now() -> str:
    """Return the time as text, in UTC to the second, for example ``2027-01-06T09:30:00+00:00``."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def start_provenance(
    config: ResolvedConfig, seed: int, manifests: Mapping[str, Path], started_at: str
) -> dict[str, object]:
    """Describe a run whose data and settings are ready.

    Args:
        config: the resolved run config.
        seed: the run's seed.
        manifests: the data manifests; an empty mapping for a run on made-up data, whose record
            then shows that no data manifest was used.
        started_at: when the run started, from :func:`utc_now`.

    Returns:
        The record, with ``ended_at`` None and nothing under ``continued``.

    Raises:
        ProvenanceError: when a manifest is missing.
    """
    # Imported here because it loads PyTorch, and the data commands use this module without it.
    from ambagai.logging.arithmetic import arithmetic_record

    return {
        "condition_id": config.condition_id(),
        "config_hash": config.config_hash(),
        "seed": seed,
        "started_at": started_at,
        "ended_at": None,
        # Filled when the run goes on from a saved point of an earlier try.
        "continued": [],
        "git": code_version(Path(__file__).resolve()),
        "versions": library_versions(),
        "host": host_record(),
        "arithmetic": arithmetic_record(),
        "data_manifests": manifest_hashes(manifests),
    }


def write_provenance(run_dir: Path, record: Mapping[str, object]) -> None:
    """Write ``provenance.json``, replacing the one from the start of the run.

    Args:
        run_dir: the run folder.
        record: the record from :func:`start_provenance`.
    """
    text = json.dumps(record, indent=2, allow_nan=False) + "\n"
    write_whole(run_dir / PROVENANCE_FILE, text.encode("utf-8"))
