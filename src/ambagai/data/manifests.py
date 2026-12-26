"""Stage manifests and caching for ``data build``: hashes, freshness and the stage runner.

Each stage writes ``<first output>.manifest.json`` with its row count, the hash of the config it
ran with (salted with the data package's source code) and the SHA-256 of every input and output.
A stage whose manifest still matches is skipped, so an unchanged build costs only the checks
(plan 05, caching; T-DATA-19).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.data import checks
from ambagai.data.ingest import sha256_of

# Bump to rebuild every stage on purpose, for a change the code hash cannot see.
STAGE_VERSION = "m1-1"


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


def code_hash() -> str:
    """Hash of the data package's source files (and the tier code it uses).

    Every ``*.py`` file of ``ambagai.data`` (sorted by name, so this module, ``pipeline.py``,
    ``paths.py``, ``report.py`` and the stage modules alike) plus ``availability/tiers.py`` is fed
    into one SHA-256, file name then bytes, so any code change gives a new hash and every stage
    rebuilds.

    Returns:
        The hex digest.
    """
    # This file sits in the data package, so its folder is the package folder.
    package = Path(__file__).resolve().parent
    files = [*sorted(package.glob("*.py")), package.parent / "availability" / "tiers.py"]
    digest = hashlib.sha256()
    for path in files:
        # The name goes in too, so renaming a module also changes the hash.
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def hash_config(*parts: object) -> str:
    """Hash of a stage's config parts, salted with the stage version and the code hash.

    The hashed text is::

        "<STAGE_VERSION>:<code_hash()>:<parts as JSON with sorted keys>"

    so a stage reruns when its config, the data package code or ``STAGE_VERSION`` changes.
    ``code_hash`` is looked up in this module at call time on purpose: the tests monkeypatch
    ``ambagai.data.manifests.code_hash`` to fake a code change.

    Args:
        *parts: JSON-serialisable config pieces (other values go through ``str``).

    Returns:
        The hex digest.
    """
    # sort_keys makes the text independent of dict order, so equal configs hash equally.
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


def _output_hashes(outputs: list[Path]) -> dict[str, str]:
    """SHA-256 of every output file, keyed as in the manifest.

    Every stage lists files only (the clients stage lists each station file and both pooled
    sets), so in practice every output is hashed; a folder would be left out.

    Args:
        outputs: The stage's outputs; the first one fixes the key folder.

    Returns:
        Manifest key to SHA-256, in the order of ``outputs``.
    """
    return {_output_key(p, outputs[0]): sha256_of(p) for p in outputs if p.is_file()}


def _fresh(outputs: list[Path], stage_hash: str, inputs: dict[str, str]) -> bool:
    """Whether a stage can be skipped because nothing it depends on changed.

    A stage is fresh when its manifest and every output exist, the stored config hash and input
    hashes equal the current ones, and every output file still has the hash stored for it. Every
    output is a file (the clients stage lists all 47 x 3 station files and both pooled sets), so
    a deleted or edited client file also makes its stage stale (T-DATA-16, T-DATA-19).

    Args:
        outputs: The stage's outputs; the first one carries the manifest.
        stage_hash: Current config hash of the stage.
        inputs: Current input name to SHA-256.

    Returns:
        True when the stage is up to date.
    """
    manifest = _manifest_path(outputs[0])
    if not manifest.is_file() or not all(p.exists() for p in outputs):
        return False
    stored = json.loads(manifest.read_text())
    if stored.get("config_hash") != stage_hash or stored.get("inputs") != inputs:
        return False
    # Compare file by file, so an output edited by hand is caught even when its name stayed.
    hashes = stored.get("outputs", {})
    return all(hashes.get(key) == sha256 for key, sha256 in _output_hashes(outputs).items())


def _write_manifest(
    stage: str, outputs: list[Path], stage_hash: str, inputs: dict[str, str], rows: int
) -> None:
    """Write the stage manifest: stage name, rows, config hash, input and output hashes.

    Args:
        stage: Stage name as listed in ``BuildResult.ran``.
        outputs: The stage's outputs; the first one names the manifest file.
        stage_hash: Config hash the stage ran with.
        inputs: Input name to SHA-256.
        rows: Row count the stage reported.
    """
    payload = {
        "stage": stage,
        "rows": rows,
        "config_hash": stage_hash,
        "inputs": inputs,
        "outputs": _output_hashes(outputs),
    }
    _manifest_path(outputs[0]).write_text(json.dumps(payload, indent=2) + "\n")


def run_stage(
    result: BuildResult,
    stage: str,
    outputs: list[Path],
    stage_hash: str,
    inputs: dict[str, str],
    force: bool,
    compute: Callable[[], int],
) -> None:
    """Run one stage unless it is fresh, then record it as ran or skipped.

    Args:
        result: Build result; ``stage`` is appended to ``ran`` or ``skipped``.
        stage: Stage name.
        outputs: The stage's outputs; the first one's folder is created before ``compute``.
        stage_hash: Config hash of the stage.
        inputs: Input name to SHA-256.
        force: Rerun even when the stage is fresh.
        compute: Writes the outputs and returns the row count for the manifest.
    """
    if not force and _fresh(outputs, stage_hash, inputs):
        result.skipped.append(stage)
        return
    outputs[0].parent.mkdir(parents=True, exist_ok=True)
    rows = compute()
    # The manifest is written only after compute returns, so a stage that raised stays stale.
    _write_manifest(stage, outputs, stage_hash, inputs, rows)
    result.ran.append(stage)
