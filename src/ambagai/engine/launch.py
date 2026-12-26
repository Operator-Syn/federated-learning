"""Start one run from a config: pick the engine and the run folder (plan chapter 09, "Run unit").

The CLI and, later, the experiment planner (M6) both start runs here, so a run ends up in the same
folder however it was started.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ambagai.config import registry as reg
from ambagai.config.schema import ResolvedConfig
from ambagai.logging.run_folder import run_folder_path
from ambagai.logging.summary import RunSummary


class Engine(Protocol):
    """What every ``engine.name`` provides (plan chapter 02)."""

    def run(self, config: ResolvedConfig, seed: int, out_dir: Path) -> RunSummary:
        """Run one condition for one seed and write one run folder."""
        ...


def build_engine(config: ResolvedConfig, root: Path) -> Engine:
    """Create the engine named in ``engine.name``.

    Args:
        config: the resolved run config.
        root: the repository root, which holds the prepared data.

    Returns:
        The engine.

    Raises:
        NotImplementedError: when that engine is not built yet or a package it needs is missing;
            the message says which, and names the engine that always works.
    """
    name = config.engine.name
    try:
        return reg.ENGINES.get_entry(name).resolve()(root)
    except NotImplementedError as error:
        raise NotImplementedError(
            f"engine.name {name!r} cannot be used here: {error}. The built-in engine needs nothing "
            "extra: `--set engine.name=native`"
        ) from error


def choose_run_folder(
    config: ResolvedConfig, seed: int, experiment: str, root: Path, out_dir: Path | None
) -> Path:
    """Decide where a run is written.

    Args:
        config: the resolved run config (``log.dir`` is read).
        seed: the run's seed.
        experiment: the experiment's name, the first folder level under ``log.dir``.
        root: the repository root, which a relative ``log.dir`` starts from.
        out_dir: a folder the user asked for, or None for the standard place.

    Returns:
        ``out_dir`` when given, otherwise ``<log.dir>/<experiment>/<condition_id>/seed_<k>``.

    Raises:
        RunFolderError: when the experiment's name cannot be a folder name.
    """
    if out_dir is not None:
        return out_dir
    # Joining an absolute log.dir to the root gives log.dir itself.
    return run_folder_path(root / config.log.dir, experiment, config, seed)
