"""Made-up runs and results of a few lines, for the tests of the archive and the trace check."""

from __future__ import annotations

import json
from pathlib import Path

from ambagai.reporting.origin import META_SUFFIX, content_hash
from ambagai.trace.outputs import NamedRun, RunName

CONDITION = "baseline_fedavg_S0_K10_0123abcd"
# What a run folder also has and no archive may hold: the names of the stations are in them.
STATION = "BHS07"
GUIDE = """# Guide

## RQ3: how the baseline does

| Output | Folder | Shows | Measure, Chapter 3 | Runs and settings | Command |
|---|---|---|---|---|---|
| `T-exp1` | `exp1/tables` | the baseline | BA, Eq 3.18 | `runs/exp1/` | `ambagai results all` |
"""


def named_run(condition: str = CONDITION, seed: int = 0) -> NamedRun:
    """Name a run as a table does; its two hashes follow from its name."""
    return NamedRun(
        RunName(condition, seed), f"settings of {condition}", f"model of {condition} {seed}"
    )


def add_run(root: Path, experiment: str = "exp1", run: NamedRun | None = None) -> Path:
    """Write the files of a finished run that matter here.

    Args:
        root: the project.
        experiment: whose run folder it lies in.
        run: what its tables call it; the run of :func:`named_run` when left out.

    Returns:
        The run folder.
    """
    run = run or named_run()
    folder = root / "runs" / experiment / run.name.condition_id / f"seed_{run.name.seed}"
    folder.mkdir(parents=True)
    summary = {
        "condition_id": run.name.condition_id,
        "seed": run.name.seed,
        "config_hash": run.config_hash,
        "final_model_hash": run.final_model_hash,
        "u": [0.3, 0.1],
    }
    provenance = {"git": {"commit": "c0", "dirty": False}}
    (folder / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    (folder / "provenance.json").write_text(json.dumps(provenance), encoding="utf-8")
    (folder / "config.resolved.yaml").write_text("fl:\n  K: 10\n", encoding="utf-8")
    (folder / "tiers.json").write_text(
        json.dumps({"stations": [{"station_id": STATION}]}), encoding="utf-8"
    )
    return folder


def add_table(
    root: Path,
    *runs: NamedRun,
    folder: str = "exp1/tables",
    name: str = "T-exp1",
    values: str = "Scenario,Test BA\nS0,0.70449\n",
    trial: bool = False,
) -> Path:
    """Write a table with the record of its runs, as the reports do.

    Args:
        root: the project.
        runs: the runs its numbers come from.
        folder: where it goes, from ``results/`` on.
        name: what it is called.
        values: its CSV.
        trial: whether it says that it is a trial.

    Returns:
        Its CSV.
    """
    place = root / "results" / folder
    place.mkdir(parents=True, exist_ok=True)
    record = {
        "title": name,
        "trial": trial,
        "runs": [
            {
                "condition_id": run.name.condition_id,
                "seed": run.name.seed,
                "config_hash": run.config_hash,
                "final_model_hash": run.final_model_hash,
            }
            for run in runs
        ],
    }
    (place / f"{name}.md").write_text("| S0 | 0.704 ± 0.012 |\n", encoding="utf-8")
    path = place / f"{name}.csv"
    path.write_text(values, encoding="utf-8")
    (place / f"{name}{META_SUFFIX}").write_text(json.dumps(record), encoding="utf-8")
    keep_hashes(path)
    return path


def keep_hashes(table: Path) -> None:
    """Write the hashes of a table's files into its record, as after a change that is meant.

    Args:
        table: its CSV.
    """
    meta = table.with_suffix(META_SUFFIX)
    files = {one.name: content_hash(one) for one in (table, table.with_suffix(".md"))}
    record = json.loads(meta.read_text(encoding="utf-8")) | {"files": files}
    meta.write_text(json.dumps(record), encoding="utf-8")


def forget_hashes(table: Path) -> None:
    """Make a table one from before the hashes, by taking them out of its record.

    Args:
        table: its CSV.
    """
    meta = table.with_suffix(META_SUFFIX)
    record = json.loads(meta.read_text(encoding="utf-8"))
    del record["files"]
    meta.write_text(json.dumps(record), encoding="utf-8")


def small_project(root: Path) -> Path:
    """Build a project with one run, one table that names it, and the guide.

    Args:
        root: an empty folder.

    Returns:
        The same folder.
    """
    add_run(root)
    add_table(root, named_run())
    (root / "results/README.md").write_text(GUIDE, encoding="utf-8")
    return root
