"""The pooled side of validation check 1: one training per seed, kept beside the federated runs.

The pooled model starts from the same first weights as the federated run of its seed and trains for
the longer of the two efforts (:mod:`ambagai.experiments.check1.effort`). The shorter one is its
beginning, so one training gives both. Its folder::

    runs/validation_check1/<condition_id>/pooled_seed_<k>/pooled.json, log.txt, events.jsonl

``pooled.json`` is written last and in one step, so a folder that has it is complete. The result is
used again as long as the prepared data is the same; the condition id covers the settings.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.simulation import load_simulation
from ambagai.experiments.check1.effort import plan_effort
from ambagai.logging.command_events import log_command_end, log_command_start
from ambagai.logging.log_files import LogFiles
from ambagai.logging.provenance import code_version, data_manifests, manifest_hashes
from ambagai.logging.stopwatch import Stopwatch
from ambagai.logging.whole_files import write_whole
from ambagai.models.params import params_hash
from ambagai.training.centralized import train_centralized

RESULT_FILE = "pooled.json"
# What is kept of every pass. A result of an older version that lacks one is trained again.
MEASURES = {"epoch", "train_loss", "train_ba", "val_ba"}
COMMAND = "pooled-training"


@dataclass(frozen=True)
class PooledJob:
    """One pooled training to do.

    Attributes:
        config: the config of the federated runs it is compared with.
        seed: the seed, which gives the first weights.
        data_root: the root of the prepared data.
        folder: where its result and its log go.
    """

    config: ResolvedConfig
    seed: int
    data_root: Path
    folder: Path


def pooled_folder(run_folder: Path) -> Path:
    """Return where the pooled training of a federated run goes.

    Args:
        run_folder: the federated run's folder, ``.../seed_<k>``.

    Returns:
        ``.../pooled_seed_<k>``.
    """
    return run_folder.with_name(f"pooled_{run_folder.name}")


def train_pooled(job: PooledJob) -> None:
    """Do one pooled training and write its result. It can run in a process of its own.

    Args:
        job: the training.

    Raises:
        PreparedDataError: when ``data build`` has to run first.
        TrainingError: when the training breaks down.
    """
    job.folder.mkdir(parents=True, exist_ok=True)
    watch = Stopwatch()
    with LogFiles(job.folder, job.config.log.level):
        log_command_start(COMMAND, job.config, {"seed": job.seed}, f"for seed {job.seed}")
        simulation = load_simulation(job.config, job.seed, job.data_root)
        effort = plan_effort(job.config, simulation.data.n_train)
        run = train_centralized(
            simulation.model,
            simulation.first_params,
            simulation.data.train,
            simulation.data.validation.examples,
            simulation.config.train,
            max(effort.passes.values()),
            simulation.streams.local(simulation.n_stations, 0),
        )
        record = {
            "condition_id": job.config.condition_id(),
            "seed": job.seed,
            "data_manifests": manifest_hashes(data_manifests(job.data_root)),
            "git": code_version(Path(__file__).resolve()),
            "effort": asdict(effort),
            "final_model_hash": params_hash(run.params),
            "curve": [asdict(epoch) for epoch in run.epochs],
        }
        text = json.dumps(record, indent=1, allow_nan=False) + "\n"
        write_whole(job.folder / RESULT_FILE, text.encode("utf-8"))
        log_command_end(COMMAND, watch)


def is_done(job: PooledJob, data_hashes: Mapping[str, str]) -> bool:
    """Say whether a pooled training is finished and still fits the prepared data.

    Args:
        job: the training.
        data_hashes: the hashes of today's prepared data.

    Returns:
        False when there is no result, when it cannot be read or lacks a measure, or when it used
        other data.
    """
    try:
        record = read_pooled(job.folder)
    except (OSError, ValueError):
        return False
    has_all = all(one.keys() >= MEASURES for one in record.get("curve", [{}]))
    return has_all and record.get("data_manifests") == dict(data_hashes)


def read_pooled(folder: Path) -> dict[str, Any]:
    """Read the result of one pooled training.

    Args:
        folder: its folder.

    Returns:
        The content of ``pooled.json``.

    Raises:
        FileNotFoundError: when there is none.
        ValueError: when it is cut off.
    """
    return json.loads((folder / RESULT_FILE).read_text(encoding="utf-8"))


def curve_of(record: Mapping[str, Any]) -> pd.DataFrame:
    """Return the curve of a pooled training.

    Args:
        record: the content of ``pooled.json``.

    Returns:
        One row per pass: ``passes`` (from 1), ``train_loss``, ``train_ba`` and ``val_ba``.
    """
    return pd.DataFrame(record["curve"]).rename(columns={"epoch": "passes"})
