"""Finished runs of Experiment 3 in folders that hold only what the report reads there."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.adapted_setup import AdaptedSetup
from ambagai.experiments.exp3 import BASELINE, compared_conditions
from ambagai.experiments.planner import as_overrides
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.catalog import ReportInput
from tests.made_up_results import PROVENANCE, TIERS, summary_of

SETUP = AdaptedSetup("rbcs_f", 10, 0.1)
TIMING = {"time_of_station": [1.0, 2.0, 3.0, 4.0], "deadline": 12.0}
WEIGHTS = "a" * 64


class PairedRun(FinishedRun):
    """A finished run whose rounds are given: tau is reached in round 3, or never."""

    def rounds(self, columns: object = None) -> pd.DataFrame:
        """Three rounds of 9 time units, of which round 2 was not scored."""
        last = self.summary["overall_test_ba"]
        scores = {"round": [1, 2, 3], "val_ba": [0.4, None, last], "duration": [9.0, 9.0, 9.0]}
        return pd.DataFrame(scores)


def write_shared(folder: Path) -> None:
    """Write what the two runs of a pair must share: who was online, the times, the first model."""
    folder.mkdir(parents=True)
    np.save(folder / "availability.npy", np.ones((3, 4), dtype=bool))
    (folder / "timing.json").write_text(json.dumps(TIMING))
    built = {"event": "model_built", "data": {"first_weights_sha256": WEIGHTS}}
    (folder / "events.jsonl").write_text(json.dumps(built) + "\n")


def conditions_of(
    setup: AdaptedSetup, scenarios: Sequence[str], *overrides: str
) -> dict[str, ResolvedConfig]:
    """The complete config of both approaches in every scenario, by short name."""
    parts = {"mechanism": setup.mechanism, "K": setup.K, "rho": setup.rho}
    given = [f"exp3.adapted.{part}={value}" for part, value in parts.items()]
    return {
        one.label: load_config(
            "exp3", overrides=[*given, *overrides, *as_overrides({**one.settings})]
        )
        for one in compared_conditions(scenarios, setup)
    }


def paired_run(root: Path, config: ResolvedConfig, seed: int, **changed: object) -> FinishedRun:
    """A finished run under one config.

    The mechanism reaches every station and is as accurate as the baseline, but for luck.

    Args:
        root: the folder for the run's folder.
        config: its config.
        seed: its seed.
        **changed: summary fields with another value.
    """
    floor, luck = {"floor_slot_share": None, "n_below_rho": None}, 0.0
    if config.selection.mechanism != BASELINE:
        floor = {"min_u": 0.1, "floor_slot_share": 0.25, "n_below_rho": 0}
        # A little better under one seed and worse under the next, as chance would have it.
        luck = 0.001 * (seed + 1) * (-1) ** seed
    folder = root / config.condition_id() / f"seed_{seed}"
    write_shared(folder)
    scores = {"overall_test_ba": 0.6 + 0.01 * seed + luck}
    run = PairedRun(folder, summary_of(config, seed) | scores | floor | changed)
    run.__dict__.update(config=config, tiers=TIERS, provenance=PROVENANCE)
    return run


def report_input(
    root: Path,
    setup: AdaptedSetup = SETUP,
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] = range(10),
    *overrides: str,
) -> ReportInput:
    """What the report of Experiment 3 gets when every planned run is finished.

    Args:
        root: a project root for the run folders.
        setup: what the baseline is compared with. What is not ``by_hand`` counts as chosen.
        scenarios: other scenarios than the eight.
        seeds: the seeds.
        *overrides: further ``--set`` values.
    """
    own = load_config("exp3")
    names = list(scenarios or own.exp3.scenarios)
    parts = {"mechanism": setup.mechanism, "K": setup.K, "rho": setup.rho}
    given = [f"exp3.adapted.{part}={parts[part]}" for part in setup.by_hand]
    if list(seeds) != own.exp.seeds:
        given.append(f"exp.seeds={list(seeds)}")
    if scenarios:
        given.append(f"exp3.scenarios={json.dumps(names)}")
    config = load_config("exp3", overrides=[*given, *overrides])
    conditions = conditions_of(setup, names, *given, *overrides)
    return ReportInput(
        own=own,
        config=config,
        conditions=conditions,
        runs=[paired_run(root / "runs", one, s) for one in conditions.values() for s in seeds],
        from_before={
            f"exp3.adapted.{part}": value
            for part, value in parts.items()
            if part not in setup.by_hand
        },
        results=root / "results",
    )
