"""Finished runs of Experiment 3 in folders that hold only what the report reads there."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
    setup: AdaptedSetup, scenarios: Sequence[str], *overrides: str, experiment: str = "exp3"
) -> dict[str, ResolvedConfig]:
    """The complete config of both approaches in every scenario, by short name."""
    parts = {"mechanism": setup.mechanism, "K": setup.K, "rho": setup.rho}
    given = [f"exp3.adapted.{part}={value}" for part, value in parts.items()]
    return {
        one.label: load_config(
            experiment, overrides=[*given, *overrides, *as_overrides({**one.settings})]
        )
        for one in compared_conditions(scenarios, setup)
    }


@dataclass(frozen=True)
class Fate:
    """How the mechanism does in a scenario.

    Attributes:
        min_u: its lowest participation rate; the baseline has 0.05 everywhere.
        ba: how much its test balanced accuracy is above the baseline's under every seed.
        changed: summary fields with another value.
    """

    min_u: float = 0.1
    ba: float = 0.0
    changed: Mapping[str, object] = field(default_factory=dict)


def paired_run(root: Path, config: ResolvedConfig, seed: int, fate: Fate = Fate()) -> FinishedRun:
    """A finished run under one config. The baseline has no floor and no fate.

    Args:
        root: the folder for the run's folder.
        config: its config.
        seed: its seed.
        fate: how the mechanism does.
    """
    fields: dict[str, object] = {"min_u": 0.05, "floor_slot_share": None, "n_below_rho": None}
    score = 0.6 + 0.01 * seed
    if config.selection.mechanism != BASELINE:
        fields = {"min_u": fate.min_u, "floor_slot_share": 0.25, "n_below_rho": 0}
        fields |= fate.changed
        # A little better under one seed and worse under the next, as chance would have it.
        score += fate.ba + 0.001 * (seed + 1) * (-1) ** seed
    folder = root / config.condition_id() / f"seed_{seed}"
    write_shared(folder)
    run = PairedRun(folder, summary_of(config, seed) | {"overall_test_ba": score} | fields)
    run.__dict__.update(config=config, tiers=TIERS, provenance=PROVENANCE)
    return run


def report_input(
    root: Path,
    setup: AdaptedSetup = SETUP,
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] = range(10),
    *overrides: str,
    fates: Mapping[str, Fate] | None = None,
    experiment: str = "exp3",
) -> ReportInput:
    """What the report of Experiment 3 gets when every planned run is finished.

    Args:
        root: a project root for the run folders.
        setup: what the baseline is compared with. What is not ``by_hand`` counts as chosen.
        scenarios: other scenarios than the eight.
        seeds: the seeds.
        *overrides: further ``--set`` values.
        fates: how the mechanism does in some scenarios. In the others it reaches more stations and
            is as accurate as the baseline, but for luck.
        experiment: whose settings the runs have: Experiment 3, or a sensitivity variant.
    """
    own = load_config(experiment)
    names = list(scenarios or own.exp3.scenarios)
    parts = {"mechanism": setup.mechanism, "K": setup.K, "rho": setup.rho}
    given = [f"exp3.adapted.{part}={parts[part]}" for part in setup.by_hand]
    if list(seeds) != own.exp.seeds:
        given.append(f"exp.seeds={list(seeds)}")
    if scenarios:
        given.append(f"exp3.scenarios={json.dumps(names)}")
    config = load_config(experiment, overrides=[*given, *overrides])
    conditions = conditions_of(setup, names, *given, *overrides, experiment=experiment)
    return ReportInput(
        own=own,
        config=config,
        conditions=conditions,
        runs=[
            paired_run(root / "runs", one, seed, (fates or {}).get(label.split(",")[0], Fate()))
            for label, one in conditions.items()
            for seed in seeds
        ],
        from_before={
            f"exp3.adapted.{part}": value
            for part, value in parts.items()
            if part not in setup.by_hand
        },
        results=root / "results",
    )
