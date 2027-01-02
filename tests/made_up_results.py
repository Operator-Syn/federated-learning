"""Finished runs of Experiment 1 that exist only in memory, for the tests of tables and figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.exp1 import scenario_condition
from ambagai.experiments.planner import as_overrides
from ambagai.logging.finished_run import FinishedRun

# A run of commit c0 on a processor P with AVX2, and the data it read.
PROVENANCE = {
    "data_manifests": {"clients": "a"},
    "git": {"commit": "c0", "dirty": False},
    "versions": {"torch": "2"},
    "arithmetic": {"processor": "P", "torch": {"instructions": "AVX2"}},
}
TIERS = ["high", "medium", "low", "low"]


def config_of(label: str, *overrides: str) -> ResolvedConfig:
    """The config of Experiment 1 under one scenario."""
    settings = [*overrides, *as_overrides(scenario_condition(label).settings)]
    return load_config("exp1", overrides=settings)


def summary_of(config: ResolvedConfig, seed: int) -> dict[str, Any]:
    """The measures of a made-up run with four stations; ``overall_test_ba`` rises with the seed."""
    return {
        "condition_id": config.condition_id(),
        "config_hash": config.config_hash(),
        "seed": seed,
        "T": 3,
        "D": 12.0,
        "n_stations_d_gt_D": 0,
        "final_model_hash": "f" * 64,
        "has_skipped_trainings": False,
        "overall_test_ba": 0.6 + 0.1 * seed,
        "overall_val_ba_final": 0.6,
        "u": [0.3, 0.2, 0.1, 0.0],
        "min_u": 0.0,
        "n_below_target": 1,
        "tier_mean_u": {"high": 0.3, "medium": 0.2, "low": 0.05},
        "station_test_ba": [0.5, 0.6, 1.0, None],
        "station_ba_flags": {"2": ["below_usual"], "3": ["below_usual", "usual", "surge"]},
        "tier_mean_ba": {"high": 0.5, "medium": 0.6, "low": 1.0},
        "tier_gap_ba": -0.5,
        "tier_n_flagged": {"high": 0, "medium": 0, "low": 2},
        "tier_recall": {"high": [0.2, 0.4, 0.9], "medium": [0.2, 0.8, 0.8], "low": [None, 1, 1]},
        "lowest10_mean_ba": 0.5,
        "mean_round_duration": 9.0,
    }


class MadeUpRun(FinishedRun):
    """A finished run without a folder: what it would read from files is given instead."""

    def rounds(self, columns: object = None) -> pd.DataFrame:
        """Three rounds, of which round 2 was not scored."""
        last = self.summary["overall_test_ba"]
        return pd.DataFrame({"round": [1, 2, 3], "val_ba": [0.4, None, last]})


def made_up_run(label: str, seed: int, *overrides: str, **changed: object) -> FinishedRun:
    """A finished run of the baseline.

    Args:
        label: its scenario.
        seed: its seed.
        overrides: settings that are not Experiment 1's own.
        changed: summary fields with another value.
    """
    config = config_of(label, *overrides)
    run = MadeUpRun(Path("nowhere"), summary_of(config, seed) | changed)
    run.__dict__.update(config=config, tiers=TIERS, provenance=PROVENANCE)
    return run
