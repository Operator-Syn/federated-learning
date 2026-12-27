"""Tune the model and its training with the baseline under full availability (Ch3 3.4.10).

The rule was fixed before the first run (plan chapter 08, "Tuning"):

1. every combination of the grid runs with every tuning seed;
2. the score of a run is the pooled validation balanced accuracy of its final model, after round T;
3. the combination with the highest mean score over the seeds is chosen, the MLP and the LSTM
   compared in the same list.

``ASSUMPTION`` for a tie: the smaller model, then fewer local epochs, then the shorter window. The
test months are never read here (:mod:`ambagai.experiments.scores`).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.bandwidth import equal_time_bandwidth, typical_rows
from ambagai.experiments.catalog import Conclusion, Experiment, Results
from ambagai.experiments.planner import Condition, Job, PlanError
from ambagai.experiments.scores import final_score, parameter_count, score_curve
from ambagai.logging.events import log_event
from ambagai.logging.finished_run import open_run
from ambagai.models.params import BYTES_PER_PARAMETER
from ambagai.reporting.tables import write_table
from ambagai.training.prepared import read_json

_LOG = logging.getLogger(__name__)

# Names in exp.tuning_grid -> the config key they vary, for every model.
_FOR_EVERY_MODEL = {
    "input_window": "features.input_window",
    "local_epochs": "train.local_epochs",
    "lr": "train.lr",
}
# The same for the sizes of one model's hidden layers. A new model is one more line here and one
# more list in the grid.
_HIDDEN_OF = {
    "mlp": ("mlp_hidden", "model.mlp.hidden"),
    "lstm": ("lstm_hidden", "model.lstm.hidden_size"),
}
# What makes a validation row the same row in two variants of the prepared data.
_ROW_KEY = ["station_id", "medicine", "period", "y"]
# Rounds averaged in the column that shows how much the last round alone says.
_LAST_ROUNDS = 10
_DIGITS_OF_A_TIE = 12
# Means closer than this are not told apart (plan chapter 15): about two validation rows.
_NOISE = 0.03
# The smallest step of a score: one of the 23 below-usual validation rows is 1/23 of that level's
# recall, and the recall is a third of the score.
_NOTES = (
    "The rule looks at val_ba_mean alone: the mean over the seeds of the balanced accuracy after "
    "the last round, on the pooled validation months. val_ba_sd is the standard deviation over the "
    "seeds. The mean over the last rounds is shown for information.",
    "One of the few below-usual validation rows moves a single score by about 0.014, so neighbours "
    "in this list are often not really different. behind_first says how much lower the mean is "
    f"than the first one's; below about {_NOISE:g} the difference is noise.",
)


# ----------------------------------------------------------------------------------------- the grid
def _hidden_text(hidden: object) -> str:
    """Write the sizes of the hidden layers: ``[64, 32]`` as ``64/32`` and ``32`` as ``32``."""
    return "/".join(map(str, hidden)) if isinstance(hidden, list) else str(hidden)


def _condition(model: str, hidden: object, window: int, epochs: int, lr: float) -> Condition:
    """Describe one combination of the grid.

    Args:
        model: ``model.name``.
        hidden: the sizes of its hidden layers.
        window: months of history in the inputs.
        epochs: E, local epochs.
        lr: the learning rate.

    Returns:
        The condition.
    """
    return Condition(
        label=f"{model} {_hidden_text(hidden)}, window {window}, E {epochs}, lr {lr:g}",
        settings={
            "model.name": model,
            _HIDDEN_OF[model][1]: hidden,
            _FOR_EVERY_MODEL["input_window"]: window,
            _FOR_EVERY_MODEL["local_epochs"]: epochs,
            _FOR_EVERY_MODEL["lr"]: lr,
        },
    )


def grid_conditions(grid: Mapping[str, Sequence]) -> list[Condition]:
    """List every combination of the tuning grid.

    Args:
        grid: ``exp.tuning_grid``.

    Returns:
        The conditions: every model with each of its sizes, window, epochs and learning rate. With
        three sizes, two windows, three E and three learning rates that is 54 per model.
    """
    shared = [grid[name] for name in _FOR_EVERY_MODEL]
    return [
        _condition(model, hidden, *values)
        for model, (sizes, _) in _HIDDEN_OF.items()
        for hidden in grid.get(sizes, [])
        for values in product(*shared)
    ]


# ------------------------------------------------------------------------------------ the same rows
def _validation_rows(root: Path) -> pd.DataFrame:
    """Read which station, medicine, month and level the validation rows of a data variant are.

    Args:
        root: the variant's root.

    Returns:
        One line per row, in an order that does not depend on the variant.
    """
    rows = pd.read_parquet(
        root / "data/processed/clients/pooled_val.parquet",
        columns=_ROW_KEY,
    )
    return rows.sort_values(_ROW_KEY, ignore_index=True)


def check_same_validation_rows(data_roots: Sequence[Path]) -> None:
    """Stop when the data variants would score the models on different validation rows.

    A longer input window needs more history. If it lost rows for that, its score would come from
    other months than the score of the shorter window, and the two could not be compared.

    Args:
        data_roots: the root of every variant.

    Raises:
        PlanError: when two variants differ in a row or its level.
    """
    first, *others = [_validation_rows(root) for root in data_roots]
    if not all(first.equals(other) for other in others):
        raise PlanError(
            "the data variants of this experiment have different validation rows, so their scores "
            "cannot be compared; score them on the rows they share"
        )
    log_event(
        _LOG,
        "same_validation_rows",
        f"{len(data_roots)} data variants have the same {len(first)} validation rows",
        variants=len(data_roots),
        rows=len(first),
        stations=int(first["station_id"].nunique()),
        months=sorted(map(str, first["period"].unique())),
    )


# -------------------------------------------------------------------------------------- the ranking
@dataclass(frozen=True)
class Scored:
    """One combination with what its runs scored on the validation months.

    Attributes:
        condition: the combination.
        jobs: its runs, one per seed.
        scores: the final validation balanced accuracy of each run.
        late_mean: the mean over the last rounds of all its runs, for information.
        parameters: how many parameters the model has.
    """

    condition: Condition
    jobs: list[Job]
    scores: list[float]
    late_mean: float
    parameters: int

    @property
    def mean(self) -> float:
        """The mean score over the seeds, which the rule looks at."""
        return float(np.mean(self.scores))

    @property
    def spread(self) -> float:
        """The standard deviation over the seeds, NaN with a single seed."""
        return float(np.std(self.scores, ddof=1)) if len(self.scores) > 1 else float("nan")

    def setting(self, key: str) -> object:
        """Return one of the combination's settings by its dotted key."""
        return self.condition.settings[key]

    def rank_key(self) -> tuple[object, ...]:
        """Return what the combinations are sorted by: the rule, then the order in a tie."""
        return (
            -round(self.mean, _DIGITS_OF_A_TIE),
            self.parameters,
            self.setting("train.local_epochs"),
            self.setting("features.input_window"),
            self.condition.label,
        )


def _late_mean(folder: Path) -> float:
    """Average a run's validation scores over its last rounds."""
    return float(np.nanmean(score_curve(folder)[-_LAST_ROUNDS:]))


def score_conditions(jobs: Sequence[Job]) -> list[Scored]:
    """Collect the scores of every combination and put the best one first.

    Args:
        jobs: every run, all finished.

    Returns:
        The combinations by the rule of this module.
    """
    by_label: dict[str, list[Job]] = {}
    for job in jobs:
        by_label.setdefault(job.condition.label, []).append(job)
    scored = [
        Scored(
            condition=runs[0].condition,
            jobs=runs,
            scores=[final_score(run.folder) for run in runs],
            late_mean=float(np.mean([_late_mean(run.folder) for run in runs])),
            parameters=parameter_count(runs[0].folder),
        )
        for runs in by_label.values()
    ]
    return sorted(scored, key=Scored.rank_key)


def ranking_table(ranked: Sequence[Scored]) -> pd.DataFrame:
    """Lay out T-tune: one row per combination, the chosen one first.

    Args:
        ranked: the combinations in the order of the rule.

    Returns:
        The table.
    """
    rows = []
    for rank, one in enumerate(ranked, start=1):
        model = str(one.setting("model.name"))
        rows.append(
            {
                "rank": rank,
                "model": model,
                "hidden": _hidden_text(one.setting(_HIDDEN_OF[model][1])),
                "input_window": one.setting("features.input_window"),
                "local_epochs": one.setting("train.local_epochs"),
                "lr": f"{one.setting('train.lr'):g}",
                "parameters": one.parameters,
                "val_ba_mean": one.mean,
                "val_ba_sd": one.spread,
                "behind_first": ranked[0].mean - one.mean,
                **{f"seed_{job.seed}": s for job, s in zip(one.jobs, one.scores, strict=True)},
                f"val_ba_last_{_LAST_ROUNDS}_rounds": one.late_mean,
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------- the choice
def best_of_each_model(ranked: Sequence[Scored]) -> dict[str, Scored]:
    """Return the first combination of every model.

    Args:
        ranked: the combinations in the order of the rule.

    Returns:
        Model name to its best combination, the best model first.
    """
    best: dict[str, Scored] = {}
    for one in ranked:
        best.setdefault(str(one.setting("model.name")), one)
    return best


def close_to_first(ranked: Sequence[Scored]) -> list[Scored]:
    """Return the combinations whose mean cannot be told apart from the first one's.

    Args:
        ranked: the combinations in the order of the rule.

    Returns:
        Those less than ``_NOISE`` behind, without the first.
    """
    return [one for one in ranked[1:] if ranked[0].mean - one.mean < _NOISE]


def _log_choice(ranked: Sequence[Scored]) -> None:
    """Log the score of every combination, and why the first one was chosen.

    Args:
        ranked: the combinations in the order of the rule.
    """
    for rank, one in enumerate(ranked, start=1):
        log_event(
            _LOG,
            "setting_scored",
            f"rank {rank}: {one.condition.label}: mean {one.mean:.4f}",
            rank=rank,
            settings=dict(one.condition.settings),
            mean=one.mean,
            standard_deviation=one.spread,
            by_seed={str(job.seed): s for job, s in zip(one.jobs, one.scores, strict=True)},
            last_rounds_mean=one.late_mean,
            parameters=one.parameters,
        )
    chosen, others = ranked[0], ranked[1:]
    log_event(
        _LOG,
        "setting_chosen",
        f"chose {chosen.condition.label}: the highest mean final validation balanced accuracy, "
        f"{chosen.mean:.4f}",
        rule="highest mean final validation balanced accuracy over the tuning seeds",
        settings=dict(chosen.condition.settings),
        mean=chosen.mean,
        ahead_of_the_next=chosen.mean - others[0].mean if others else None,
        next=others[0].condition.label if others else None,
        not_told_apart=[one.condition.label for one in close_to_first(ranked)],
        best_of_each_model={
            name: {"label": one.condition.label, "mean": one.mean}
            for name, one in best_of_each_model(ranked).items()
        },
    )


def bandwidth_for(chosen: Scored, data_root: Path) -> float:
    """Work out the median bandwidth that goes with the chosen model and E (T-EXP-02b).

    Args:
        chosen: the chosen combination.
        data_root: the root of its prepared data, for the training rows of a typical station.

    Returns:
        ``timing.median_bandwidth``.
    """
    config = chosen.jobs[0].config
    rows = typical_rows(read_json(data_root / "data/processed/clients/manifest.json")["n_train"])
    size = chosen.parameters * BYTES_PER_PARAMETER
    epochs, unit = config.train.local_epochs, config.timing.median_time_per_sample
    bandwidth = equal_time_bandwidth(size, rows, epochs, unit)
    log_event(
        _LOG,
        "bandwidth_set",
        f"median bandwidth {bandwidth:g}: at a typical station with {rows:g} training rows the "
        f"training takes {rows * epochs * unit:g} and the upload {size / bandwidth:.4g}",
        rule="training and upload take equal time at a typical station (Q7)",
        model_bytes=size,
        typical_rows=rows,
        local_epochs=epochs,
        median_time_per_sample=unit,
        median_bandwidth=bandwidth,
    )
    return bandwidth


def _describe(one: Scored) -> str:
    """Say what a combination scored, with every seed."""
    seeds = ", ".join(f"{score:.3f}" for score in one.scores)
    return f"{one.condition.label}: {one.mean:.3f} (seeds {seeds})"


def _evidence(ranked: Sequence[Scored], bandwidth: float) -> list[str]:
    """Write the reasons for the decision log.

    Args:
        ranked: the combinations in the order of the rule.
        bandwidth: the bandwidth that follows from the chosen one.

    Returns:
        One point per line.
    """
    chosen, runs = ranked[0], sum(len(one.jobs) for one in ranked)
    of_models = "; ".join(_describe(one) for one in best_of_each_model(ranked).values())
    return [
        "- **Rule:** the highest mean pooled validation balanced accuracy after the last round, "
        "over the tuning seeds (Ch3 3.4.10, plan chapter 08). The test months were not read.",
        f"- **Chosen:** {_describe(chosen)}, {chosen.parameters:,} parameters.",
        *([f"- **Second:** {_describe(ranked[1])}."] if len(ranked) > 1 else []),
        f"- **Best of each model:** {of_models}.",
        f"- **How sure:** {len(close_to_first(ranked))} other combinations are less than "
        f"{_NOISE:g} behind, which is noise (plan chapter 15); they are at the top of T-tune.",
        f"- **Bandwidth:** {bandwidth:g}, so that training and upload take equal time at a typical "
        "station (Q7, T-EXP-02b).",
        "- **Decided by:** the rule above; Q7 by Yash (Dec 26)",
        f"- **Supporting runs:** `ambagai exp tuning`, {runs} runs: {len(ranked)} combinations, "
        f"baseline under S0, K = {chosen.jobs[0].config.fl.K}, {chosen.jobs[0].config.fl.T} "
        f"rounds, engine `{chosen.jobs[0].config.engine.name}`; table T-tune",
    ]


class Tuning(Experiment):
    """The tuning grid of the baseline (T-EXP-02), and the bandwidth that follows (T-EXP-02b)."""

    decision_title = "Model and local training settings chosen by the tuning grid"

    def seeds(self, config: ResolvedConfig) -> list[int]:
        """Return the tuning seeds instead of the ten seeds of the experiments."""
        return config.exp.tuning_seeds

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List every combination of ``exp.tuning_grid``."""
        return grid_conditions(config.exp.tuning_grid)

    def check_data(self, data_roots: Sequence[Path]) -> None:
        """Make sure that both input windows are scored on the same validation rows."""
        check_same_validation_rows(data_roots)

    def conclude(self, results: Results) -> Conclusion:
        """Rank the combinations, write T-tune and choose the first."""
        jobs = results.jobs
        ranked = score_conditions(jobs)
        _log_choice(ranked)
        chosen = ranked[0]
        bandwidth = bandwidth_for(chosen, results.data_roots[jobs.index(chosen.jobs[0])])
        table = write_table(
            results.tables,
            "T-tune",
            ranking_table(ranked),
            title="Tuning grid of the baseline under S0, best validation score first",
            runs=[open_run(job.folder) for job in jobs],
            why_trial=results.why_trial,
            notes=_NOTES,
        )
        return Conclusion(
            lines=[
                f"chosen: {_describe(chosen)}",
                *[f"best {name}: {_describe(o)}" for name, o in best_of_each_model(ranked).items()],
                f"timing.median_bandwidth: {bandwidth:g}",
            ],
            freeze={**chosen.condition.settings, "timing.median_bandwidth": bandwidth},
            evidence=_evidence(ranked, bandwidth),
            files=[table],
        )
