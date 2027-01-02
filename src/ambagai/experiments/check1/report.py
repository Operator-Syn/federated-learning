"""Write the report, the tables and the figure of validation check 1.

``check1.md`` is for a reader, ``check1.csv`` has the final scores of every seed, and
``check1_curves.csv`` every point behind ``check1.png`` and ``check1_training.png``.
``check1.meta.json`` names the federated runs behind them. A trial writes ``check1_trial.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pandas as pd

from ambagai.config.schema import N_CLIENTS, ResolvedConfig
from ambagai.experiments.check1.compare import Comparison, SeedCurves
from ambagai.experiments.check1.effort import EQUAL_PASSES, EQUAL_STEPS
from ambagai.experiments.check1.exact import ExactCase
from ambagai.experiments.check1.figure import curve_rows, draw_figure, draw_training
from ambagai.experiments.check1.overfitting import NEIGHBOURS, Overfitting, passes_to_show
from ambagai.experiments.check1.rules import IN_WORDS, is_close
from ambagai.experiments.validation import (
    Rule,
    file_stem,
    rules_table,
    trial_sentence,
    verdict_word,
    write_report,
)
from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import write_origin

CHECK = "check1"
TEMPLATE = "report_template.md"


@dataclass(frozen=True)
class Findings:
    """Everything the report is about.

    Attributes:
        config: the config of the federated runs.
        seeds: both trainings of every seed, at least one.
        comparisons: both ways of comparing, by name.
        exact: the case that has to be exact.
        wrong: the same case with every wrong average, by mistake.
        rules: the rules with their outcomes.
        overfitting: the pooled model's scores in training and in validation, pass by pass.
        commits: the versions of the code that made the runs.
        runs: the federated runs.
        trial: what makes this check a trial; empty for the real one.
    """

    config: ResolvedConfig
    seeds: Sequence[SeedCurves]
    comparisons: Mapping[str, Comparison]
    exact: ExactCase
    wrong: Mapping[str, ExactCase]
    rules: tuple[Rule, ...]
    overfitting: Overfitting
    commits: Sequence[str]
    runs: Sequence[FinishedRun] = ()
    trial: Sequence[str] = ()


def _table(rows: pd.DataFrame) -> str:
    """Write rows as Markdown, every cell as it is."""
    return rows.to_markdown(index=False, disable_numparse=True)


def _comparison_rows(findings: Findings) -> pd.DataFrame:
    """Set both comparisons beside each other."""
    limits, effort = findings.config.validation, findings.seeds[0].effort
    ways = findings.comparisons.values()
    return pd.DataFrame(
        {
            "Compared with": [IN_WORDS[way.name] for way in ways],
            "Pooled passes": [way.passes for way in ways],
            "Pooled steps": [f"{way.passes * effort.steps_per_pass:,}" for way in ways],
            "Federated": [f"{way.scores['federated'].mean():.3f}" for way in ways],
            "Pooled": [f"{way.scores['pooled'].mean():.3f}" for way in ways],
            "Gap": [f"{way.gap:+.3f}" for way in ways],
            f"Within {limits.check1_ba_tolerance:g}": [
                "yes" if is_close(way, limits) else "no" for way in ways
            ],
            "Decides": ["yes" if way.name == limits.check1_judged else "no" for way in ways],
        }
    )


def score_rows(comparisons: Mapping[str, Comparison]) -> pd.DataFrame:
    """List the final scores of every seed.

    Args:
        comparisons: both ways of comparing.

    Returns:
        One row per seed: ``seed``, ``federated``, ``pooled_equal_passes``, ``gap_equal_passes``,
        ``pooled_equal_steps`` and ``gap_equal_steps``.
    """
    scores = comparisons[EQUAL_PASSES].scores[["seed", "federated"]].copy()
    for name in (EQUAL_PASSES, EQUAL_STEPS):
        scores[f"pooled_{name}"] = comparisons[name].scores["pooled"]
        scores[f"gap_{name}"] = comparisons[name].scores["gap"]
    return scores


def _seed_rows(comparisons: Mapping[str, Comparison]) -> pd.DataFrame:
    """Write the scores of every seed for a reader."""
    scores = score_rows(comparisons)
    return pd.DataFrame(
        {
            "Seed": scores["seed"],
            "Federated": scores["federated"].map("{:.3f}".format),
            "Pooled, equal passes": scores["pooled_equal_passes"].map("{:.3f}".format),
            "Pooled, equal steps": scores["pooled_equal_steps"].map("{:.3f}".format),
        }
    )


def _wrong_rows(wrong: Mapping[str, ExactCase]) -> pd.DataFrame:
    """Say of every wrong average how far off its model ends."""
    return pd.DataFrame(
        {
            "Mistake in the average": list(wrong),
            "Apart, of the way moved": [f"{100 * case.share:.3g}%" for case in wrong.values()],
            "Result": ["ACCEPTED" if case.passed else "noticed" for case in wrong.values()],
        }
    )


def _overfitting_rows(findings: Findings) -> pd.DataFrame:
    """Give the pooled model's scores after a few passes, and say what is special about each."""
    found, equal = findings.overfitting, findings.seeds[0].effort.passes
    special = {found.peak: "highest in validation", equal[EQUAL_STEPS]: "equal steps"}
    shown = passes_to_show(found, list(equal.values()))
    rows = [found.at(passes) for passes in shown]
    return pd.DataFrame(
        {
            "Passes": shown,
            "Training loss": [f"{row['train_loss']:.3f}" for row in rows],
            "Training score": [f"{row['train_ba']:.3f}" for row in rows],
            "Validation score": [f"{row['val_ba']:.3f}" for row in rows],
            "Validation trend": [f"{row['val_trend']:.3f}" for row in rows],
            "": [special.get(passes, "") for passes in shown],
        }
    )


def overfitting_text(found: Overfitting) -> str:
    """Say from where on the pooled model overfits, or that it does not.

    Args:
        found: the pooled model's scores, pass by pass.

    Returns:
        One paragraph. The numbers are always given; overfitting is only named when they show it.
    """
    best, end = found.at(found.peak), found.at(found.last)
    text = (
        f"The validation trend is highest at pass {found.peak}. From there to pass {found.last} "
        f"the score on the training months goes from {best['train_ba']:.3f} to "
        f"{end['train_ba']:.3f} and the validation trend from {best['val_trend']:.3f} "
        f"to {end['val_trend']:.3f}."
    )
    if not found.is_seen:
        return (
            f"{text} It does not get better in training and worse in validation, so no overfitting."
        )
    return (
        f"{text} It gets better at the months it trains on and worse at the others: it overfits "
        f"from about pass {found.peak}. That part of a gap comes from training longer and not from "
        "having the records in one place."
    )


def _setting_rows(findings: Findings) -> pd.DataFrame:
    """List the settings that decide the scores, and which code made the runs."""
    config = findings.config
    shape = config.model.mlp.hidden if config.model.name == "mlp" else config.model.lstm.hidden_size
    rows = {
        "Model": f"{config.model.name}, hidden {shape}",
        "Input window": f"{config.features.input_window} months",
        "Local passes E": config.train.local_epochs,
        "Learning rate": f"{config.train.lr:g}",
        "Rounds T": config.fl.T,
        "Engine": config.engine.name,
        "Code": ", ".join(findings.commits),
    }
    return pd.DataFrame({"Setting": list(rows), "Value": [str(value) for value in rows.values()]})


def report_text(findings: Findings, stem: str) -> str:
    """Write the whole report.

    Args:
        findings: the findings.
        stem: how the names of the files begin.

    Returns:
        Markdown.
    """
    effort, exact = findings.seeds[0].effort, findings.exact
    template = resources.files(__package__).joinpath(TEMPLATE).read_text(encoding="utf-8")
    pooled_steps = effort.passes[EQUAL_PASSES] * effort.steps_per_pass
    return template.format(
        verdict=verdict_word(all(rule.passed for rule in findings.rules)),
        trial=trial_sentence(findings.trial),
        seeds=", ".join(str(one.seed) for one in findings.seeds),
        condition=findings.config.condition_id(),
        rules=rules_table(findings.rules),
        tolerance=findings.config.validation.check1_ba_tolerance,
        n_stations=N_CLIENTS,
        rounds=effort.rounds,
        local_epochs=effort.local_epochs,
        equal_passes=effort.passes[EQUAL_PASSES],
        equal_steps=effort.passes[EQUAL_STEPS],
        steps_per_round=effort.steps_per_round,
        federated_steps=effort.federated_steps,
        steps_per_pass=effort.steps_per_pass,
        exact_passes=effort.federated_steps / effort.steps_per_pass,
        pooled_steps=pooled_steps,
        times=pooled_steps / effort.federated_steps,
        comparisons=_table(_comparison_rows(findings)),
        seeds_table=_table(_seed_rows(findings.comparisons)),
        judged=IN_WORDS[findings.config.validation.check1_judged],
        overfitting=overfitting_text(findings.overfitting),
        overfitting_table=_table(_overfitting_rows(findings)),
        neighbours=NEIGHBOURS,
        exact_rounds=exact.rounds,
        apart=exact.apart,
        moved=exact.moved,
        share=100 * exact.share,
        wrong=_table(_wrong_rows(findings.wrong)),
        figure=f"{stem}.png",
        training_figure=f"{stem}_training.png",
        settings=_table(_setting_rows(findings)),
    )


def write_files(folder: Path, findings: Findings) -> tuple[Path, ...]:
    """Write the files, replacing those of an earlier check of the same kind.

    Args:
        folder: ``results/validation``.
        findings: the findings.

    Returns:
        The report, the scores, the curves and both figures.
    """
    stem = file_stem(CHECK, findings.trial)
    figures = {
        folder / f"{stem}.png": draw_figure(findings.seeds),
        folder / f"{stem}_training.png": draw_training(findings.seeds, findings.overfitting),
    }
    report = write_report(folder / f"{stem}.md", report_text(findings, stem))
    scores = score_rows(findings.comparisons).to_csv(index=False, lineterminator="\n")
    curves = curve_rows(findings.seeds).to_csv(index=False, lineterminator="\n")
    tables = [
        write_report(folder / f"{stem}.csv", scores),
        write_report(folder / f"{stem}_curves.csv", curves),
    ]
    for path, image in figures.items():
        write_whole(path, image)
    beside = [f"{stem}_training.png", f"{stem}_curves.csv"]
    write_origin(folder, stem, "Validation check 1", findings.runs, findings.trial, also=beside)
    return report, *tables, *figures
