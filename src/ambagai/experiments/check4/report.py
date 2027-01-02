"""Write the report, the table and the figure of validation check 4.

``check4.md`` is for a reader, ``check4.csv`` has one row per station of every case, and
``check4.png`` shows how each mechanism gets to where its paper says; a trial has ``_trial`` in the
names. ``check4.meta.json`` names the seed and the settings that were drawn with. None of them has a
time in it, so the same seed and settings give the same files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.check4.faults import Rejection
from ambagai.experiments.check4.figure import draw_figure
from ambagai.experiments.check4.judge_f3ast import TOY_NAIVE, toy_rates
from ambagai.experiments.check4.judge_rbcs_f import round_seconds, total_queues
from ambagai.experiments.check4.outcomes import Outcome, Outcomes
from ambagai.experiments.validation import (
    Rule,
    file_stem,
    rules_table,
    trial_sentence,
    verdict_word,
    write_report,
)
from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import write_origin

CHECK = "check4"

# The text of the report, with a {name} for every number and table.
TEMPLATE = "report_template.md"


@dataclass(frozen=True)
class Judged:
    """Everything found about one mechanism.

    Attributes:
        name: how the thesis writes it.
        outcomes: the played cases.
        rules: its rules with their outcomes.
        rejections: how its broken versions were judged.
    """

    name: str
    outcomes: Outcomes
    rules: tuple[Rule, ...]
    rejections: tuple[Rejection, ...]


@dataclass(frozen=True)
class Findings:
    """Everything the report is made from.

    Attributes:
        config: the check's config.
        seed: the seed.
        rules: all rules, with the mechanism's name in front.
        judged: F3AST, RBCS-F and E3CS, in this order.
        trial: what makes this check a trial; empty for the real one.
    """

    config: ResolvedConfig
    seed: int
    rules: Sequence[Rule]
    judged: Sequence[Judged]
    trial: Sequence[str] = ()


# ------------------------------------------------------------------------------------ the numbers
def _reported_state(outcome: Outcome) -> np.ndarray:
    """Return the rate, queue or chance the mechanism reported, whichever it has."""
    empty = np.full(outcome.stage.online.shape, np.nan)
    return next(iter(outcome.played.states.values()), empty)


def station_rows(name: str, outcome: Outcome, run_length: int) -> pd.DataFrame:
    """Describe every station of a case.

    Args:
        name: the mechanism.
        outcome: the played case.
        run_length: how many rounds a run of the study has.

    Returns:
        One row per station. ``state`` is the average rate, queue or chance.
    """
    stage, played = outcome.stage, outcome.played
    returned = np.maximum(played.returned.sum(axis=0), 1)
    return pd.DataFrame(
        {
            "mechanism": name,
            "case": outcome.case.key,
            "group": stage.groups,
            "station": np.arange(stage.stations),
            "data_share": stage.shares,
            "online": stage.online.mean(axis=0),
            "selected": played.frequency,
            "selected_in_one_run": played.selected[:run_length].mean(axis=0),
            "state": _reported_state(outcome).mean(axis=0),
            "mean_weight": played.weights.sum(axis=0) / returned,
        }
    )


def all_station_rows(findings: Findings) -> pd.DataFrame:
    """Stack the stations of every case of every mechanism."""
    parts = [
        station_rows(one.name, outcome, findings.config.fl.T)
        for one in findings.judged
        for outcome in one.outcomes.values()
    ]
    return pd.concat(parts, ignore_index=True)


# ------------------------------------------------------------------------------------- the tables
def _table(rows: pd.DataFrame) -> str:
    """Write rows as Markdown, every cell as it is."""
    return rows.to_markdown(index=False, disable_numparse=True)


def _group_table(judged: Judged, state: str, run_length: int) -> str:
    """Average the stations of every group in every case.

    Args:
        judged: the mechanism.
        state: what its state is called in the report.
        run_length: how many rounds a run of the study has.

    Returns:
        Markdown.
    """
    tables = []
    for outcome in judged.outcomes.values():
        rows = station_rows(judged.name, outcome, run_length)
        groups = rows.groupby("group", sort=False).mean(numeric_only=True)
        tables.append(
            pd.DataFrame(
                {
                    "Settings": outcome.case.title,
                    "Stations": groups.index,
                    "Online": groups["online"].map("{:.3f}".format),
                    "Selected": groups["selected"].map("{:.3f}".format),
                    f"In the first {run_length} rounds": groups["selected_in_one_run"].map(
                        "{:.3f}".format
                    ),
                    state: groups["state"].map("{:.3f}".format),
                }
            )
        )
    return _table(pd.concat(tables, ignore_index=True))


def _tradeoff_table(outcomes: Outcomes) -> str:
    """Set the round time beside the queues and the station that waits longest, per case."""
    ones = list(outcomes.values())
    return _table(
        pd.DataFrame(
            {
                "Settings": [one.case.title for one in ones],
                "V": [f"{one.case.expected['tradeoff']:g}" for one in ones],
                "Seconds per round": [f"{round_seconds(one):.1f}" for one in ones],
                "All queues together, at the end": [f"{total_queues(one)[-1]:.0f}" for one in ones],
                "Promised share": [f"{one.case.expected['target']:.3f}" for one in ones],
                "Lowest share of a station": [f"{one.played.frequency.min():.3f}" for one in ones],
            }
        )
    )


def _fault_table(judged: Sequence[Judged]) -> str:
    """Say of every planted mistake which rules it broke."""
    rejections = [rejection for one in judged for rejection in one.rejections]
    return _table(
        pd.DataFrame(
            {
                "Mechanism": [r.mechanism for r in rejections],
                "Mistake": [r.fault.mistake for r in rejections],
                "Rules broken": [f"{len(r.broken_rules)} of {len(r.rules)}" for r in rejections],
                "First one broken": [(r.broken_rules or ["none"])[0] for r in rejections],
                "Result": ["rejected" if r.caught else "ACCEPTED" for r in rejections],
            }
        )
    )


# -------------------------------------------------------------------------------------- the files
def report_text(findings: Findings, figure: str) -> str:
    """Write the whole report.

    Args:
        findings: the findings.
        figure: the figure's file name.

    Returns:
        Markdown.
    """
    f3ast, rbcs_f, e3cs = findings.judged
    config, run_length = findings.config, findings.config.fl.T
    study_minimum = e3cs.outcomes["study"].case.expected["minimum"]
    toy = toy_rates(f3ast.outcomes["toy"])
    template = resources.files(__package__).joinpath(TEMPLATE).read_text(encoding="utf-8")
    return template.format(
        verdict=verdict_word(all(rule.passed for rule in findings.rules)),
        trial=trial_sentence(findings.trial),
        seed=findings.seed,
        rules=rules_table(findings.rules),
        run_length=run_length,
        start_left=100 * (1 - 1 / run_length) ** run_length,
        toy_first=toy[0],
        toy_second=toy[1],
        naive_first=TOY_NAIVE[0],
        naive_second=TOY_NAIVE[1],
        f3ast=_group_table(f3ast, "Average rate", run_length),
        rbcs_f=_group_table(rbcs_f, "Average queue", run_length),
        tradeoff=_tradeoff_table(rbcs_f.outcomes),
        target=rbcs_f.outcomes["study"].case.expected["target"],
        k=config.fl.K,
        n_stations=sum(config.tiers.sizes),
        e3cs=_group_table(e3cs, "Average chance", run_length),
        minimum=study_minimum,
        faults=_fault_table(findings.judged),
        figure=figure,
    )


def write_files(folder: Path, findings: Findings) -> tuple[Path, ...]:
    """Write the three files, replacing those of an earlier check of the same kind.

    Args:
        folder: ``results/validation``.
        findings: the findings.

    Returns:
        The report, the table and the figure.
    """
    stem = file_stem(CHECK, findings.trial)
    figure = folder / f"{stem}.png"
    report = write_report(folder / f"{stem}.md", report_text(findings, figure.name))
    csv = all_station_rows(findings).to_csv(index=False, lineterminator="\n")
    table = write_report(folder / f"{stem}.csv", csv)
    f3ast, rbcs_f, e3cs = (one.outcomes for one in findings.judged)
    write_whole(figure, draw_figure(f3ast, rbcs_f, e3cs, findings.config.fl.T))
    drawn = {"seed": findings.seed, "config_hash": findings.config.config_hash()}
    write_origin(folder, stem, "Validation check 4", (), findings.trial, drawn=drawn)
    return report, table, figure
