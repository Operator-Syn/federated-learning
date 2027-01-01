"""Write the report, the table and the figure of validation check 3.

``check3.md`` is for a reader, ``check3.csv`` has one row per seed and round, and ``check3.png``
shows both. ``check3.meta.json`` names the runs behind them. A trial writes ``check3_trial.*``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.check3.audit import Audit
from ambagai.experiments.check3.figure import draw_figure
from ambagai.experiments.check3.wrong import (
    BACK_ROUND,
    BACK_STATIONS,
    CUT_STATIONS,
    CUT_TO,
    PLACES,
    RHO,
)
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
from ambagai.metrics.participation import stations_below
from ambagai.reporting.origin import write_origin

CHECK = "check3"
TITLE = "Validation check 3: is the participation floor kept?"

# The text of the report, with a {name} for every number and table.
TEMPLATE = "report_template.md"
# The round of the worked example in the text.
_EXAMPLE_ROUND = 40


@dataclass(frozen=True)
class Findings:
    """Everything the report is made from.

    Attributes:
        config: the config of the runs.
        runs: the runs, one per seed, at least one.
        audits: the audit of each.
        right: the replay with the right floor.
        wrong: the audit of every planted mistake.
        rules: the rules with their outcomes.
        trial: what makes this check a trial; empty for the real one.
    """

    config: ResolvedConfig
    runs: Sequence[FinishedRun]
    audits: Sequence[Audit]
    right: Audit
    wrong: Mapping[str, Audit]
    rules: tuple[Rule, ...]
    trial: Sequence[str] = ()


def _table(rows: pd.DataFrame) -> str:
    """Write rows as Markdown, every cell as it is."""
    return rows.to_markdown(index=False, disable_numparse=True)


def _run_rows(audits: Sequence[Audit]) -> pd.DataFrame:
    """Say of every run what the floor did."""
    return pd.DataFrame(
        {
            "Seed": [one.record.seed for one in audits],
            "Left out": [len(one.left_out) for one in audits],
            "Passed over": [len(one.passed_over) for one in audits],
            "More than K behind": [len(one.over_full) for one in audits],
            "Order mattered": [len(one.order_mattered) for one in audits],
            "Most behind at once": [
                max(len(entry.behind) for entry in one.rounds) for one in audits
            ],
            "Places through the floor": [f"{100 * one.floor_share:.1f}%" for one in audits],
            "Lowest selection rate": [f"{one.selection_rates.min():.3f}" for one in audits],
            "Ended below the floor": [
                len(stations_below(one.selection_rates, one.record.rho)) for one in audits
            ],
        }
    )


def _wrong_rows(wrong: Mapping[str, Audit]) -> pd.DataFrame:
    """Say of every planted mistake which rules it broke, and in how many rounds."""
    audits = wrong.values()
    return pd.DataFrame(
        {
            "Mistake": list(wrong),
            "Online list": [len(one.other_online) for one in audits],
            "Number selected": [len(one.wrong_size) for one in audits],
            "Left out": [len(one.left_out) for one in audits],
            "Passed over": [len(one.passed_over) for one in audits],
            "Floor's log": [len(one.other_words) for one in audits],
            "Result": ["ACCEPTED" if one.accepted else "rejected" for one in audits],
        }
    )


def round_table(audits: Sequence[Audit]) -> pd.DataFrame:
    """List every round of every run, for ``check3.csv``.

    Args:
        audits: one per seed.

    Returns:
        One row per seed and round. Lists of stations are positions with spaces between them.
    """
    return pd.DataFrame(
        [
            {
                "seed": one.record.seed,
                "round": entry.number,
                "online": int(one.record.drawn[entry.number - 1].sum()),
                "behind": len(entry.behind),
                "selected_from_behind": len(entry.taken),
                "waiting": " ".join(map(str, entry.waiting)),
                "left_out": " ".join(map(str, entry.left_out)),
                "passed_over": " ".join(map(str, entry.passed_over)),
                "order_mattered": entry.order_matters,
                "deficit": entry.deficit,
            }
            for one in audits
            for entry in one.rounds
        ]
    )


def report_text(findings: Findings, figure: str) -> str:
    """Write the whole report.

    Args:
        findings: the findings.
        figure: the figure's file name.

    Returns:
        Markdown.
    """
    config, rho = findings.config, findings.config.effective_rho
    template = resources.files(__package__).joinpath(TEMPLATE).read_text(encoding="utf-8")
    return template.format(
        verdict=verdict_word(all(rule.passed for rule in findings.rules)),
        mechanism=config.selection.mechanism,
        rho=rho,
        scenario=config.availability.scenario,
        places=config.fl.K,
        rounds=config.fl.T,
        seeds=", ".join(str(one.record.seed) for one in findings.audits),
        trial=trial_sentence(findings.trial),
        rules=rules_table(findings.rules),
        example_t=_EXAMPLE_ROUND,
        example_due=rho * _EXAMPLE_ROUND,
        runs=_table(_run_rows(findings.audits)),
        due_at_end=rho * config.fl.T,
        replay_rounds=len(findings.right.rounds),
        replay_places=PLACES,
        replay_rho=RHO,
        cut_stations=CUT_STATIONS,
        back_stations=BACK_STATIONS,
        back_round=BACK_ROUND,
        cut_to=CUT_TO,
        wrong=_table(_wrong_rows(findings.wrong)),
        right="accepted" if findings.right.accepted else "REJECTED",
        figure=figure,
    )


def write_files(folder: Path, findings: Findings) -> tuple[Path, ...]:
    """Write the files, replacing those of an earlier check of the same kind.

    Args:
        folder: ``results/validation``.
        findings: the findings.

    Returns:
        The report, the table and the figure.
    """
    stem = file_stem(CHECK, findings.trial)
    figure = folder / f"{stem}.png"
    report = write_report(folder / f"{stem}.md", report_text(findings, figure.name))
    csv = round_table(findings.audits).to_csv(index=False, lineterminator="\n")
    table = write_report(folder / f"{stem}.csv", csv)
    write_whole(figure, draw_figure(findings.audits, [run.tiers for run in findings.runs]))
    write_origin(folder, stem, TITLE, findings.runs, findings.trial)
    return report, table, figure
