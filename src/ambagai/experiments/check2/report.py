"""Write the report, the table and the figure of validation check 2.

``check2.md`` is for a reader, ``check2.csv`` has one row per station and scenario, and
``check2.png`` shows both; a trial has ``_trial`` in the names. ``check2.meta.json`` names the seed
and the settings that were drawn with. None of them has a time in it, so the same seed and settings
give the same files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pandas as pd

from ambagai.config.schema import ResolvedConfig, ValidationConfig
from ambagai.experiments.check2.figure import draw_figure
from ambagai.experiments.check2.measure import Measured, follows_original_rule, is_accepted
from ambagai.experiments.check2.wrong import Rejection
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

CHECK = "check2"

# The text of the report, with a {name} for every number and table.
TEMPLATE = "report_template.md"


@dataclass(frozen=True)
class Findings:
    """Everything the report is made from.

    Attributes:
        config: the check's config.
        seed: the seed.
        rules: the rules with their outcomes.
        measured: every condition, at least one.
        rejections: how the wrong generators were judged.
        trial: what makes this check a trial; empty for the real one.
    """

    config: ResolvedConfig
    seed: int
    rules: Sequence[Rule]
    measured: Sequence[Measured]
    rejections: Sequence[Rejection]
    trial: Sequence[str] = ()


def _share_text(value: float) -> str:
    """Write a share with four decimals, because the limits are about 0.01."""
    return f"{value:.4f}"


def _scenario_rows(measured: Sequence[Measured]) -> pd.DataFrame:
    """Summarise every condition by both rules."""
    return pd.DataFrame(
        {
            "Scenario": [m.label for m in measured],
            "Rounds": [f"{m.rounds:,}" for m in measured],
            "Stations inside": [
                f"{m.stations['inside'].sum()}/{len(m.stations)}" for m in measured
            ],
            "Largest gap": [_share_text(m.stations["gap"].abs().max()) for m in measured],
            "Online per round": [
                f"{m.stations['observed'].sum():.1f} ± {m.spread.observed:.2f}" for m in measured
            ],
            "Independent": [f"± {m.spread.expected:.2f}" for m in measured],
            "Result": [verdict_word(is_accepted(m)) for m in measured],
            "Outside own 99% interval": [
                f"{(~m.stations['inside_interval']).sum()}/{len(m.stations)}" for m in measured
            ],
            "Original rule": [
                "passes" if follows_original_rule(m) else "rejects" for m in measured
            ],
        }
    )


def _outage_text(value: float) -> str:
    """Write a length in rounds, or a dash where no outage is expected."""
    return "-" if pd.isna(value) else f"{value:.2f}"


def _tier_rows(measured: Sequence[Measured]) -> pd.DataFrame:
    """Set the average share and outage of every tier beside what was assigned."""
    tiers = pd.concat([m.tiers.assign(scenario=m.label) for m in measured], ignore_index=True)
    return pd.DataFrame(
        {
            "Scenario": tiers["scenario"],
            "Tier": tiers["tier"],
            "Stations": tiers["stations"],
            "Assigned": tiers["assigned"].map(_share_text),
            "Observed": tiers["observed"].map(_share_text),
            "Outages": tiers["outages"].map("{:,}".format),
            "Mean outage": tiers["mean_outage"].map(_outage_text),
            "L": tiers["expected_outage"].map(_outage_text),
        }
    )


def _wrong_rows(rejections: Sequence[Rejection]) -> pd.DataFrame:
    """Say of every wrong generator which limits it broke."""
    return pd.DataFrame(
        {
            "Imitates": [r.generator.imitates for r in rejections],
            "Mistake": [r.generator.mistake for r in rejections],
            "Stations outside": [(~r.measured.stations["inside"]).sum() for r in rejections],
            "Tiers outside": [(~r.measured.tiers["inside"]).sum() for r in rejections],
            "Outages outside": [(~r.measured.tiers["outage_inside"]).sum() for r in rejections],
            "Spread": ["inside" if r.measured.spread.inside else "outside" for r in rejections],
            "Result": ["rejected" if r.caught else "ACCEPTED" for r in rejections],
        }
    )


def _table(rows: pd.DataFrame) -> str:
    """Write rows as Markdown, every cell as it is."""
    return rows.to_markdown(index=False, disable_numparse=True)


def _sticky_example(limits: ValidationConfig, stickiness: float) -> str:
    """Work the number of S3 rounds out with the configured numbers."""
    factor = (1 + stickiness) / (1 - stickiness)
    return (
        f"With lambda = {stickiness:g} that is {1 + stickiness:g} / {1 - stickiness:g} = "
        f"{factor:g}. So S3 is drawn for {factor:g} x {limits.check2_rounds:,} = "
        f"{factor * limits.check2_rounds:,.0f} rounds,\nand the same limits hold for every "
        "scenario."
    )


def report_text(findings: Findings, figure: str) -> str:
    """Write the whole report.

    Args:
        findings: the findings.
        figure: the figure's file name.

    Returns:
        Markdown.
    """
    config, measured = findings.config, findings.measured
    limits, n_stations = config.validation, len(measured[0].stations)
    example_error = (0.25 / limits.check2_rounds) ** 0.5
    template = resources.files(__package__).joinpath(TEMPLATE).read_text(encoding="utf-8")
    return template.format(
        verdict=verdict_word(all(rule.passed for rule in findings.rules)),
        trial=trial_sentence(findings.trial),
        seed=findings.seed,
        conditions=len(measured),
        n_stations=n_stations,
        rules=rules_table(findings.rules),
        rounds=limits.check2_rounds,
        example_error=example_error,
        station_limit=limits.check2_station_limit,
        example_limit=limits.check2_station_limit * example_error,
        sticky_example=_sticky_example(limits, config.availability.S3_stickiness),
        scenarios=_table(_scenario_rows(measured)),
        tier_limit=limits.check2_tier_limit,
        outage=100 * limits.check2_outage_tolerance,
        spread=100 * limits.check2_spread_tolerance,
        all_inside=100 * 0.99**n_stations,
        tiers=_table(_tier_rows(measured)),
        wrong=_table(_wrong_rows(findings.rejections)),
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
    stations = stack_stations(findings.measured)
    figure = folder / f"{stem}.png"
    report = write_report(folder / f"{stem}.md", report_text(findings, figure.name))
    csv = stations.to_csv(index=False, lineterminator="\n")
    table = write_report(folder / f"{stem}.csv", csv)
    write_whole(figure, draw_figure(stations))
    drawn = {"seed": findings.seed, "config_hash": findings.config.config_hash()}
    write_origin(folder, stem, "Validation check 2", (), findings.trial, drawn=drawn)
    return report, table, figure


def stack_stations(measured: Sequence[Measured]) -> pd.DataFrame:
    """Stack the station rows of every condition.

    Args:
        measured: the conditions.

    Returns:
        The rows, with ``scenario`` and ``rounds`` as the first columns.
    """
    parts = [m.stations.assign(scenario=m.label, rounds=m.rounds) for m in measured]
    joined = pd.concat(parts, ignore_index=True)
    first = ["scenario", "rounds"]
    return joined[first + [name for name in joined.columns if name not in first]]
