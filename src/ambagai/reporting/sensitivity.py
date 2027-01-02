"""The report of a sensitivity run: the four tables of Experiment 3 under one changed setting.

They come from the same functions as those of Experiment 3, have the same names and columns, and
every title names the variant. There are no figures: these runs are here to say whether a finding
keeps its direction, which T-sens shows for all variants together. Two things are special:

- a variant that drops late updates has one more table, T-late
  (:mod:`ambagai.reporting.late_table`);
- with ``tiers.assignment: random`` a station has another tier under each seed. The means per tier
  are then means over whichever stations were in it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.sensitivity import describe_variant, variant_conditions
from ambagai.reporting.catalog import Report, ReportInput
from ambagai.reporting.exp3 import about_compared, write_tables
from ambagai.reporting.exp3_compared import Compared, compare_runs
from ambagai.reporting.interval_cells import for_csv, for_reader
from ambagai.reporting.late_table import ABOUT, NAME, late_rows
from ambagai.reporting.tables import write_table
from ambagai.reporting.trial import TRIAL_FOLDER


def report_conditions(config: ResolvedConfig) -> dict[str, Mapping[str, object]]:
    """List both approaches in every scenario, and the runs for an own tau.

    Args:
        config: the variant's config with the choice of Experiment 2.

    Returns:
        For each condition's short name the settings that make it.
    """
    return {condition.label: condition.settings for condition in variant_conditions(config)}


def _about_variant(variant: str) -> str:
    """Tell a reader that this is not the main comparison, and what is another one here."""
    return (
        f"This repeats Experiment 3 as the sensitivity variant {variant}. It shows whether the "
        "findings of Experiment 3 keep their direction, and is no second answer to RQ5."
    )


def _write_late_table(
    folder: Path, found: Compared, about: Sequence[str], remark: str
) -> list[Path]:
    """Write T-late where late updates are dropped.

    Args:
        folder: where it goes.
        found: the comparison.
        about: what every table says about the comparison and its runs.
        remark: added to the title.

    Returns:
        Its Markdown file; nothing for a variant in which every update counts.
    """
    if not found.config.timing.timeout_reachable:
        return []
    rows = late_rows(found.pairs, found.config.stats.ci)
    path = write_table(
        folder,
        NAME,
        for_csv(rows),
        f"{NAME}: how often selected stations were too late{remark}",
        found.runs,
        found.why_trial,
        [ABOUT, *about],
        shown=for_reader(rows),
    )
    return [path]


def write(folder: Path, data: ReportInput) -> list[Path]:
    """Write every table of one variant.

    Args:
        folder: its result folder, for example ``results/sensitivity_surge13``.
        data: the settings and the finished runs.

    Returns:
        The Markdown files.

    Raises:
        GroupError: when no run fits, or two runs of a pair did not meet the same conditions.
        FinishedRunError: when a run lacks a value that is needed.
        PairError: when the runs of a comparison cannot be paired.
    """
    found, variant = compare_runs(data), describe_variant(data.config)
    # The setup comes first, because every table begins with it.
    setup, *rest = about_compared(found)
    about, remark = [setup, _about_variant(variant), *rest], f"; sensitivity variant {variant}"
    place = folder / TRIAL_FOLDER / found.setup.name if found.why_trial else folder
    return [
        *write_tables(place / "tables", found, about, remark),
        *_write_late_table(place / "tables", found, about, remark),
    ]


REPORT = Report(conditions=report_conditions, write=write)
