"""The robustness tables of the sensitivity runs: T-sens, T-sens-verdict and T-sens-flips (M8).

They answer the last part of RQ5: does what Experiment 3 found also hold when one thing is changed?
Nothing is trained and nothing is tested again. Every column is a comparison that
:mod:`ambagai.reporting.exp3_compared` made, and the rule is in :mod:`ambagai.stats.robustness`.

A table with an open column never looks complete: the title says how many variants are missing, the
column says why, no finding counts as robust, and every file is marked as a trial.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.reporting.exp3_compared import Compared
from ambagai.reporting.exp3_tables import COMPARED, EXPERIMENT
from ambagai.reporting.interval_cells import Row, for_csv, for_reader
from ambagai.reporting.looks import approach_name
from ambagai.reporting.one_change import more_than_one_change
from ambagai.reporting.robustness_tables import (
    MAIN,
    Progress,
    RunSet,
    finding_rows_to_read,
    finding_rows_to_use,
    flip_rows,
    flip_rows_to_read,
    same_tests_in,
    verdict_rows,
)
from ambagai.reporting.same_numbers import (
    about_same_numbers,
    about_same_verdicts,
    same_numbers,
)
from ambagai.reporting.sources import warn_of_sources
from ambagai.reporting.tables import write_table
from ambagai.reporting.trial import TRIAL_FOLDER
from ambagai.stats.robustness import Answer, Robustness, judge_robustness

_LOG = logging.getLogger(__name__)

# The folder of these tables in results/. It is no experiment: its runs are those of the variants.
FOLDER = "sensitivity"

_ABOUT_DIFFERENCE = (
    "Each cell is the adapted mechanism minus the baseline, with its 95% interval. A finding is "
    "robust when the sign is the same in the main run and in every variant. So robust is about the "
    "direction only, not about the size or the significance. Where zero is inside the interval, "
    "the direction itself is not sure, and the same sign everywhere can still be luck: all columns "
    "share their seeds."
)
_ABOUT_TESTS = (
    "Only a cell with a word on significance was tested. Each set of runs has its own tests, "
    "corrected together as in Experiment 3. The other measures have their difference and interval."
)
_ABOUT_VERDICT = (
    "The verdict is that of Experiment 3: the lowest participation rate is significantly higher "
    "and the test balanced accuracy is not significantly lower. Where it cannot be decided, it is "
    "neither the same as another verdict nor a change of it."
)
_ABOUT_FLIPS = (
    "The last column only describes the two intervals. It is no test, and it does not make a flip "
    "significant."
)


# ------------------------------------------------------------------------------ one set of runs
def as_run_set(name: str, compared: Compared) -> RunSet:
    """Make a column of the tables from a comparison.

    Args:
        name: the heading of the column.
        compared: both approaches in every scenario.

    Returns:
        The column, without numbers while runs are missing.
    """
    if compared.missing:
        return RunSet(name, Progress.unfinished, compared, "; ".join(compared.missing))
    return RunSet(name, Progress.compared, compared)


def _with_same_numbers(main: RunSet, variant: RunSet) -> RunSet:
    """Note, in the column and in the log, where a variant has the values of the main run."""
    if main.compared is None or variant.compared is None:
        return variant
    same = same_numbers(main.compared, variant.compared)
    measures = sorted({metric for _, metric in same})
    log_event(
        _LOG,
        "same_numbers_as_main_run",
        f"{variant.name} has the main run's values in {len(same)} findings"
        + (f": {', '.join(measures)}" if measures else ""),
        variant=variant.name,
        findings=sorted(same),
    )
    return replace(variant, same_as_main=same)


def held_to_one_change(main: RunSet, variant: RunSet, change: Mapping[str, Any]) -> RunSet:
    """Take the numbers of a variant away when more than its one change is different.

    Args:
        main: Experiment 3.
        variant: the variant.
        change: the settings that it changes, ``sensitivity.variants.<name>``.

    Returns:
        The variant, or a column that says that it cannot be used.
    """
    if main.compared is None or variant.compared is None:
        return variant
    wrong = more_than_one_change(main.compared, variant.compared, change)
    if not wrong:
        return _with_same_numbers(main, variant)
    log_event(
        _LOG,
        "variant_not_comparable",
        f"{variant.name} is not the main run with one change: {'; '.join(wrong)}",
        level=logging.ERROR,
        variant=variant.name,
        change=dict(change),
        differences=wrong,
    )
    return RunSet(variant.name, Progress.unusable, variant.compared, "; ".join(wrong))


# --------------------------------------------------------------------------------- what they say
def _open_sets(sets: Sequence[RunSet]) -> list[RunSet]:
    """List the sets of runs without numbers."""
    return [one for one in sets if one.progress is not Progress.compared]


def _counted(answers: Sequence[Answer], what: str, holds: str) -> str:
    """Count the answers in one sentence."""
    told = {
        Answer.no: "not",
        Answer.cannot_tell: "cannot be told yet",
        Answer.no_direction: "without a direction in the main run",
    }
    others = [f"{count} {text}" for key, text in told.items() if (count := answers.count(key))]
    return f"{answers.count(Answer.yes)} of {len(answers)} {what} {holds}" + (
        f" ({', '.join(others)})." if others else "."
    )


def _about_open(sets: Sequence[RunSet]) -> list[str]:
    """Say which columns have no numbers and why, before anything else."""
    lines = [f"- {one.name}, {one.progress.value}: {one.why_open}" for one in _open_sets(sets)]
    if not lines:
        return []
    return [
        "**This table is not complete.** No finding can count as robust before every column has "
        "its numbers:\n\n" + "\n".join(lines)
    ]


def _about_variants(config: ResolvedConfig) -> str:
    """Say what each variant changes, from the settings."""
    texts = [
        f"{name} has {' and '.join(f'{key} = {value}' for key, value in change.items())}"
        for name, change in config.sensitivity.variants.items()
    ]
    return f"Each variant repeats Experiment 3 with one change: {'; '.join(texts)}."


def _about_setup(compared: Compared) -> str:
    """Say what was compared with the baseline."""
    setup = compared.setup
    return (
        f"Adapted mechanism: {approach_name(setup.mechanism)} with K = {setup.K} and a "
        f"participation floor of {setup.rho:g} ({setup.origin}), the same in all columns."
    )


def _about_tau(sets: Sequence[RunSet]) -> str:
    """Give the tau of every set of runs, or why there is none, each once with its columns."""
    where: dict[str, list[str]] = {}
    for one in sets:
        if one.compared:
            tau = one.compared.tau
            found = f"{tau.tau.tau:.3f}" if tau.tau else f"left open, {tau.why_open}"
            where.setdefault(found, []).append(one.name)
    texts = [f"{found} ({', '.join(names)})" for found, names in where.items()]
    return (
        f"tau, the score that the time to tau waits for: {'; '.join(texts)}. A seed under which "
        "one side never reached it is left out, so its sign can rest on few seeds: the cell then "
        "gives the number of pairs."
    )


def _reasons_for_trial(sets: Sequence[RunSet]) -> list[str]:
    """List why the tables are no results, each reason once with the columns it is true of."""
    where: dict[str, list[str]] = {}
    for one in sets:
        for reason in one.compared.why_trial if one.compared else ():
            where.setdefault(reason, []).append(one.name)
    of_runs = [
        reason if len(names) == len(sets) else f"{', '.join(names)}: {reason}"
        for reason, names in where.items()
    ]
    of_gaps = [f"{one.name} has no numbers, {one.why_open}" for one in _open_sets(sets)]
    return [*of_gaps, *of_runs]


def _no_flip(found: Robustness) -> list[Row]:
    """Say in place of an empty list that no finding changes, and how much is still open."""
    is_open = sum(one.robust is Answer.cannot_tell for one in found.findings)
    text = f"none of {len(found.findings)} findings goes another way in a variant"
    return [{"Flips": f"{text} so far; {is_open} cannot be told yet" if is_open else text}]


# -------------------------------------------------------------------------------- writing them
def _measures(config: ResolvedConfig) -> list[str]:
    """List every measure that is compared, the time to tau too while there is no tau."""
    return list(dict.fromkeys([*COMPARED, *config.stats.tested.get(EXPERIMENT, [])]))


def _judge(sets: Sequence[RunSet], config: ResolvedConfig) -> Robustness:
    """Apply the rule to the main run and the variants."""
    main, *variants = sets
    return judge_robustness(
        main.results,
        {one.name: one.results for one in variants},
        config.exp3.scenarios,
        _measures(config),
    )


def _write(folder: Path, sets: Sequence[RunSet], why_trial: Sequence[str]) -> list[Path]:
    """Write the three tables.

    Args:
        folder: where they go.
        sets: the main run and then the variants; at least one of them has been read.
        why_trial: why they are no results.

    Returns:
        Their Markdown files.
    """
    first = next(one.compared for one in sets if one.compared)
    config, found = first.config, _judge(sets, first.config)
    # Only the runs whose numbers are in the table are behind it.
    runs = [
        run
        for one in sets
        if one.compared and one.progress is Progress.compared
        for run in one.compared.runs
    ]
    n_open = len(_open_sets(sets))
    gap = f" (NOT COMPLETE: {n_open} of {len(sets)} columns have no numbers)" if n_open else ""
    shared = [_about_variants(config), _about_setup(first), *warn_of_sources(runs)]

    def table(
        name: str, rows: Sequence[Row], title: str, *notes: str, to_use: Sequence[Row] | None = None
    ) -> Path:
        """Write one table with the notes that all three have."""
        return write_table(
            folder,
            name,
            for_csv(rows if to_use is None else to_use),
            f"{name}: {title}{gap}",
            runs,
            why_trial,
            [*_about_open(sets), *notes, *shared],
            shown=for_reader(rows),
        )

    flips = flip_rows(found) or _no_flip(found)
    findings = _counted([one.robust for one in found.findings], "findings", "are robust")
    verdicts = _counted([one.same for one in found.verdicts], "verdicts", "stay the same")
    return [
        table(
            "T-sens",
            finding_rows_to_read(found, sets),
            "do the findings of Experiment 3 hold in the sensitivity runs",
            f"{findings} {verdicts}",
            _ABOUT_DIFFERENCE,
            *about_same_numbers(sets[1:], len(config.exp3.scenarios)),
            _ABOUT_TESTS,
            _about_tau(sets),
            to_use=finding_rows_to_use(found, sets),
        ),
        table(
            "T-sens-verdict",
            verdict_rows(found, sets),
            "does the mechanism outperform the baseline in every sensitivity run",
            verdicts,
            _ABOUT_VERDICT,
            *about_same_verdicts(same_tests_in(sets, config.exp3.scenarios)),
        ),
        table(
            "T-sens-flips",
            flip_rows_to_read(flips),
            "findings that go another way in a sensitivity run, for the discussion",
            findings,
            _ABOUT_FLIPS,
            to_use=flips,
        ),
    ]


def write_robustness(folder: Path, main: RunSet, variants: Sequence[RunSet]) -> list[Path]:
    """Write T-sens, T-sens-verdict and T-sens-flips.

    Args:
        folder: ``results/sensitivity``.
        main: Experiment 3.
        variants: every variant of ``sensitivity.variants``, also one without any run.

    Returns:
        Their Markdown files; none while neither Experiment 3 nor a variant has a pair of runs.
    """
    sets = [main, *variants]
    read = [one.compared for one in sets if one.compared]
    if not read:
        log_event(
            _LOG,
            "robustness_left_out",
            "no robustness table: " + "; ".join(f"{one.name}: {one.why_open}" for one in sets),
            level=logging.WARNING,
            why={one.name: one.why_open for one in sets},
        )
        return []
    why_trial = _reasons_for_trial(sets)
    place = folder / TRIAL_FOLDER / read[0].setup.name if why_trial else folder
    return _write(place / "tables", sets, why_trial)


def main_run(compared: Compared) -> RunSet:
    """Make the first column from Experiment 3."""
    return as_run_set(MAIN, compared)
