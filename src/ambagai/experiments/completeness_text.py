"""Say what the completeness check found, and what to do next, in a few lines.

A full experiment can lack hundreds of runs, so runs with the same problem are named together:
``S2: seeds 3, 4 and 5 missing``.
"""

from __future__ import annotations

import shlex
from collections.abc import Sequence

from ambagai.experiments.completeness import Completeness
from ambagai.experiments.run_state import Checked, RunState

_WORDS = {
    RunState.finished: "finished",
    RunState.missing: "missing",
    RunState.damaged: "damaged",
    RunState.skipped_station: "incomplete",
    RunState.other_data: "outdated",
}
_KEEPS = "finished runs are kept"
_OLD_ONES = "keeps the old folders beside them"


def experiment_command(result: Completeness) -> str:
    """Write the command that does the runs which are not usable yet.

    Args:
        result: what the check found.

    Returns:
        The command as it is typed, with the settings the user gave.
    """
    settled = result.settled
    # What an earlier experiment decided is filled in again by the command itself.
    given = settled.overrides[: len(settled.overrides) - len(settled.from_before)]
    options = [part for value in given for part in ("--set", value)]
    return shlex.join(["ambagai", "exp", settled.name, *options])


def _what_to_do(result: Completeness) -> dict[RunState, str]:
    """Say for each state how such runs become usable."""
    again = f"run `{experiment_command(result)}` again"
    if result.settled.config_file is not None:
        again += f" with the settings of {result.settled.config_file.name}"
    return {
        RunState.missing: f"{again}; {_KEEPS}",
        RunState.damaged: f"{again}; it does them anew and {_OLD_ONES}",
        RunState.skipped_station: f"{again}; it does them anew and {_OLD_ONES}",
        RunState.other_data: (
            "put the same workbooks back and run `ambagai data build`, or move these run folders "
            f"away and {again}"
        ),
    }


def _listed(values: Sequence[int]) -> str:
    """Write seeds as a reader says them: ``seeds 0, 1 and 4``."""
    *first, last = [str(value) for value in values]
    return f"seeds {', '.join(first)} and {last}" if first else f"seed {last}"


def _together(runs: Sequence[Checked], n_conditions: int) -> list[str]:
    """Name some runs in one line for each condition, or in one line for all of them.

    Args:
        runs: runs with the same problem.
        n_conditions: how many conditions the experiment has.

    Returns:
        For example ``["S2: seeds 3 and 4"]``, or ``["every condition: seeds 3 and 4"]``.
    """
    seeds: dict[tuple[str, str], list[int]] = {}
    for one in runs:
        seeds.setdefault((one.job.condition.label, one.verdict.reason), []).append(one.job.seed)
    lines = [
        (label, _listed(sorted(which)) + (f" ({reason})" if reason else ""))
        for (label, reason), which in seeds.items()
    ]
    alike = {line for _, line in lines}
    # More than one, because "every condition" says less than the name of the only one.
    if len(alike) == 1 and len(lines) == n_conditions > 1:
        return [f"every condition: {alike.pop()}"]
    return [f"{label}: {line}" for label, line in lines]


def problems(result: Completeness) -> list[str]:
    """List what keeps the check from passing, without what to do about it.

    Args:
        result: what the check found.

    Returns:
        One line each; empty when it passed.
    """
    n_conditions = len({one.job.condition.label for one in result.checked})
    lines = []
    for state in _what_to_do(result):
        runs = [one for one in result.not_usable if one.verdict.state is state]
        lines += [f"{_WORDS[state]}: {line}" for line in _together(runs, n_conditions)]
    if result.open_end:
        lines.append(f"cannot go on: {result.open_end}")
    lines += [f"not comparable: {one.text}" for one in result.pairing.mismatches]
    lines += [f"unusable extra folder: {why}" for why in result.extra.unusable.values()]
    return lines


def next_steps(result: Completeness) -> list[str]:
    """Say what to do about each kind of problem.

    Args:
        result: what the check found.

    Returns:
        One step each; empty when it passed.
    """
    found = result.counts
    steps = [
        f"{_WORDS[state]} runs: {step}"
        for state, step in _what_to_do(result).items()
        if state in found
    ]
    if result.open_end or result.pairing.mismatches:
        steps.append("conclude nothing from these runs, and send the log")
    if result.extra.unusable:
        steps.append("move the unusable extra folders out of the experiment's folder")
    return steps


def summary_line(result: Completeness) -> str:
    """Say in one line how many of the planned runs can be used.

    Args:
        result: what the check found.

    Returns:
        For example ``exp1: 14 of 16 runs are finished (8 conditions, 2 seeds), 2 missing``.
    """
    others = [
        f"{count} {_WORDS[state]}"
        for state, count in result.counts.items()
        if state is not RunState.finished
    ]
    conditions = {one.job.condition.label for one in result.checked}
    seeds = {one.job.seed for one in result.checked}
    share = (
        f"{len(result.finished)} of {len(result.checked)} runs are finished "
        f"({len(conditions)} conditions, {len(seeds)} seeds)"
    )
    return f"{result.settled.name}: {', '.join([share, *others])}"


def _remarks(result: Completeness) -> list[str]:
    """Say what a reader should know that is no problem."""
    lines, extra = [], result.extra
    if extra.left_out:
        lines.append(
            f"left out: {len(extra.left_out)} finished runs with other settings or seeds; no "
            "report uses them, and they can stay"
        )
    if extra.unfinished:
        lines.append(f"left out: {len(extra.unfinished)} unfinished runs that are not planned")
    if result.without_data:
        lines.append(
            "the prepared data of these runs is not on this computer, so they were only compared "
            "with each other: all have to have read the same data"
        )
    return lines


def _verdict(result: Completeness) -> list[str]:
    """Say whether it passed, and never call a small version the full set."""
    if not result.passed:
        return ["the check did NOT pass"]
    if not result.why_small:
        return ["passed: the full set is complete"]
    return [
        "passed as a small version only; the full set is still needed for a result:",
        *(f"  {reason}" for reason in result.why_small),
    ]


def describe(result: Completeness) -> list[str]:
    """Say everything a person needs to know about the check.

    Args:
        result: what the check found.

    Returns:
        The lines for the screen.
    """
    pairing = result.pairing
    parts = "online times, station times, first models and station tiers"
    same = [f"{pairing.n_compared} runs were compared: {parts}"] if pairing.n_compared else []
    steps = next_steps(result)
    return [
        summary_line(result),
        *same,
        *(f"  {line}" for line in problems(result)),
        *(["what to do:"] if steps else []),
        *(f"  {step}" for step in steps),
        *_remarks(result),
        *_verdict(result),
    ]


def why_not_passed(result: Completeness) -> list[str]:
    """Give the reason why a report on these runs is no result.

    Args:
        result: what the check found.

    Returns:
        One line, or nothing when the check passed. The report itself names the runs it lacks.
    """
    if result.passed:
        return []
    count = len(result.pairing.mismatches) + len(result.extra.unusable) + bool(result.open_end)
    more = f" and {count} other problems" if count else ""
    return [
        f"the completeness check did not pass ({summary_line(result)}{more}); "
        f"`ambagai results check {result.settled.name}` with the same settings says more"
    ]
