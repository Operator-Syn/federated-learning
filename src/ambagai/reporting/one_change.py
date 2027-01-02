"""Check that a sensitivity run is Experiment 3 with one change and nothing else (Ch3 3.5.5).

A variant shows what its own change does only when everything else stayed the same. The plan makes
sure of that, and here it is read again from the settings that the runs themselves wrote down. A
variant that was made with another mechanism, other rounds or other data is not compared.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

from ambagai.config.changes import hash_differences
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.exp3_compared import Compared
from ambagai.reporting.trial import is_without_effect

# What is built from these settings is the prepared data, so a change of them needs other data.
_MAKES_DATA = "labels."


def _same_places(main: Compared, other: Compared) -> Iterator[tuple[str, FinishedRun, FinishedRun]]:
    """Give a run of both for each approach in each scenario that both have.

    One run is enough, because all seeds of a condition have the same settings.
    """
    others = {pair.scenario: pair for pair in other.pairs}
    for pair in main.pairs:
        if pair.scenario in others:
            fitting = others[pair.scenario]
            yield f"{pair.scenario}, baseline", pair.baseline.runs[0], fitting.baseline.runs[0]
            yield f"{pair.scenario}, mechanism", pair.adapted.runs[0], fitting.adapted.runs[0]


def _wrong_settings(one: FinishedRun, other: FinishedRun, change: Mapping[str, Any]) -> list[str]:
    """List the settings of a variant that are neither its change nor those of the main run.

    Args:
        one: a run of Experiment 3.
        other: the same condition in the variant.
        change: dotted key to the value that the variant should have.

    Returns:
        One text for each.
    """
    found = {
        key: values
        for key, values in hash_differences(one.config, other.config).items()
        if not is_without_effect(key)
    }
    beside = [
        f"{key} is {theirs} and not {ours}"
        for key, (ours, theirs) in found.items()
        if key not in change
    ]
    not_made = [
        f"{key} is not {value}"
        for key, value in change.items()
        if key not in found or found[key][1] != value
    ]
    return [*beside, *not_made]


def _wrong_data(one: FinishedRun, other: FinishedRun, change: Mapping[str, Any]) -> list[str]:
    """Say so when a variant read other data without need, or the old data although it must not."""
    needs_other_data = any(key.startswith(_MAKES_DATA) for key in change)
    is_other_data = one.data_hashes != other.data_hashes
    if needs_other_data == is_other_data:
        return []
    return ["it read other prepared data" if is_other_data else "its data was not labelled again"]


def more_than_one_change(main: Compared, other: Compared, change: Mapping[str, Any]) -> list[str]:
    """List what keeps a variant from being the main run with its one change.

    Args:
        main: Experiment 3.
        other: the variant.
        change: the settings that the variant changes, ``sensitivity.variants.<name>``.

    Returns:
        One text for each difference, with the first condition that has it. Empty when the variant
        may be compared.
    """
    found: dict[str, str] = {}
    for place, one, its in _same_places(main, other):
        for text in [*_wrong_settings(one, its, change), *_wrong_data(one, its, change)]:
            found.setdefault(text, place)
    return [f"{place}: {text}" for text, place in found.items()]
