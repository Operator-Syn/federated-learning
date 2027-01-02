"""Warn when the runs behind a table were made in different ways (plan chapter 09).

The same settings and seed give the same model only with the same kind of processor, the same
packages and the same code. A processor of another kind adds numbers up in another order, which can
change the last digits (:mod:`ambagai.logging.arithmetic`), and 150 rounds carry that on. Such runs
may stand in one table, but its reader has to know.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun

_LOG = logging.getLogger(__name__)

Provenance = Mapping[str, Any]


def _processor(record: Provenance) -> str:
    """Name the processor of a run and the instructions PyTorch used on it."""
    arithmetic = record["arithmetic"]
    return f"{arithmetic['processor']} ({arithmetic['torch']['instructions']})"


def _packages(record: Provenance) -> str:
    """Write the package versions of a run as one text."""
    return json.dumps(record["versions"], sort_keys=True)


def _code(record: Provenance) -> str:
    """Name the commit of a run, and whether files differed from it."""
    changed = " with changes that are in no commit" if record["git"]["dirty"] else ""
    return f"{record['git']['commit']}{changed}"


# The name of that difference; the check of the results looks at the code more closely.
VERSIONS_OF_THE_CODE = "versions of the code"
# What should be the same in every run, in the words of the warning.
_SHOULD_BE_ONE: dict[str, Callable[[Provenance], str]] = {
    "kinds of processor": _processor,
    "sets of package versions": _packages,
    VERSIONS_OF_THE_CODE: _code,
}


def differing_sources(runs: Sequence[FinishedRun]) -> dict[str, dict[str, int]]:
    """Count the runs of each processor, set of packages and version of the code.

    Args:
        runs: the runs of a table.

    Returns:
        Only what is not the same in all runs: its name to the number of runs with each value.
    """
    counts = {
        name: dict(Counter(read(run.provenance) for run in runs).most_common())
        for name, read in _SHOULD_BE_ONE.items()
    }
    return {name: values for name, values in counts.items() if len(values) > 1}


def warn_of_sources(runs: Sequence[FinishedRun]) -> list[str]:
    """Log what differs between the runs of a table, and say it for its reader.

    The names of the processors are only in the log: a table holds nothing about a computer.

    Args:
        runs: the runs of the table.

    Returns:
        One sentence for each difference; empty when all runs were made in the same way.
    """
    differing = differing_sources(runs)
    if not differing:
        return []
    texts = [
        f"{len(values)} {name} ({' and '.join(map(str, values.values()))} runs)"
        for name, values in differing.items()
    ]
    log_event(
        _LOG,
        "runs_from_different_sources",
        f"the runs come from {', '.join(texts)}; the last digits can differ between them",
        level=logging.WARNING,
        clock={"runs_by_source": differing},
    )
    return [
        f"**Warning:** these runs come from {text}, so the last digits can differ between them."
        for text in texts
    ]
