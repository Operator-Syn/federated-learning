"""T-late: how often selected stations were too late, in the runs with changing speeds (T-EXP-12).

In the two noise variants a station can be online and still miss the deadline, and its update is
then left out. In every other run the server waits for each station it can reach, so this table
exists for those two variants only (plan chapter 11, "Sensitivity").
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence

from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.interval_cells import Row
from ambagai.reporting.looks import approach_name
from ambagai.reporting.run_groups import RunGroup
from ambagai.reporting.run_pairs import PairedGroup
from ambagai.stats.ci import mean_interval
from ambagai.timing.round_noise_files import ROUND_NOISE_FILE

NAME = "T-late"
ABOUT = (
    "Late means online and selected, but slower than the deadline in that round, so that the "
    "update was left out. The shares in the first three columns are of all places that were given "
    "to a station in a run. The last column counts all stations in all rounds, selected or not. "
    "It does not depend on who selects, so both approaches have the same number there."
)


def _share_of_places(run: FinishedRun, column: str) -> float:
    """Return which share of the places in all rounds went to the stations of a column.

    With K = 10 and 150 rounds there are 1,500 places. If 60 of the selected stations were late, the
    share is 60 / 1,500 = 0.04.
    """
    rounds = run.rounds(["selected", column])
    return int(rounds[column].map(len).sum()) / int(rounds["selected"].map(len).sum())


def late_share(run: FinishedRun) -> float:
    """Return which share of the places went to a station that was online and too late."""
    return _share_of_places(run, "timeouts")


def _returned_share(run: FinishedRun) -> float:
    """Return which share of the places gave an update in time."""
    return _share_of_places(run, "returned")


def _offline_share(run: FinishedRun) -> float:
    """Return which share of the places went to a station that could not be reached."""
    return _share_of_places(run, "unreachable")


def _late_of_all(run: FinishedRun) -> float:
    """Return which share of all station rounds were too slow, as the run wrote it down."""
    return json.loads((run.folder / ROUND_NOISE_FILE).read_text(encoding="utf-8"))["late_share"]


_COLUMNS: dict[str, Callable[[FinishedRun], float]] = {
    "Late": late_share,
    "Offline": _offline_share,
    "Update counted": _returned_share,
    "Late, of all stations": _late_of_all,
}


def _row(scenario: str, group: RunGroup, method: str) -> Row:
    """Build the row of one approach in one scenario."""
    return {
        "Scenario": scenario,
        "Approach": approach_name(group.runs[0].config.selection.mechanism),
        "Runs": len(group.runs),
        **{
            name: mean_interval([share(run) for run in group.runs], method)
            for name, share in _COLUMNS.items()
        },
    }


def late_rows(pairs: Sequence[PairedGroup], method: str) -> list[Row]:
    """Build T-late.

    Args:
        pairs: both approaches in each scenario, from a variant in which late updates are dropped.
        method: ``stats.ci``.

    Returns:
        Two rows per scenario, the baseline first.
    """
    return [
        _row(pair.scenario, group, method)
        for pair in pairs
        for group in (pair.baseline, pair.adapted)
    ]
