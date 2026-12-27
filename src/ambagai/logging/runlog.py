"""Collect a run's rounds and write them as the four per-round tables (plan chapter 12).

A round loop creates one :class:`RunLog`, calls :meth:`RunLog.add` after every round and
:meth:`RunLog.write` once at the end.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Literal, cast

import pyarrow as pa
import pyarrow.parquet as pq

from ambagai.logging.round_record import RoundRecord, RoundRecordError, RunFacts, check_round
from ambagai.logging.round_rows import (
    REASONS,
    Row,
    failure_rows,
    round_row,
    state_rows,
    station_rows,
)
from ambagai.logging.schemas import MECHANISM_STATE, ROUNDS, STATION_ROUNDS, TRAINING_FAILURES
from ambagai.logging.training_failures import FailureCounts
from ambagai.logging.whole_files import write_whole

ROUNDS_FILE = "rounds.parquet"
STATION_ROUNDS_FILE = "station_rounds.parquet"
MECHANISM_STATE_FILE = "mechanism_state.parquet"
TRAINING_FAILURES_FILE = "training_failures.parquet"


def round_files(level: Literal["full", "summary"]) -> list[str]:
    """Name the tables a run writes under ``log.round_level``.

    Args:
        level: ``full`` for all four; ``summary`` for ``rounds.parquet``, which holds enough to
            compute every participation and duration metric, and the failures, which are never
            left out.

    Returns:
        The file names.
    """
    if level == "summary":
        return [ROUNDS_FILE, TRAINING_FAILURES_FILE]
    return [ROUNDS_FILE, STATION_ROUNDS_FILE, MECHANISM_STATE_FILE, TRAINING_FAILURES_FILE]


def table_bytes(rows: list[Row], schema: pa.Schema) -> bytes:
    """Return rows as a Parquet file.

    The file holds no time stamp, so equal rows give equal bytes.

    Args:
        rows: one dict per row, with a value for every column.
        schema: the table's columns.

    Returns:
        The file's bytes.
    """
    buffer = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), buffer)
    return buffer.getvalue()


class RunLog:
    """The rounds of one run so far.

    Attributes:
        facts: the run every round is checked against.
        total_time: simulated time so far, RD(1) + ... + RD(t).
    """

    def __init__(self, facts: RunFacts) -> None:
        """Start an empty log.

        Args:
            facts: what holds for every round of the run.
        """
        self.facts = facts
        self.total_time = 0.0
        self._rounds: list[Row] = []
        self._stations: list[Row] = []
        self._states: list[Row] = []
        self._failures: list[Row] = []
        self._n_trainings_failed = 0
        self._n_skipped = 0

    @property
    def n_rounds(self) -> int:
        """How many rounds were added."""
        return len(self._rounds)

    @property
    def failure_counts(self) -> FailureCounts:
        """How often stations failed so far."""
        return FailureCounts(
            attempts=len(self._failures),
            recovered=self._n_trainings_failed - self._n_skipped,
            skipped=self._n_skipped,
        )

    def column(self, name: str) -> list[Any]:
        """Return one column of ``rounds.parquet`` so far.

        The measures of a run take their numbers from here and those of a finished run from the
        file, so both go through the same functions.

        Args:
            name: a column of :data:`ambagai.logging.schemas.ROUNDS`.

        Returns:
            One value per round.

        Raises:
            KeyError: when there is no such column.
        """
        ROUNDS.field(name)
        return [row[name] for row in self._rounds]

    def reasons_by_station(self) -> dict[str, list[int]]:
        """Count, for every station, how often each outcome followed its selection.

        Returns:
            Outcome (:data:`ambagai.logging.round_rows.REASONS`) to one count per station. A
            station's counts add up to how often it was selected.
        """
        counts = {reason: [0] * self.facts.n_stations for reason in REASONS}
        for row in self._stations:
            counts[str(row["reason"])][cast(int, row["station"])] += 1
        return counts

    def _check_order(self, record: RoundRecord) -> None:
        """Check that the rounds arrive as 1, 2, ..., T.

        Raises:
            RoundRecordError: when a round is skipped, repeated or past T.
        """
        expected = self.n_rounds + 1
        if record.round != expected or expected > self.facts.n_rounds:
            raise RoundRecordError(
                f"got round {record.round} after {self.n_rounds} of {self.facts.n_rounds} rounds"
            )

    def add(self, record: RoundRecord) -> None:
        """Check a finished round and keep it.

        Args:
            record: the round.

        Raises:
            RoundRecordError: when the round is out of order or contradicts itself. Nothing is kept
                of it then.
        """
        self._check_order(record)
        check_round(record, self.facts)
        self.total_time += float(record.duration)
        self._rounds.append(round_row(record, self.facts, self.total_time))
        self._stations.extend(station_rows(record))
        self._states.extend(state_rows(record, self.facts))
        self._failures.extend(failure_rows(record))
        self._n_trainings_failed += len(record.failures)
        self._n_skipped += len(record.failed)

    def write(self, run_dir: Path, level: Literal["full", "summary"] = "full") -> list[Path]:
        """Write the tables of a finished run.

        Args:
            run_dir: the run folder.
            level: ``log.round_level``.

        Returns:
            The paths written.

        Raises:
            RoundRecordError: when rounds are still missing; a shorter table would look like a run
                with a smaller T.
        """
        if self.n_rounds != self.facts.n_rounds:
            raise RoundRecordError(
                f"only {self.n_rounds} of {self.facts.n_rounds} rounds were recorded"
            )
        tables = {
            ROUNDS_FILE: (self._rounds, ROUNDS),
            STATION_ROUNDS_FILE: (self._stations, STATION_ROUNDS),
            MECHANISM_STATE_FILE: (self._states, MECHANISM_STATE),
            TRAINING_FAILURES_FILE: (self._failures, TRAINING_FAILURES),
        }
        paths = [run_dir / name for name in round_files(level)]
        for path in paths:
            write_whole(path, table_bytes(*tables[path.name]))
        return paths
