"""Hold the record of one run against the floor rule and against itself.

A record is what a run wrote down about its rounds. The verdict comes from who was online and who
was selected (:mod:`ambagai.metrics.floor_audit`). Only after that is it compared with what the
floor said about itself, because the thesis reports those columns.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.files import AVAILABILITY_FILE
from ambagai.logging.finished_run import FinishedRun
from ambagai.metrics.floor_audit import FloorRound, audit_floor


@dataclass(frozen=True)
class FloorReport:
    """What the floor said about one round.

    Attributes:
        set_size: ``floor_set_size``.
        picks: ``floor_picks``.
        deficit: ``floor_deficit``.
    """

    set_size: int
    picks: tuple[int, ...]
    deficit: float


@dataclass(frozen=True)
class Record:
    """What one run wrote down.

    Attributes:
        seed: its seed.
        places: K.
        rho: the floor.
        drawn: who was online, as the simulator drew it: ``[rounds, stations]``.
        online: who was online according to the round table, one list per round.
        selected: S(t), one list per round.
        reports: what the floor said, one per round.
    """

    seed: int
    places: int
    rho: float
    drawn: NDArray[np.bool_]
    online: Sequence[Sequence[int]]
    selected: Sequence[Sequence[int]]
    reports: Sequence[FloorReport]


def online_lists(drawn: NDArray[np.bool_]) -> list[list[int]]:
    """Turn an availability matrix into one list of online stations per round."""
    return [np.flatnonzero(row).tolist() for row in drawn]


def read_record(run: FinishedRun) -> Record:
    """Read the record of a finished run with a floor.

    Args:
        run: the run.

    Returns:
        The record, from ``rounds.parquet`` and ``availability.npy``.
    """
    names = ["available_all", "selected", "floor_set_size", "floor_picks", "floor_deficit"]
    table = run.rounds(names)
    return Record(
        seed=run.seed,
        places=run.config.fl.K,
        rho=run.config.effective_rho,
        drawn=np.load(run.folder / AVAILABILITY_FILE),
        online=[stations.tolist() for stations in table["available_all"]],
        selected=[stations.tolist() for stations in table["selected"]],
        reports=[
            FloorReport(int(size), tuple(picks.tolist()), float(deficit))
            for size, picks, deficit in zip(
                table["floor_set_size"], table["floor_picks"], table["floor_deficit"], strict=True
            )
        ],
    )


def _says_the_same(report: FloorReport, found: FloorRound) -> bool:
    """Say whether the floor's own words about a round are the ones that were worked out again."""
    return (
        report.set_size == len(found.behind)
        and sorted(report.picks) == list(found.taken)
        and math.isclose(report.deficit, found.deficit, abs_tol=1e-9)
    )


def _has_right_size(selected: Sequence[int], online: Sequence[int], places: int) -> bool:
    """Say whether a round has K different stations, or every online one when they are fewer.

    A mechanism that cannot see who is online may still fill all K places when few are.
    """
    return len(set(selected)) == len(selected) and (
        min(places, len(online)) <= len(selected) <= places
    )


@dataclass(frozen=True)
class Audit:
    """The verdict on one record. Every list holds round numbers and should be empty.

    Attributes:
        record: the record.
        rounds: every round, worked out again.
    """

    record: Record
    rounds: Sequence[FloorRound]

    @cached_property
    def other_online(self) -> list[int]:
        """Rounds whose list of online stations is not the one the simulator drew."""
        return [
            t
            for t, (listed, drawn) in enumerate(
                zip(self.record.online, online_lists(self.record.drawn), strict=True), start=1
            )
            if list(listed) != drawn
        ]

    @cached_property
    def wrong_size(self) -> list[int]:
        """Rounds with too many, too few or repeated stations."""
        return [
            t
            for t, (selected, online) in enumerate(
                zip(self.record.selected, online_lists(self.record.drawn), strict=True), start=1
            )
            if not _has_right_size(selected, online, self.record.places)
        ]

    @cached_property
    def left_out(self) -> list[int]:
        """Rounds in which a station behind the floor was left out although there was room."""
        return [one.number for one in self.rounds if one.left_out]

    @cached_property
    def passed_over(self) -> list[int]:
        """Rounds with more than K behind in which not the furthest behind were selected."""
        return [one.number for one in self.rounds if one.passed_over]

    @cached_property
    def other_words(self) -> list[int]:
        """Rounds in which the floor said something else about itself than what was worked out."""
        return [
            one.number
            for report, one in zip(self.record.reports, self.rounds, strict=True)
            if not _says_the_same(report, one)
        ]

    @property
    def accepted(self) -> bool:
        """Whether every list is empty."""
        return not (
            self.other_online
            or self.wrong_size
            or self.left_out
            or self.passed_over
            or self.other_words
        )

    @property
    def over_full(self) -> list[int]:
        """Rounds with more than K stations behind. They are reported and are no mistake."""
        return [one.number for one in self.rounds if one.over_full]

    @property
    def order_mattered(self) -> list[int]:
        """The rounds of ``over_full`` in which the stations differed in how far they are behind."""
        return [one.number for one in self.rounds if one.order_matters]

    @property
    def floor_share(self) -> float:
        """The share of all places that went to stations behind the floor."""
        places = sum(len(selected) for selected in self.record.selected)
        return sum(len(one.taken) for one in self.rounds) / places if places else 0.0

    @cached_property
    def selection_rates(self) -> NDArray[np.float64]:
        """The share of rounds in which each station was selected."""
        counts = np.zeros(self.record.drawn.shape[1], dtype=np.int64)
        for selected in self.record.selected:
            counts[list(selected)] += 1
        return counts / len(self.record.selected)


def audit(record: Record) -> Audit:
    """Work a record out again.

    Args:
        record: the record.

    Returns:
        The verdict. Who was online comes from the simulator's matrix and not from the round table,
        so a table that hides a station cannot hide that it was left out.
    """
    return Audit(
        record,
        audit_floor(
            online_lists(record.drawn),
            record.selected,
            record.rho,
            record.places,
            record.drawn.shape[1],
        ),
    )
