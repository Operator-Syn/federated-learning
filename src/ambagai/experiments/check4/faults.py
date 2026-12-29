"""Mechanisms with a planted mistake, to show that validation check 4 can fail.

A check that accepts everything also accepts a correct mechanism, and its report looks the same. So
every report of check 4 also judges broken versions of the simulator's own mechanisms, by the same
rules, and the check only passes when each of them is rejected.

A mistake is either a wrong setting or a wrapper that spoils one step of a round.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import override

import numpy as np

from ambagai.experiments.check4.subjects import Case
from ambagai.experiments.validation import Rule
from ambagai.models.params import Params
from ambagai.selection.aggregators import fedavg_weights, weighted_average
from ambagai.selection.base import RunContext, Selector, SelectorState


# ----------------------------------------------------------------------- one spoiled step per class
class PassedOn:
    """A mechanism that does nothing of its own; the classes below each change one step.

    Attributes:
        inner: the simulator's mechanism.
        name: its name.
        sees_availability: whether it is offered the stations online or all of them.
    """

    def __init__(self, inner: Selector) -> None:
        """Take the mechanism to spoil."""
        self.inner = inner
        self.name = inner.name
        self.sees_availability = inner.sees_availability

    def reset(self, ctx: RunContext) -> None:
        """Start a new run."""
        self.inner.reset(ctx)

    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Let the mechanism choose."""
        return self.inner.select(t, candidates, checked_in, k, counts, rng)

    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Let the mechanism average."""
        return self.inner.aggregate(w_global, updates, selected, returned)

    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Let the mechanism learn from the round."""
        self.inner.observe(t, selected, returned, times)

    def state_for_log(self) -> SelectorState:
        """Return what the mechanism reports."""
        return self.inner.state_for_log()

    def state_to_save(self) -> dict[str, np.ndarray]:
        """Return what the mechanism would save."""
        return self.inner.state_to_save()

    def restore(self, state: Mapping[str, np.ndarray]) -> None:
        """Let the mechanism go on from a saved state."""
        self.inner.restore(state)


class NeverLearns(PassedOn):
    """Forgets every round, so rates, queues and chances stay as they started."""

    @override
    def reset(self, ctx: RunContext) -> None:
        """Remember what the mechanism knows before the first round."""
        super().reset(ctx)
        self.nothing_learned = self.inner.state_to_save()

    @override
    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Learn, so that the round is reported as usual, and forget it before the next one."""
        super().observe(t, selected, returned, times)
        self.reported = super().state_for_log()
        self.inner.restore(self.nothing_learned)

    @override
    def state_for_log(self) -> SelectorState:
        """Return what was reported before the round was forgotten."""
        return self.reported


class PicksAtRandom(PassedOn):
    """Ignores its own choice and draws as many stations at random."""

    @override
    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Let the mechanism choose, then draw something else."""
        chosen = super().select(t, candidates, checked_in, k, counts, rng)
        return sorted(rng.choice(candidates, size=len(chosen), replace=False).tolist())


class PicksOffline(PassedOn):
    """Is offered every station, online or not."""

    def __init__(self, inner: Selector) -> None:
        """Take the mechanism and stop looking at who is online."""
        super().__init__(inner)
        self.sees_availability = False

    @override
    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Tell the mechanism that every station has checked in."""
        return super().select(t, candidates, candidates, k, counts, rng)


class PicksOnline(PassedOn):
    """Draws from everyone, then swaps the offline stations for others that are online."""

    @override
    def select(
        self,
        t: int,
        candidates: list[int],
        checked_in: list[int],
        k: int,
        counts: np.ndarray,
        rng: np.random.Generator,
    ) -> list[int]:
        """Let the mechanism draw, then replace who is offline."""
        chosen = super().select(t, candidates, checked_in, k, counts, rng)
        online = [station for station in chosen if station in checked_in]
        spare = [station for station in checked_in if station not in online]
        return sorted(online + spare[: k - len(online)])


class AveragesLikeTheBaseline(PassedOn):
    """Weighs every model by its share of the returned rows (Eq 3.6)."""

    @override
    def reset(self, ctx: RunContext) -> None:
        """Keep the rows."""
        self.rows = ctx.n_train
        super().reset(ctx)

    @override
    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Average like the baseline."""
        return weighted_average(w_global, updates, fedavg_weights(self.rows, returned))


class AveragesEqually(PassedOn):
    """Gives every returned model the same weight, however many rows are behind it."""

    @override
    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Take the plain mean."""
        weights = {station: 1 / len(updates) for station in updates}
        return weighted_average(w_global, updates, weights)


class CountsFailuresAsSuccesses(PassedOn):
    """Learns as if every selected station had sent its model.

    A mechanism may take a success from the average or from the report after it, so both say so.
    """

    @override
    def aggregate(
        self,
        w_global: Params,
        updates: dict[int, Params],
        selected: Sequence[int],
        returned: Sequence[int],
    ) -> Params:
        """Hand in the current model for those that sent nothing.

        E3CS uses the current model in their place anyway, so the average itself stays right and
        only what is learned from the round is wrong.
        """
        everyone = dict.fromkeys(selected, w_global) | updates
        return super().aggregate(w_global, everyone, selected, selected)

    @override
    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Report everyone as returned, with one second for those that sent nothing."""
        super().observe(t, selected, selected, dict.fromkeys(selected, 1.0) | dict(times))


class SeesNoTimes(PassedOn):
    """Believes that every station needs the usual time, so slow ones look as good as fast ones."""

    @override
    def reset(self, ctx: RunContext) -> None:
        """Keep the usual time."""
        self.usual = ctx.median_time
        super().reset(ctx)

    @override
    def observe(
        self,
        t: int,
        selected: Sequence[int],
        returned: Sequence[int],
        times: Mapping[int, float],
    ) -> None:
        """Pass on the same time for everyone."""
        super().observe(t, selected, returned, dict.fromkeys(returned, self.usual))


# --------------------------------------------------------------------------------- wrong settings
def with_setting(name: str, change: Callable[[Case], float]) -> Callable[[Case], Case]:
    """Return a function that builds a case's mechanism with one wrong setting.

    Args:
        name: the setting inside the mechanism's own section, for example ``beta``.
        change: works the wrong value out from the case.

    Returns:
        A function from a case to the same case with the wrong setting. What is expected of the
        mechanism does not change.
    """

    def spoil(case: Case) -> Case:
        section = getattr(case.selection, case.selection.mechanism)
        wrong = section.model_copy(update={name: change(case)})
        selection = case.selection.model_copy(update={case.selection.mechanism: wrong})
        return replace(case, selection=selection)

    return spoil


def as_it_is(case: Case) -> Case:
    """Leave the settings of a case alone."""
    return case


@dataclass(frozen=True)
class Fault:
    """One mistake.

    Attributes:
        mistake: what is wrong, in a few words for the report.
        settings: spoils the settings of a case.
        spoil: spoils the built mechanism.
    """

    mistake: str
    settings: Callable[[Case], Case] = as_it_is
    spoil: Callable[[Selector], Selector] = PassedOn

    def build(self, case: Case) -> Selector:
        """Build the broken mechanism for a case."""
        return self.spoil(self.settings(case).build())


F3AST_FAULTS = (
    Fault("never learns from a round", spoil=NeverLearns),
    Fault("picks online stations at random", spoil=PicksAtRandom),
    Fault("picks stations that are offline", spoil=PicksOffline),
    Fault("averages like the baseline", spoil=AveragesLikeTheBaseline),
    Fault(
        "learns at half the speed",
        settings=with_setting("beta", lambda case: case.expected["step"] / 2),
    ),
)
RBCS_F_FAULTS = (
    Fault("never learns from a round", spoil=NeverLearns),
    Fault("picks online stations at random", spoil=PicksAtRandom),
    Fault("picks stations that are offline", spoil=PicksOffline),
    Fault("averages every model equally", spoil=AveragesEqually),
    Fault("believes that all stations are equally fast", spoil=SeesNoTimes),
    Fault(
        "aims at half the promised share",
        settings=with_setting("target_rate", lambda case: case.expected["target"] / 2),
    ),
    Fault(
        "uses a V that is ten times too large",
        settings=with_setting("tradeoff", lambda case: case.expected["tradeoff"] * 10),
    ),
)
E3CS_FAULTS = (
    Fault("never learns from a round", spoil=NeverLearns),
    Fault("draws every station with the same chance", spoil=PicksAtRandom),
    Fault("swaps offline stations for online ones", spoil=PicksOnline),
    Fault("averages like the baseline", spoil=AveragesLikeTheBaseline),
    Fault("counts a failure as a success", spoil=CountsFailuresAsSuccesses),
    Fault("has no minimum chance", settings=with_setting("min_prob", lambda _: 0.0)),
    Fault(
        "learns twice as fast",
        settings=with_setting("lr", lambda case: case.expected["step"] * 2),
    ),
)


@dataclass(frozen=True)
class Rejection:
    """How a broken mechanism was judged.

    Attributes:
        mechanism: which mechanism it was.
        fault: its mistake.
        rules: the rules with their outcomes.
    """

    mechanism: str
    fault: Fault
    rules: tuple[Rule, ...]

    @property
    def broken_rules(self) -> list[str]:
        """The names of the rules that rejected it."""
        return [rule.name for rule in self.rules if not rule.passed]

    @property
    def caught(self) -> bool:
        """Whether any rule rejected it, as it should."""
        return bool(self.broken_rules)
