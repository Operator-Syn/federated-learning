"""Named random streams of a run, all derived from its seed (plan chapter 09, Ch3 3.5.5).

One seed fixes everything random in a run. Each use of randomness gets its own stream, so drawing
more numbers in one place never shifts the numbers another place sees: a mechanism that draws a
lot leaves the availability, the station times and the initial weights exactly as they were.

================== ===================================================== =====================
stream             used for                                              shared by both sides
================== ===================================================== =====================
model_init         initial global weights                                yes
availability       random tier assignment, then the rounds x stations    yes
                   availability matrix
timing             time per sample u(s) and bandwidth b(s)               yes
baseline_select    the baseline's uniform draws                          baseline only
mechanism_select   the mechanism's own draws, such as E3CS sampling      adapted only
local(s, t)        batch shuffling of station s in round t               yes
round_noise        round times that change per round, used only when     yes
                   timing.per_round_jitter is above 0
floor_ties         order of stations that are equally far behind the     adapted only
                   participation floor
================== ===================================================== =====================

This module needs NumPy only. A torch generator is seeded from a stream by drawing one integer
from it, for example ``torch.Generator().manual_seed(int(streams.model_init.integers(2**63)))``.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

# A stream's position here is its key under the seed. Append new names at the end: moving or
# removing one changes the numbers of every stream after it, and so every result already saved.
STREAM_NAMES = (
    "model_init",
    "availability",
    "timing",
    "baseline_select",
    "mechanism_select",
    "local",
    "round_noise",
    "floor_ties",
)
_LOCAL_KEY = STREAM_NAMES.index("local")
# "local" has no running generator: SeedStreams.local makes one per station and round.
_RUNNING_NAMES = tuple(name for name in STREAM_NAMES if name != "local")


def _checked_index(name: str, value: int) -> int:
    """Return ``value`` as a plain int, or say which number is wrong.

    Args:
        name: What the number is, for the message.
        value: A Python or NumPy integer.

    Returns:
        The same number as a Python int.

    Raises:
        ValueError: when the value is not a whole number of 0 or more.
    """
    try:
        number = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a whole number, got {value!r}") from error
    if number < 0:
        raise ValueError(f"{name} must be 0 or more, got {number}")
    return number


def _generator(sequence: np.random.SeedSequence) -> np.random.Generator:
    """Start a generator from a seed sequence.

    PCG64 is named here instead of taking NumPy's default, so a NumPy release that changes its
    default cannot change the study's numbers.

    Args:
        sequence: The stream's seed sequence.

    Returns:
        A generator at the start of the stream.
    """
    return np.random.Generator(np.random.PCG64(sequence))


@dataclass(frozen=True)
class SeedStreams:
    """The streams of one run. Build it with :func:`derive_streams`, once per run.

    Each attribute is one running generator: reading from it moves it forward, so pass the same
    object around instead of deriving the streams again in the middle of a run.

    Attributes:
        seed: The run's seed.
        model_init: Initial global weights.
        availability: Random tier assignment and the availability matrix.
        timing: Station speeds and bandwidths.
        baseline_select: The baseline's draws.
        mechanism_select: The adapted mechanism's draws.
        round_noise: Noise on the station times of every round (sensitivity run only).
        floor_ties: Order of stations that are equally far behind the participation floor. They are
            not drawn from ``mechanism_select``, so that a floor never moves the mechanism's draws.
    """

    seed: int
    model_init: np.random.Generator
    availability: np.random.Generator
    timing: np.random.Generator
    baseline_select: np.random.Generator
    mechanism_select: np.random.Generator
    round_noise: np.random.Generator
    floor_ties: np.random.Generator

    def local(self, station: int, round_number: int) -> np.random.Generator:
        """Generator for one station's local training in one round.

        It comes from the three numbers (seed, station, round) alone, not from a running stream.
        A station therefore shuffles its batches the same way in round t whichever other
        stations were selected, and under either approach.

        Args:
            station: The station's position in the run's station order, from 0.
            round_number: The round t.

        Returns:
            A generator at its start; the same arguments always give the same numbers.

        Raises:
            ValueError: when either number is not a whole number of 0 or more.
        """
        key = (
            _LOCAL_KEY,
            _checked_index("station", station),
            _checked_index("round", round_number),
        )
        return _generator(np.random.SeedSequence(self.seed, spawn_key=key))

    def states(self) -> dict[str, Any]:
        """Say where every running stream is, for a saved point.

        Returns:
            One state per stream name, as plain values.
        """
        return {name: getattr(self, name).bit_generator.state for name in _RUNNING_NAMES}

    def go_to(self, states: Mapping[str, Any]) -> None:
        """Move every running stream to where it was.

        Args:
            states: what :meth:`states` returned in a run with the same seed.
        """
        for name in _RUNNING_NAMES:
            getattr(self, name).bit_generator.state = states[name]


def derive_streams(seed: int) -> SeedStreams:
    """Derive a run's named streams from its seed.

    ``SeedSequence(seed).spawn(n)`` gives n independent children, one per name in
    :data:`STREAM_NAMES`. The same seed always gives the same children.

    Args:
        seed: The run's seed (``exp.seeds``).

    Returns:
        The streams, each at its start.

    Raises:
        ValueError: when the seed is not a whole number of 0 or more.
    """
    checked = _checked_index("seed", seed)
    children = np.random.SeedSequence(checked).spawn(len(STREAM_NAMES))
    running = {
        name: _generator(child)
        for name, child in zip(STREAM_NAMES, children, strict=True)
        if name in _RUNNING_NAMES
    }
    return SeedStreams(seed=checked, **running)
