"""The made-up stations and rounds of validation check 4.

Two stages come from the papers, with the numbers printed there, and one looks like this study: 47
stations with the chances of scenario S2. Pages are those printed in the PDFs under
``docs/federated-learning/selection-and-inclusion/pdf/``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ambagai.availability.scenarios import S2
from ambagai.availability.tiers import TIER_NAMES
from ambagai.config.schema import ResolvedConfig

# ------------------------------------------------------------ F3AST's toy example (p. 1 and 2)
TOY_ONLINE = (0.375, 0.8)
TOY_ROUNDS = 20_000

# ----------------------------------------------------------------- RBCS-F (Tables 1 and 2, p. 9)
CLIENTS_PER_CLASS = 10
RBCS_F_PLACES = 8
RBCS_F_ONLINE = 0.8
RBCS_F_ROUNDS = 3_000
# Per class: seconds to train at full speed, and the signal-to-noise ratio of its connection.
_TRAIN_SECONDS = (1, 2, 3, 4)
_SIGNAL_TO_NOISE = (1000, 100, 10, 1)
# The computing share is drawn from 0.5 to 2 and the bandwidth from 2 to 4 MHz for 20 MB. These are
# the averages of 1 / share, which is ln(4) / 1.5, and of 20 / bandwidth, which is 10 x ln(2).
_MEAN_SLOWDOWN = float(np.log(4) / 1.5)
_MEAN_UPLOAD = float(10 * np.log(2))
_START_SECONDS = 1.0
# How long a client of the paper usually takes. The study's median station counts as this long, so
# with this median the paper's seconds stay as they are.
PAPER_SECONDS = 4.6

# ----------------------------------------------------------------------- E3CS (Table I, p. 11)
E3CS_SUCCESS = (0.1, 0.3, 0.6, 0.9)
E3CS_PER_CLASS = 25
E3CS_PLACES = 20
E3CS_ROUNDS = 2_500

# ---------------------------------------------------------------------------- stations as here
STUDY_ROUNDS = 3_000
_FEWEST_ROWS, _ROW_STEP, _ROW_SIZES = 20, 4, 16


@dataclass(frozen=True)
class Stage:
    """The made-up stations and rounds a mechanism is played on.

    Attributes:
        name: what it shows, in a few words for the report.
        groups: the class or tier of every station.
        rows: training rows per station.
        k: stations selected per round.
        online: rounds x stations, True where a station can be reached.
        times: rounds x stations, how many seconds a station needs in that round.
        median_time: the usual station time, which RBCS-F uses as its unit.
        seed: the seed of the mechanism's own random stream.
    """

    name: str
    groups: tuple[str, ...]
    rows: NDArray[np.int64]
    k: int
    online: NDArray[np.bool_]
    times: NDArray[np.float64]
    median_time: float
    seed: int

    @property
    def shares(self) -> NDArray[np.float64]:
        """Each station's share of all training rows."""
        return self.rows / self.rows.sum()

    @property
    def rounds(self) -> int:
        """How many rounds are played."""
        return self.online.shape[0]

    @property
    def stations(self) -> int:
        """How many stations there are."""
        return self.online.shape[1]


def _same_seconds(online: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Give every station one second, for a mechanism that does not look at times."""
    return np.ones(online.shape)


def _equal_rows(n_stations: int) -> NDArray[np.int64]:
    """Give every station 100 training rows."""
    return np.full(n_stations, 100, dtype=np.int64)


def toy_stage(seed: int, rng: np.random.Generator) -> Stage:
    """Make F3AST's example: two clients, one place, equal data (Table I, p. 2).

    Args:
        seed: the seed of the mechanism's stream.
        rng: draws who is online.

    Returns:
        The stage.
    """
    online = rng.random((TOY_ROUNDS, 2)) < np.array(TOY_ONLINE)
    groups = tuple(f"online in {100 * chance:g}% of rounds" for chance in TOY_ONLINE)
    return Stage(
        "F3AST's example", groups, _equal_rows(2), 1, online, _same_seconds(online), 1.0, seed
    )


def _class_seconds() -> NDArray[np.float64]:
    """Return the usual time of RBCS-F's four classes: training, starting and sending (p. 5 and 9).

    For the first class that is 1 x 0.92 to train, 1 to start and 6.93 / log2(1 + 1000) = 0.70 to
    send, together 2.6 seconds.
    """
    train = np.array(_TRAIN_SECONDS) * _MEAN_SLOWDOWN
    send = _MEAN_UPLOAD / np.log2(1 + np.array(_SIGNAL_TO_NOISE))
    return train + _START_SECONDS + send


def rbcs_f_stage(seed: int, rng: np.random.Generator) -> Stage:
    """Make RBCS-F's 40 clients: four speeds, each online in 80% of the rounds (p. 9).

    A client's time is drawn around the usual time of its class, from 0 to twice as long.

    Args:
        seed: the seed of the mechanism's stream.
        rng: draws who is online and how long everyone takes.

    Returns:
        The stage.
    """
    usual = np.repeat(_class_seconds(), CLIENTS_PER_CLASS)
    shape = (RBCS_F_ROUNDS, usual.size)
    online = rng.random(shape) < RBCS_F_ONLINE
    times = usual * rng.uniform(0, 2, size=shape)
    groups = tuple(f"need {seconds:.1f} s" for seconds in usual)
    return Stage(
        "RBCS-F's 40 clients", groups, _equal_rows(usual.size), RBCS_F_PLACES, online, times,
        PAPER_SECONDS, seed,
    )  # fmt: skip


def e3cs_stage(seed: int, rng: np.random.Generator) -> Stage:
    """Make E3CS's 100 clients in four classes that succeed in 10, 30, 60 and 90% of rounds.

    Args:
        seed: the seed of the mechanism's stream.
        rng: draws who succeeds. A client that fails counts as offline.

    Returns:
        The stage.
    """
    success = np.repeat(E3CS_SUCCESS, E3CS_PER_CLASS)
    online = rng.random((E3CS_ROUNDS, success.size)) < success
    groups = tuple(f"succeed in {chance:.0%}" for chance in success)
    return Stage(
        "E3CS's 100 clients", groups, _equal_rows(success.size), E3CS_PLACES, online,
        _same_seconds(online), 1.0, seed,
    )  # fmt: skip


def study_stage(config: ResolvedConfig, seed: int, rng: np.random.Generator) -> Stage:
    """Make 47 stations with the availability of scenario S2 and made-up rows and times.

    The first stations are the high tier and the last ones the low tier. Rows go from 20 to 80 in
    steps of 4, and times from 1 to 3 seconds, in an order that has nothing to do with the tiers.

    Args:
        config: the config; it gives the tiers, their chances and K.
        seed: the seed of the mechanism's stream.
        rng: draws who is online, and the times.

    Returns:
        The stage.
    """
    tiers = tuple(np.repeat(TIER_NAMES, config.tiers.sizes).tolist())
    online = S2(config, tiers).generate(STUDY_ROUNDS, rng)
    rows = _FEWEST_ROWS + _ROW_STEP * (np.arange(len(tiers)) % _ROW_SIZES)
    # In this study a station needs the same time in every round (Ch3 3.4.9).
    seconds = rng.permutation(np.linspace(1, 3, len(tiers)))
    return Stage(
        "47 stations as in S2", tiers, rows.astype(np.int64), config.fl.K, online,
        np.tile(seconds, (STUDY_ROUNDS, 1)), float(np.median(seconds)), seed,
    )  # fmt: skip
