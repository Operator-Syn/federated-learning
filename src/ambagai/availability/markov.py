"""Two-state Markov outages for scenario S3 (Ch3 3.3.5, Eq 3.5).

Each station is a chain with two states, online and offline. With lambda the stickiness (0.9)
and pi the station's long-run availability (its S2 tier probability):

    P(off -> on) = (1 - lambda) * pi
    P(on -> off) = (1 - lambda) * (1 - pi)
    L            = 1 / [(1 - lambda) * pi]

In plain arithmetic, for a low-tier station with pi = 0.469 and lambda = 0.9: an offline station
comes back in the next round with chance 0.1 x 0.469 = 0.0469, an online one drops off with
chance 0.1 x 0.531 = 0.0531, and an outage lasts 1 / 0.0469 = 21.3 rounds on average.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def transition_probabilities(
    pi: NDArray[np.float64], stickiness: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The two transition chances of Eq 3.5.

        P(off -> on) = (1 - lambda) * pi
        P(on -> off) = (1 - lambda) * (1 - pi)

    Args:
        pi: Long-run availability per station.
        stickiness: lambda, from 0 up to but not including 1.

    Returns:
        ``(off_to_on, on_to_off)``, one value per station each.
    """
    return (1 - stickiness) * pi, (1 - stickiness) * (1 - pi)


def expected_outage_length(pi: NDArray[np.float64], stickiness: float) -> NDArray[np.float64]:
    """Average number of rounds an outage lasts, L of Eq 3.5.

        L = 1 / [(1 - lambda) * pi]

    A station that comes back with chance 0.05 each round is offline for 1 / 0.05 = 20 rounds
    on average. A station with pi = 0 never comes back, so its L is infinite.

    Args:
        pi: Long-run availability per station.
        stickiness: lambda, from 0 up to but not including 1.

    Returns:
        L per station, in rounds.
    """
    off_to_on, _ = transition_probabilities(pi, stickiness)
    never_back = np.full_like(off_to_on, np.inf)
    return np.divide(1.0, off_to_on, out=never_back, where=off_to_on > 0)


def simulate_chain(
    draws: NDArray[np.float64], pi: NDArray[np.float64], stickiness: float
) -> NDArray[np.bool_]:
    """Turn uniform draws into online states, round by round.

    A draw is a number between 0 and 1, so "draw < p" happens with chance p. The first round
    uses p = pi. After that an offline station uses P(off -> on), and an online station stays
    online with 1 - P(on -> off).

    Args:
        draws: Uniform numbers in [0, 1), one row per round and one column per station.
        pi: Long-run availability per station.
        stickiness: lambda, from 0 up to but not including 1.

    Returns:
        True where the station is online, same shape as ``draws``.
    """
    off_to_on, on_to_off = transition_probabilities(pi, stickiness)
    online = np.empty(draws.shape, dtype=np.bool_)
    online[0] = draws[0] < pi
    # Each round needs the one before it, so this loop cannot be one array operation.
    for t in range(1, len(draws)):
        chance_online = np.where(online[t - 1], 1 - on_to_off, off_to_on)
        online[t] = draws[t] < chance_online
    return online


@dataclass(frozen=True)
class MarkovOutages:
    """Availability in which an offline station tends to stay offline for several rounds.

    Attributes:
        probabilities: Long-run availability pi per station.
        stickiness: lambda; 0 gives independent draws, values near 1 give long outages.
    """

    probabilities: NDArray[np.float64]
    stickiness: float

    def assigned_probability(self) -> NDArray[np.float64]:
        """Long-run availability per station."""
        return self.probabilities

    def generate(self, rounds: int, rng: np.random.Generator) -> NDArray[np.bool_]:
        """Draw the whole run's availability.

        Args:
            rounds: Number of rounds T.
            rng: The seed's availability stream.

        Returns:
            Booleans of shape ``[rounds, stations]``, True where the station is online.
        """
        draws = rng.random((rounds, len(self.probabilities)))
        return simulate_chain(draws, self.probabilities, self.stickiness)
