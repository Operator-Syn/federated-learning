"""How tiers and approaches look, the same in every figure.

A tier has a colour and a marker, so the three stay apart in print and for a reader who does not see
the colours. The colours are also the first three of ``style.mplstyle``.
"""

from __future__ import annotations

from dataclasses import dataclass

from matplotlib.lines import Line2D


@dataclass(frozen=True)
class Look:
    """The colour and the marker of one tier."""

    colour: str
    marker: str


TIER_LOOKS = {
    "high": Look("#257de0", "o"),
    "medium": Look("#f47230", "s"),
    "low": Look("#00b894", "^"),
}
# The baseline is grey, because the adapted mechanism will stand in front of it (Experiment 3).
BASELINE = "#4d4d4d"
# A curve to compare the baseline with. Red stands out from its grey where the two are close, and
# the other colours of the project mean a tier.
REFERENCE = "#d6336c"
INK = "#191919"


def tier_handles() -> list[Line2D]:
    """Make the legend entries of the three tiers, for a legend that does not depend on the data.

    Returns:
        One entry per tier, from high to low.
    """
    return [
        Line2D(
            [], [], linestyle="none", color=look.colour, marker=look.marker, label=f"{tier} tier"
        )
        for tier, look in TIER_LOOKS.items()
    ]
