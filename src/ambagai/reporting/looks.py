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
# The baseline is grey, because the adapted mechanism stands in front of it (Experiment 3).
BASELINE = "#4d4d4d"
# Whichever mechanism was chosen. Purple keeps apart from the grey and from the three tiers, also
# for the common kinds of colour blindness.
ADAPTED = "#862e9c"
# A curve to compare the baseline with. Red stands out from its grey where the two are close, and
# the other colours of the project mean a tier.
REFERENCE = "#d6336c"
INK = "#191919"
# How the approaches are called in tables and figures.
_NAMES = {"baseline_fedavg": "Baseline", "f3ast": "F3AST", "rbcs_f": "RBCS-F", "e3cs": "E3CS"}


def approach_name(mechanism: str) -> str:
    """Return the name of a mechanism for a reader: ``RBCS-F`` for ``rbcs_f``."""
    return _NAMES.get(mechanism, mechanism)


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
