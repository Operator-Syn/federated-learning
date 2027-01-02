"""Say how much of the study some results cover: Experiments 1 to 3, or the sensitivity runs too."""

from __future__ import annotations

from collections.abc import Sequence

from ambagai.experiments.sensitivity import is_sensitivity


def covered(experiments: Sequence[str]) -> str:
    """Name the experiments behind some results for a reader.

    Args:
        experiments: their names.

    Returns:
        ``Experiments 1 to 3``, with the number of sensitivity variants where there are some.
    """
    variants = sum(is_sensitivity(name) for name in experiments)
    return "Experiments 1 to 3" + (f" and {variants} sensitivity variants" if variants else "")


def not_started(experiments: Sequence[str]) -> list[str]:
    """Say that the sensitivity runs are still to come, when none of them was looked at.

    Args:
        experiments: the names of the experiments that were.

    Returns:
        One line, or none when the sensitivity runs are among them.
    """
    if any(is_sensitivity(name) for name in experiments):
        return []
    return [
        "to know: the sensitivity runs (M8) are not started, so nothing here is about them; "
        'docs/run-experiments.md, "The sensitivity runs", says how'
    ]
