"""Decide which tests are corrected together (``stats.holm_family``, ``ASSUMPTION``).

Ch3 3.5.5 corrects for "multiple statistical comparisons within each experiment". Read as it stands,
all tests of an experiment are one family. The other option makes one family of every measure, which
protects each measure by itself and is less strict.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

# From the experiment and the measure of a test to the name of its family. A new option is one line.
FAMILY_RULES: dict[str, Callable[[str, str], str]] = {
    "per_experiment": lambda experiment, _: experiment,
    "per_metric": lambda experiment, metric: f"{experiment}, {metric}",
}


def sort_into_families(experiment: str, metrics: Sequence[str], rule: str) -> dict[str, list[int]]:
    """Put every test into its family.

    Args:
        experiment: the experiment's name.
        metrics: the measure of each test.
        rule: ``stats.holm_family``.

    Returns:
        For each family the positions of its tests.
    """
    families: dict[str, list[int]] = {}
    for place, metric in enumerate(metrics):
        families.setdefault(FAMILY_RULES[rule](experiment, metric), []).append(place)
    return families
