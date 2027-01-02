"""The sensitivity runs: Experiment 3 once more, with one thing changed (Ch3 3.5.5; T-EXP-11, 12).

Each variant in ``sensitivity.variants`` is an experiment of its own, ``sensitivity_<variant>``,
with its own folder of runs and results. It compares the same two approaches as Experiment 3, in the
same scenarios and with the same seeds, mechanism, K and floor::

    7 variants x 8 scenarios x 2 approaches x 10 seeds = 1,120 runs

No run of Experiment 1 or 3 can count here, because every run of a variant has the changed setting.

The variants ``surge13`` and ``surge20`` change what counts as a surge. Their data is labelled again
in a folder beside the main build (:mod:`ambagai.experiments.data_variants`), and scores under other
labels do not compare with the main threshold. So these two have a tau of their own, from the
baseline's S0 runs under the same labels (Q16 in plan chapter 15).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial

from ambagai.config.changes import flat_settings
from ambagai.config.loader import apply_override, load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.adapted_setup import AdaptedSetup, setup_of
from ambagai.experiments.bandwidth import require_bandwidth
from ambagai.experiments.exp1 import FULL_AVAILABILITY
from ambagai.experiments.exp3 import (
    BASELINE,
    Experiment3,
    compared_conditions,
    condition_label,
    condition_of,
)
from ambagai.experiments.planner import Condition

_PREFIX = "sensitivity_"
_LABELS = "labels."
# How the name of a condition ends whose runs give tau and are compared with nothing.
_FOR_TAU = " for tau"
# The experiment that the main tau comes from, and whose K every tau is made with.
_TAU_FROM = "exp1"


# --------------------------------------------------------------------------- which variant is which
def experiment_of(variant: str) -> str:
    """Name the experiment of a variant.

    Args:
        variant: a key of ``sensitivity.variants``, for example ``surge13``.

    Returns:
        Its name for ``ambagai exp``, also of its YAML: ``sensitivity_surge13``.
    """
    return _PREFIX + variant


def sensitivity_experiments() -> list[str]:
    """List the experiments of all variants, in the order of the settings."""
    return [experiment_of(variant) for variant in load_config().sensitivity.variants]


def is_sensitivity(experiment: str) -> bool:
    """Say whether an experiment repeats Experiment 3 with one change."""
    return experiment.startswith(_PREFIX)


def variant_in(config: ResolvedConfig) -> str | None:
    """Find the variant whose changed settings a config has.

    Args:
        config: the config of a run or of an experiment.

    Returns:
        The variant's name; None for a main run.
    """
    settings = flat_settings(config.to_dict())
    for name, changes in config.sensitivity.variants.items():
        if changes and all(settings.get(key) == value for key, value in changes.items()):
            return name
    return None


# -------------------------------------------------------------------------------- the threshold tau
def has_own_tau(config: ResolvedConfig) -> bool:
    """Say whether tau has to be made from the variant's own runs, because its labels are others.

    Args:
        config: the config of a run.

    Returns:
        True for the two surge variants.
    """
    variant = variant_in(config)
    changes = config.sensitivity.variants[variant] if variant else {}
    return any(key.startswith(_LABELS) for key in changes)


def without_change(config: ResolvedConfig) -> ResolvedConfig:
    """Undo what a variant changes, which leaves the settings of the main run.

    Args:
        config: the config of a run.

    Returns:
        The same settings with those of Experiment 1 in the changed places; a main run as it is.
    """
    variant = variant_in(config)
    if variant is None:
        return config
    main = flat_settings(load_config(_TAU_FROM).to_dict())
    settings = config.to_dict()
    for key in config.sensitivity.variants[variant]:
        apply_override(settings, key, main[key])
    return ResolvedConfig.model_validate(settings)


def tau_condition(setup: AdaptedSetup) -> Condition:
    """Describe the runs that a variant's own tau comes from: the baseline under S0 at K = 10.

    The main tau is made at Experiment 1's K, whatever K Experiment 2 chooses, and so is this one.

    Args:
        setup: the setup of the variant.

    Returns:
        The condition. It is never compared with anything.
    """
    k = load_config(_TAU_FROM).fl.K
    settings = condition_of(
        FULL_AVAILABILITY, BASELINE, AdaptedSetup(setup.mechanism, k, setup.rho), ""
    ).settings
    return Condition(f"{condition_label(FULL_AVAILABILITY, BASELINE)}, K = {k}{_FOR_TAU}", settings)


def is_for_tau_alone(condition: Condition) -> bool:
    """Say whether the runs of a condition only give tau, and belong in no table."""
    return condition.label.endswith(_FOR_TAU)


def variant_conditions(config: ResolvedConfig) -> list[Condition]:
    """List both approaches in every scenario, and the runs for a tau of its own where needed.

    Args:
        config: the variant's config in which nothing is left open.

    Returns:
        Sixteen conditions. One more for a surge variant whose compared runs do not include the
        ones for tau.
    """
    setup = setup_of(config.exp3.adapted, config.exp3.adapted)
    compared = compared_conditions(config.exp3.scenarios, setup, baseline_from="")
    if not has_own_tau(config):
        return compared
    for_tau = tau_condition(setup)
    there = any(one.settings == for_tau.settings for one in compared)
    return compared if there else [*compared, for_tau]


# --------------------------------------------------------------------------------- the experiments
def _text_of(changes: Mapping[str, object]) -> str:
    """Write a variant's changes for a reader: ``labels.upper_ratio = 1.3``."""
    return " and ".join(f"{key} = {value}" for key, value in changes.items())


def describe_variant(config: ResolvedConfig) -> str:
    """Say what a variant changes.

    Args:
        config: the variant's config.

    Returns:
        For example ``surge13 (labels.upper_ratio = 1.3)``.
    """
    variant = variant_in(config)
    if variant is None:
        return "the settings of the main run"
    return f"{variant} ({_text_of(config.sensitivity.variants[variant])})"


class SensitivityRuns(Experiment3):
    """Experiment 3 with the change of one variant."""

    def __init__(self, variant: str) -> None:
        """Name the experiment.

        Args:
            variant: a key of ``sensitivity.variants``.
        """
        self.name = experiment_of(variant)
        self.leaves_open = f"RQ5: whether its answer holds in the variant {variant}"

    def conditions(self, config: ResolvedConfig) -> list[Condition]:
        """List both approaches in every scenario, and the runs for an own tau."""
        require_bandwidth(config)
        return variant_conditions(config)


SURGE13 = partial(SensitivityRuns, "surge13")
SURGE20 = partial(SensitivityRuns, "surge20")
RANDOM_TIERS = partial(SensitivityRuns, "random_tiers")
DEADLINE_SHORT = partial(SensitivityRuns, "deadline_short")
DEADLINE_LONG = partial(SensitivityRuns, "deadline_long")
ROUND_NOISE_LOW = partial(SensitivityRuns, "round_noise_low")
ROUND_NOISE_HIGH = partial(SensitivityRuns, "round_noise_high")
