"""Find out which mechanism, K and floor Experiment 3 puts against the baseline (Ch3 3.5).

Experiment 2 chooses them and leaves them in ``results/exp2_choice.json``. A value given by hand in
``exp3.adapted`` wins over the file, one by one, so another mechanism can be tried at the chosen K
and floor. What was given by hand is remembered, because a comparison with it is not the one the
study needs.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from ambagai.config.schema import N_CLIENTS, AdaptedConfig, ResolvedConfig
from ambagai.experiments.exp2.choice_file import CHOICE_FILE, ChoiceFileError, read_choice
from ambagai.experiments.planner import PlanError
from ambagai.logging.events import log_event

_LOG = logging.getLogger(__name__)

# The folder that Experiment 2 writes its choice into, beside the folders of the experiments.
_RESULTS = "results"
_SECTION = "exp3.adapted"
_PARTS = ("mechanism", "K", "rho")
# Where each part stands in the settings of a single run.
RUN_KEYS = {"mechanism": "selection.mechanism", "K": "fl.K", "rho": "selection.floor.rho"}
# For the message that says how to go on without Experiment 2.
_EXAMPLES = {"mechanism": "rbcs_f", "K": "10", "rho": "0.10"}


@dataclass(frozen=True)
class AdaptedSetup:
    """The adapted mechanism of Experiment 3.

    Attributes:
        mechanism: its name.
        K: how many stations are selected per round, by the baseline too.
        rho: the participation floor.
        by_hand: which of the three were given by hand; empty when Experiment 2 chose them all.
    """

    mechanism: str
    K: int
    rho: float
    by_hand: tuple[str, ...] = ()

    @property
    def name(self) -> str:
        """A short name that can also be a folder: ``rbcs_f_K10_rho0.1``."""
        return f"{self.mechanism}_K{self.K}_rho{self.rho:g}"

    @property
    def origin(self) -> str:
        """Where the three come from, for the log and the tables."""
        given = f"{', '.join(self.by_hand)} given by hand" if self.by_hand else ""
        rest = ", ".join(part for part in _PARTS if part not in self.by_hand)
        return "; ".join(filter(None, [given, f"{rest} chosen by Experiment 2" if rest else ""]))


def _given(section: AdaptedConfig) -> dict[str, object]:
    """Return the parts of ``exp3.adapted`` that have a value."""
    return section.model_dump(exclude_none=True)


def setup_of(given: AdaptedConfig, complete: AdaptedConfig) -> AdaptedSetup:
    """Put a setup together.

    Args:
        given: ``exp3.adapted`` as the user has it.
        complete: the same after :func:`choice_for` filled its nulls.

    Returns:
        The setup.

    Raises:
        PlanError: when a part is still null.
    """
    mechanism, k, rho = complete.mechanism, complete.K, complete.rho
    if mechanism is None or k is None or rho is None:
        raise PlanError(f"{_SECTION} is not complete: {_given(complete)}")
    return AdaptedSetup(mechanism, k, rho, by_hand=tuple(_given(given)))


def _way_out(needed: Sequence[str]) -> str:
    """Write how to give the missing parts by hand, with an example value for each."""
    options = " ".join(f"--set {_SECTION}.{part}={_EXAMPLES[part]}" for part in needed)
    return f"give what is missing by hand, for example {options}"


def _chosen_parts(root: Path, needed: Sequence[str]) -> dict[str, object]:
    """Take what Experiment 2 chose, for the parts that are not given by hand.

    Its own reader applies the rule of the choice again, so a file that is damaged, changed by
    hand, without a winner or from a trial is never used.

    Args:
        root: the repository root.
        needed: the parts to take.

    Returns:
        A value for each needed part.

    Raises:
        PlanError: when there is no usable choice. The message names both ways to go on.
    """
    path = root / _RESULTS / CHOICE_FILE
    try:
        chosen = read_choice(path)
    except ChoiceFileError as error:
        # The path from the repository root says enough, and reads the same on every system.
        why = str(error).replace(str(path), f"{_RESULTS}/{CHOICE_FILE}")
        raise PlanError(
            f"Experiment 3 takes the {', '.join(needed)} from Experiment 2. {why}. "
            f"Without it, {_way_out(needed)}"
        ) from error
    return {part: chosen.settings[RUN_KEYS[part]] for part in needed}


def given_as_run_setting(given: Mapping[str, object]) -> dict[str, object]:
    """Find a mechanism, K or floor that the user gave under its usual name.

    Every run of Experiment 3 gets these three from ``exp3.adapted``, so ``--set fl.K=10`` would be
    lost. It means the same as ``--set exp3.adapted.K=10``, also when 10 is the default anyway.

    Args:
        given: what the user gave, nested as in a config, without the defaults.

    Returns:
        ``exp3.adapted.<part>`` to value for every part that was given that way only.

    Raises:
        PlanError: when a part was given both ways with two values.
    """
    meant = {}
    for part, key in RUN_KEYS.items():
        value, own = _look_up(given, key), _look_up(given, f"{_SECTION}.{part}")
        if value is None or value == own:
            continue
        if own is not None:
            raise PlanError(
                f"{key} = {value} and {_SECTION}.{part} = {own} are two values for the same thing "
                "in Experiment 3; give one of them"
            )
        meant[f"{_SECTION}.{part}"] = value
    return meant


def _look_up(settings: object, key: str) -> object:
    """Return the value of a dotted key in nested settings, or None when it is not there."""
    for name in key.split("."):
        settings = settings.get(name) if isinstance(settings, Mapping) else None
    return settings


def _log_setup(setup: AdaptedSetup) -> None:
    """Log what the baseline is compared with, as a warning when the floor cannot be kept."""
    too_high = setup.rho > setup.K / N_CLIENTS
    log_event(
        _LOG,
        "adapted_setup",
        f"the baseline is compared with {setup.name}: {setup.origin}"
        + (f"; {setup.K} of {N_CLIENTS} stations cannot keep such a floor" if too_high else ""),
        level=logging.WARNING if too_high else logging.INFO,
        mechanism=setup.mechanism,
        K=setup.K,
        rho=setup.rho,
        by_hand=list(setup.by_hand),
        floor_too_high=too_high,
    )


def choice_for(config: ResolvedConfig, root: Path) -> Mapping[str, object]:
    """Give the settings that the user left to Experiment 2.

    Args:
        config: the user's config.
        root: the repository root.

    Returns:
        Dotted key to value for every part of ``exp3.adapted`` that is null.

    Raises:
        PlanError: when Experiment 2 has not chosen a part that is needed.
    """
    given = config.exp3.adapted
    needed = [part for part in _PARTS if getattr(given, part) is None]
    chosen = _chosen_parts(root, needed) if needed else {}
    _log_setup(setup_of(given, given.model_copy(update=chosen)))
    return {f"{_SECTION}.{part}": value for part, value in chosen.items()}
