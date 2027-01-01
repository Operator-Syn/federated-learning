"""Which mechanism is played on which stage, with which settings.

Every mechanism is played with the settings of its own paper and with those of the study. The
expected numbers are written out here a second time, so a wrong default in the simulator shows.
Pages are those printed in the PDFs under ``docs/federated-learning/selection-and-inclusion/pdf/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import (
    E3CSConfig,
    F3ASTConfig,
    FloorConfig,
    RBCSFConfig,
    ResolvedConfig,
    SelectionConfig,
)
from ambagai.engine.seeds import derive_streams
from ambagai.experiments.check4.stages import (
    E3CS_PLACES,
    TOY_ONLINE,
    Stage,
    e3cs_stage,
    rbcs_f_stage,
    study_stage,
    toy_stage,
)
from ambagai.selection.base import Selector

# The published settings.
F3AST_STEP = 0.001  # beta in the paper's experiments (appendix C)
RBCS_F_TARGET = 0.15  # Table 2, p. 9
RBCS_F_TRADEOFFS = (5.0, 50.0)  # the smallest and the largest V tried (p. 9)
RIDGE, EXPLORE = 1.0, 0.1  # lambda and alpha, Table 2, p. 9
E3CS_PART, E3CS_STEP = 0.5, 0.5  # E3CS-0.5 and eta, p. 11
# The study's own choices (plan chapter 15): RBCS-F aims at three quarters of an equal share.
STUDY_TARGET_PART, STUDY_TRADEOFF = 0.75, 5.0

STUDY = "study"


@dataclass(frozen=True)
class Case:
    """One mechanism on one stage.

    Attributes:
        key: a short name, unique within a mechanism.
        title: what the case is, for the report.
        stage: the stations and rounds.
        selection: the settings the mechanism is built with.
        expected: the numbers its equations need, by name, as the paper or the plan has them.
    """

    key: str
    title: str
    stage: Stage
    selection: SelectionConfig
    expected: Mapping[str, float]

    def build(self) -> Selector:
        """Make the simulator's own mechanism with these settings, without the floor."""
        mechanism = MECHANISMS.get_entry(self.selection.mechanism).resolve()
        return mechanism(self.selection)


def _published(mechanism: str, **settings: object) -> SelectionConfig:
    """Return a selection section with one mechanism and no floor (Ch3 3.4.2)."""
    section = {"mechanism": mechanism, "floor": FloorConfig(rho=0), **settings}
    return SelectionConfig.model_validate(section)


def _study_selection(config: ResolvedConfig, mechanism: str) -> SelectionConfig:
    """Return the study's own selection section, for one mechanism and without the floor."""
    changes = {"mechanism": mechanism, "floor": FloorConfig(rho=0)}
    return config.selection.model_copy(update=changes)


def _availability(seed: int) -> np.random.Generator:
    """Return a fresh copy of a seed's availability stream, so every stage starts the same way."""
    return derive_streams(seed).availability


def _study_case(
    config: ResolvedConfig, seed: int, mechanism: str, expected: Mapping[str, float]
) -> Case:
    """Put a mechanism on the 47 made-up stations, with the settings of the study."""
    stage = study_stage(config, seed, _availability(seed))
    selection = _study_selection(config, mechanism)
    return Case(STUDY, "this study's settings", stage, selection, expected)


def f3ast_cases(config: ResolvedConfig, seed: int) -> list[Case]:
    """Return F3AST on its paper's example and on 47 stations.

    Args:
        config: the study's config.
        seed: the seed.

    Returns:
        The cases ``toy`` and ``study``.
    """
    start = 1 / len(TOY_ONLINE)
    toy = F3ASTConfig(beta=F3AST_STEP, r0=start)
    stage = toy_stage(seed, _availability(seed))
    equal_share = config.fl.K / sum(config.tiers.sizes)
    study = {"step": 1 / config.fl.T, "start": equal_share}
    return [
        Case(
            "toy", "the paper's example", stage, _published("f3ast", f3ast=toy),
            {"step": F3AST_STEP, "start": start},
        ),
        _study_case(config, seed, "f3ast", study),
    ]  # fmt: skip


def rbcs_f_cases(config: ResolvedConfig, seed: int) -> list[Case]:
    """Return RBCS-F on its paper's clients, with a small and a large V, and on 47 stations.

    Args:
        config: the study's config.
        seed: the seed.

    Returns:
        The cases ``fair``, ``fast`` and ``study``.
    """
    cases = []
    for key, tradeoff in zip(("fair", "fast"), RBCS_F_TRADEOFFS, strict=True):
        settings = RBCSFConfig(target_rate=RBCS_F_TARGET, tradeoff=tradeoff)
        stage = rbcs_f_stage(seed, _availability(seed))
        expected = {"target": RBCS_F_TARGET, "tradeoff": tradeoff}
        selection = _published("rbcs_f", rbcs_f=settings)
        cases.append(Case(key, f"the paper's, V = {tradeoff:g}", stage, selection, expected))
    target = STUDY_TARGET_PART * config.fl.K / sum(config.tiers.sizes)
    study = {"target": target, "tradeoff": STUDY_TRADEOFF}
    return [*cases, _study_case(config, seed, "rbcs_f", study)]


def e3cs_cases(config: ResolvedConfig, seed: int) -> list[Case]:
    """Return E3CS on its paper's clients and on 47 stations.

    Args:
        config: the study's config.
        seed: the seed.

    Returns:
        The cases ``paper`` and ``study``.
    """
    stage = e3cs_stage(seed, _availability(seed))
    minimum = E3CS_PART * E3CS_PLACES / stage.stations
    settings = E3CSConfig(min_prob=minimum, lr=E3CS_STEP)
    study_minimum = E3CS_PART * config.fl.K / sum(config.tiers.sizes)
    return [
        Case(
            "paper", "the paper's", stage, _published("e3cs", e3cs=settings),
            {"minimum": minimum, "step": E3CS_STEP},
        ),
        _study_case(config, seed, "e3cs", {"minimum": study_minimum, "step": E3CS_STEP}),
    ]  # fmt: skip
