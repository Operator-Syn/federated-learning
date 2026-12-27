"""Validation check 2: observed against assigned availability in every scenario (Ch3 3.5.5).

For each scenario of ``exp3.scenarios`` the check draws a long availability matrix through the same
function a run uses (:func:`ambagai.availability.draw.draw_availability`) and compares it with
Table 3.2. Only the number of rounds differs from a run: 150 rounds are too few to tell a correct
generator from a slightly wrong one.

Then it does the same with generators that are wrong on purpose (:mod:`.wrong`).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ambagai.availability.draw import RunAvailability, draw_availability
from ambagai.config.schema import ResolvedConfig
from ambagai.engine.seeds import derive_streams
from ambagai.experiments.check2.assigned import (
    Assigned,
    Condition,
    assigned_availability,
    parse_condition,
)
from ambagai.experiments.check2.events import log_condition, log_wrong
from ambagai.experiments.check2.measure import (
    Measured,
    measure,
    rounds_to_draw,
)
from ambagai.experiments.check2.report import CHECK, Findings, write_files
from ambagai.experiments.check2.rules import (
    chance_rule,
    outage_rule,
    spread_rule,
    station_rule,
    tier_rule,
    wrong_rule,
)
from ambagai.experiments.check2.wrong import Rejection, WrongGenerator, wrong_generators
from ambagai.experiments.validation import (
    CheckResult,
    log_check_end,
    log_check_start,
    trial_reasons,
    validation_folder,
)
from ambagai.logging.fingerprint import fingerprint
from ambagai.training.prepared import find_prepared_data
from ambagai.training.stations import read_zero_shares

# The wrong generators imitate these: one scenario with independent rounds and one with outages.
_IMITATED = ("S2", "S3")


# --------------------------------------------------------------------------------------- the draws
def _run_config(config: ResolvedConfig, condition: Condition, rounds: int) -> ResolvedConfig:
    """Return the config of a run of one condition with another number of rounds.

    Args:
        config: the check's config.
        condition: the scenario to draw.
        rounds: T.

    Returns:
        The new config.
    """
    data = config.model_dump()
    data["fl"]["T"] = rounds
    for key, value in condition.settings.items():
        section, _, name = key.partition(".")
        data[section][name] = value
    data["selection"]["f3ast"]["beta"] = None  # derived from T, so it is worked out again
    return ResolvedConfig.model_validate(data)


def _draw(
    config: ResolvedConfig, condition: Condition, shares: pd.DataFrame, seed: int, rounds: int
) -> RunAvailability:
    """Draw a condition exactly as a run with this seed does, only longer."""
    return draw_availability(
        _run_config(config, condition, rounds), shares, derive_streams(seed).availability
    )


def _judge_condition(
    config: ResolvedConfig, label: str, shares: pd.DataFrame, seed: int
) -> tuple[Measured, bool]:
    """Draw and measure one condition.

    Args:
        config: the check's config.
        label: the condition, as in ``exp3.scenarios``.
        shares: zero-allocation share per station, for the tiers.
        seed: the seed.

    Returns:
        The measurements, and whether the simulator assigned the chances of Table 3.2.
    """
    condition = parse_condition(label)
    # The stickiness decides how many rounds to draw, and it does not depend on the stations.
    stickiness = assigned_availability(config, condition, ()).stickiness
    rounds = rounds_to_draw(config.validation.check2_rounds, stickiness)
    drawn = _draw(config, condition, shares, seed, rounds)
    assigned = assigned_availability(config, condition, drawn.tiers)
    measured = measure(label, drawn.online, assigned, config.validation)
    same_chances = bool(np.array_equal(assigned.chances, drawn.probabilities))
    log_condition(measured, same_chances, fingerprint(drawn.online))
    return measured, same_chances


def _judge_wrong(generator: WrongGenerator, config: ResolvedConfig, seed: int) -> Rejection:
    """Draw and measure one wrong generator, with the seed's own availability stream.

    Args:
        generator: the wrong generator.
        config: the check's config.
        seed: the seed.

    Returns:
        How it was judged.
    """
    rounds = rounds_to_draw(config.validation.check2_rounds, generator.assigned.stickiness)
    online = generator.model.generate(rounds, derive_streams(seed).availability)
    label = f"{generator.imitates}, wrong"
    rejection = Rejection(generator, measure(label, online, generator.assigned, config.validation))
    log_wrong(rejection)
    return rejection


# --------------------------------------------------------------------------------------- the check
def _assigned_for(config: ResolvedConfig, scenario: str, tiers: Sequence[str]) -> Assigned:
    """Return what a scenario without a sweep value should give."""
    return assigned_availability(config, parse_condition(scenario), tiers)


def run_check2(config: ResolvedConfig, seed: int, root: Path) -> CheckResult:
    """Run validation check 2 and write its report, table and figure.

    Args:
        config: the resolved config; ``exp3.scenarios`` lists the conditions.
        seed: the seed whose availability stream is used.
        root: the repository root, with the prepared data.

    Returns:
        The outcome.

    Raises:
        PreparedDataError: when ``data build`` has to run first.
        UnknownScenarioError: when nothing says what a scenario should give.
        ScenarioError: when a scenario lacks a setting.
    """
    limits = config.validation
    log_check_start(CHECK, config, {"seed": seed, "scenarios": config.exp3.scenarios})
    shares = read_zero_shares(find_prepared_data(config, root))
    judged = {
        label: _judge_condition(config, label, shares, seed) for label in config.exp3.scenarios
    }
    measured = [condition for condition, _ in judged.values()]
    tiers_of_stations = tuple(measured[0].stations["tier"])
    rejections = [
        _judge_wrong(generator, config, seed)
        for scenario in _IMITATED
        for generator in wrong_generators(
            scenario, _assigned_for(config, scenario, tiers_of_stations)
        )
    ]
    rules = (
        chance_rule({label: same for label, (_, same) in judged.items()}),
        station_rule(measured, limits.check2_station_limit),
        tier_rule(measured, limits.check2_tier_limit),
        outage_rule(measured, limits.check2_outage_tolerance),
        spread_rule(measured, limits.check2_spread_tolerance),
        wrong_rule(rejections),
    )
    trial = trial_reasons(CHECK, config, [seed], config.exp.seeds[:1])
    findings = Findings(config, seed, rules, measured, rejections, trial)
    files = write_files(validation_folder(root), findings)
    result = CheckResult(CHECK, rules, files)
    log_check_end(result)
    return result
