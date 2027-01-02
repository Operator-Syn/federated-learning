"""Validation check 2 from the draw to its report, on made-up data (T-EXP-05).

A check is only worth something when it can fail, so most tests here break the simulator.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.availability.markov import MarkovOutages
from ambagai.availability.scenarios import S2, S3, IndependentDraws
from ambagai.cli import EXIT_CHECK_FAILED, EXIT_DATA, app
from ambagai.config.loader import load_config
from ambagai.config.registry import SCENARIOS
from ambagai.config.schema import ResolvedConfig
from ambagai.experiments.check2.assigned import Assigned
from ambagai.experiments.check2.run import run_check2
from ambagai.experiments.check2.wrong import (
    FallingChances,
    SharedDraws,
    WrongGenerator,
    wrong_generators,
)
from ambagai.experiments.validation import CheckResult, trial_reasons, validation_folder
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events
from tests.small_dataset import data_overrides, small_config

ONLY_S3 = "exp3.scenarios=[S3]"


def config_for(root: Path, *overrides: str) -> ResolvedConfig:
    """The check's own config on the made-up data."""
    return small_config(root, *overrides, experiment="validation_check2")


@pytest.fixture(scope="module")
def finished(small_dataset: Path) -> CheckResult:
    """One whole check of the real simulator."""
    return run_check2(config_for(small_dataset), 0, small_dataset)


@pytest.fixture
def break_scenario() -> Iterator[Callable[[str, str], None]]:
    """Put a broken generator of this file in place of a scenario, until the test ends."""
    originals: dict[str, str] = {}

    def replace(scenario: str, broken: str) -> None:
        originals.setdefault(scenario, SCENARIOS[scenario].target)
        SCENARIOS.register(scenario, f"{__name__}:{broken}")

    yield replace
    for scenario, target in originals.items():
        SCENARIOS.register(scenario, target)


# ------------------------------------------------------------------------- the simulator as it is
def test_the_real_simulator_passes_every_rule(finished: CheckResult) -> None:
    assert finished.passed, [rule for rule in finished.rules if not rule.passed]
    assert len(finished.rules) == 6


def test_the_table_has_every_station_of_every_scenario(finished: CheckResult) -> None:
    table = pd.read_csv(next(path for path in finished.files if path.suffix == ".csv"))
    assert table.groupby("scenario").size().to_dict() == dict.fromkeys(
        ["S0", "S1", "S2", "S3", "S4@0.1", "S4@0.3", "S4@0.5", "S4@0.7"], 47
    )
    assert table.loc[table["scenario"] == "S3", "rounds"].unique().tolist() == [190_000]
    assert (table["gap"] - (table["observed"] - table["assigned"])).abs().max() < 1e-12


def test_the_report_shows_both_rules_and_no_station_id(finished: CheckResult) -> None:
    text = finished.files[0].read_text(encoding="utf-8")
    assert "**Result: passed.**" in text and "Original rule" in text
    everything = text + finished.files[1].read_text(encoding="utf-8")
    assert "BHS" not in everything
    assert "{" not in text  # every number was filled in


def test_the_same_seed_gives_the_same_files(finished: CheckResult, small_dataset: Path) -> None:
    before = [path.read_bytes() for path in finished.files]
    again = run_check2(config_for(small_dataset), 0, small_dataset)
    assert [path.read_bytes() for path in again.files] == before


# ----------------------------------------------------------------------------------------- trials
def test_the_studys_own_settings_are_no_trial() -> None:
    config = load_config(experiment="validation_check2")
    assert trial_reasons("check2", config, [0], [0]) == []


@pytest.mark.parametrize(
    ("setting", "reasons"),
    [
        ("exp3.scenarios=[S2]", ["exp3.scenarios"]),
        ("validation.check2_station_limit=5", ["validation.check2_station_limit"]),
        ("validation.check1_ba_tolerance=0.1", []),  # the limit of the other check
        ("engine.name=native", []),  # both engines give the same results
        ("log.level=DEBUG", []),
    ],
)
def test_a_changed_setting_makes_a_trial(setting: str, reasons: list[str]) -> None:
    config = load_config(experiment="validation_check2", overrides=[setting])
    assert trial_reasons("check2", config, [0], [0]) == reasons


def test_another_seed_makes_a_trial() -> None:
    config = load_config(experiment="validation_check2")
    assert trial_reasons("check2", config, [7], [0]) == ["seeds"]


def test_a_trial_says_so_and_leaves_the_real_report_alone(finished: CheckResult) -> None:
    """The made-up dataset is a changed setting, so every check of this file is a trial."""
    assert [path.name for path in finished.files] == [
        "check2_trial.md", "check2_trial.csv", "check2_trial.png",
    ]  # fmt: skip
    text = finished.files[0].read_text(encoding="utf-8")
    assert "This is a trial, not the result of the study" in text and "`data.raw_dir`" in text
    path = finished.files[0].with_suffix(".meta.json")
    origin = json.loads(path.read_text(encoding="utf-8"))
    assert origin["trial"] and set(origin["drawn"]) == {"seed", "config_hash"}


# ------------------------------------------------------------------------------ broken simulators
def low_tier_as_medium(config: ResolvedConfig, tiers: tuple[str, ...]) -> IndependentDraws:
    """S2 that treats the low tier like the medium one, and says so in its own chances."""
    return S2(config, ["medium" if tier == "low" else tier for tier in tiers])


def forgets_the_outages(config: ResolvedConfig, tiers: tuple[str, ...]) -> IndependentDraws:
    """S3 with the right averages but independent rounds."""
    return IndependentDraws(S3(config, tiers).probabilities)


def shares_its_draws(config: ResolvedConfig, tiers: tuple[str, ...]) -> SharedDraws:
    """S2 in which, now and then, all stations are online or offline together."""
    return SharedDraws(Assigned(tiers, S2(config, tiers).probabilities, 0.0))


class Swapped(MarkovOutages):
    """A chain that mixes up its two chances: it comes back with the chance of dropping off."""

    def generate(self, rounds: int, rng: np.random.Generator) -> np.ndarray:
        """Draw with 1 - p in place of p, while still promising p."""
        return MarkovOutages(1 - self.probabilities, self.stickiness).generate(rounds, rng)


def mixes_up_the_chances(config: ResolvedConfig, tiers: tuple[str, ...]) -> Swapped:
    """S3 with the two chances of Eq 3.5 the wrong way round."""
    right = S3(config, tiers)
    return Swapped(right.probabilities, right.stickiness)


@pytest.mark.parametrize(
    ("scenario", "broken", "failing"),
    [
        ("S2", "low_tier_as_medium", "The simulator assigns the chances of Table 3.2"),
        ("S2", "shares_its_draws", "The number of stations online spreads as if no station"),
        ("S3", "forgets_the_outages", "Each tier's outages last as long as Eq 3.5 says"),
        ("S3", "mixes_up_the_chances", "Each station's observed share is close"),
    ],
)
def test_a_broken_simulator_fails_the_check(
    small_dataset: Path,
    break_scenario: Callable[[str, str], None],
    scenario: str,
    broken: str,
    failing: str,
) -> None:
    break_scenario(scenario, broken)
    result = run_check2(config_for(small_dataset, f"exp3.scenarios=[{scenario}]"), 0, small_dataset)
    failed = [rule.name for rule in result.rules if not rule.passed]
    assert not result.passed and any(name.startswith(failing) for name in failed)
    assert "**Result: FAILED.**" in result.files[0].read_text(encoding="utf-8")


def test_a_check_that_accepts_everything_fails(small_dataset: Path) -> None:
    """With limits this wide the wrong generators pass too, and the check says so."""
    wide = config_for(
        small_dataset,
        ONLY_S3,
        "validation.check2_station_limit=1000",
        "validation.check2_tier_limit=0.9",
        "validation.check2_outage_tolerance=0.99",
        "validation.check2_spread_tolerance=0.99",
    )
    result = run_check2(wide, 0, small_dataset)
    assert [rule.passed for rule in result.rules] == [True, True, True, True, True, False]
    assert "accepted: " in result.rules[-1].found


def test_every_wrong_generator_differs_from_the_right_one(small_dataset: Path) -> None:
    """Chances stay between 0 and 1, and only a scenario with long outages has all seven."""
    tiers = ("high",) * 16 + ("medium",) * 15 + ("low",) * 16
    chances = np.array([0.878] * 16 + [0.791] * 15 + [0.469] * 16)

    def differs(wrong: WrongGenerator) -> bool:
        if isinstance(wrong.model, SharedDraws | FallingChances):
            return True  # its chances are right on average, which is why it is hard to notice
        other = getattr(wrong.model, "stickiness", 0.0)
        same_chances = np.array_equal(wrong.model.assigned_probability(), chances)
        return not same_chances or other != wrong.assigned.stickiness

    for stickiness, number in ((0.0, 5), (0.9, 7)):
        wrong = wrong_generators("S", Assigned(tiers, chances, stickiness))
        assert len(wrong) == number and all(differs(one) for one in wrong)
        for one in wrong:
            assert ((one.model.assigned_probability() >= 0).all()) and (
                one.model.assigned_probability() <= 1
            ).all()


# ------------------------------------------------------------------------------------ the command
def test_the_command_reports_and_logs_its_limits(
    small_dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(small_dataset)
    settings = [part for one in data_overrides(small_dataset) for part in ("--set", one)]
    done = CliRunner().invoke(app, ["validate", "check2", "--set", ONLY_S3, *settings])
    assert done.exit_code == 0, done.output
    assert "check2 passed" in done.output and "BHS" not in done.output
    logs = validation_folder(small_dataset) / "logs"
    newest = max(logs.iterdir(), key=lambda folder: folder.stat().st_mtime_ns)
    events = {event["event"]: event for event in read_events(newest / EVENTS_FILE)}
    assert events["validation_started"]["data"]["limits"]["check2_station_limit"] == 3.9
    assert events["availability_checked"]["data"]["accepted"] is True
    assert events["wrong_generator_checked"]["data"]["rejected"] is True
    assert events["validation_finished"]["data"]["passed"] is True
    assert "BHS" not in (newest / EVENTS_FILE).read_text(encoding="utf-8")


def test_a_failed_check_has_an_exit_status_of_its_own(
    small_dataset: Path,
    monkeypatch: pytest.MonkeyPatch,
    break_scenario: Callable[[str, str], None],
) -> None:
    monkeypatch.chdir(small_dataset)
    break_scenario("S3", "forgets_the_outages")
    settings = [part for one in data_overrides(small_dataset) for part in ("--set", one)]
    done = CliRunner().invoke(app, ["validate", "check2", "--set", ONLY_S3, *settings])
    assert done.exit_code == EXIT_CHECK_FAILED
    assert "check2 FAILED; report:" in done.output and "Traceback" not in done.output


def test_without_prepared_data_the_command_says_what_to_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    done = CliRunner().invoke(app, ["validate", "check2"])
    assert done.exit_code == EXIT_DATA and "Traceback" not in done.output
