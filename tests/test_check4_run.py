"""Validation check 4 from the made-up stations to its report (T-EXP-07).

The whole check runs once, on the simulator's own F3AST, RBCS-F and E3CS. So a change that takes one
of them away from its paper is noticed with the other tests.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from ambagai.cli import EXIT_CHECK_FAILED, app
from ambagai.config.loader import load_config
from ambagai.config.registry import MECHANISMS
from ambagai.config.schema import ResolvedConfig, SelectionConfig, ValidationConfig
from ambagai.experiments.check4.faults import NeverLearns, PassedOn
from ambagai.experiments.check4.figure import share_so_far
from ambagai.experiments.check4.outcomes import Outcome, places_filled, same_numbers_rule
from ambagai.experiments.check4.play import Played, play
from ambagai.experiments.check4.run import SUBJECTS, run_check4
from ambagai.experiments.check4.stages import Stage
from ambagai.experiments.check4.subjects import Case, e3cs_cases, f3ast_cases
from ambagai.experiments.validation import CheckResult, Rule, trial_reasons, validation_folder
from ambagai.logging.log_files import EVENTS_FILE
from ambagai.logging.read_events import read_events
from ambagai.selection.e3cs import E3CS
from ambagai.selection.f3ast import F3AST

CONFIG = load_config(experiment="validation_check4")
_EVENTS = ("validation_started", "mechanism_checked", "wrong_mechanism_checked")


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An empty repository: the check needs no data."""
    return tmp_path_factory.mktemp("check4")


@pytest.fixture(scope="module")
def results() -> list[CheckResult]:
    """Where the command below leaves its result."""
    return []


@pytest.fixture(scope="module")
def command_output(root: Path, results: list[CheckResult]) -> str:
    """Run the whole check once, with the command, on the simulator's mechanisms."""

    def keep_result(config: ResolvedConfig, seed: int, folder: Path) -> CheckResult:
        results.append(run_check4(config, seed, folder))
        return results[0]

    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        patch.setattr("ambagai.experiments.check4.run.run_check4", keep_result)
        done = CliRunner().invoke(app, ["validate", "check4"])
    assert done.exit_code == 0, done.output
    return done.output


@pytest.fixture(scope="module")
def finished(command_output: str, results: list[CheckResult]) -> CheckResult:
    """The result of that one check."""
    assert command_output
    return results[0]


# ----------------------------------------------------------------------- the simulator's mechanisms
def test_the_simulators_mechanisms_follow_their_papers(finished: CheckResult) -> None:
    """Six rules for F3AST, six for RBCS-F, seven for E3CS and one for the planted mistakes."""
    assert finished.passed, [rule for rule in finished.rules if not rule.passed]
    assert len(finished.rules) == 6 + 6 + 7 + 1


def test_every_planted_mistake_is_rejected(finished: CheckResult) -> None:
    """The last rule says so, and the report names each mistake."""
    n_faults = sum(len(subject.faults) for subject in SUBJECTS)
    assert finished.rules[-1].found == f"all {n_faults} rejected"
    text = finished.files[0].read_text(encoding="utf-8")
    assert all(fault.mistake in text for subject in SUBJECTS for fault in subject.faults)
    assert "ACCEPTED" not in text


def test_the_files_hold_everything(finished: CheckResult) -> None:
    """The report has no gap, and the table has every station of every case."""
    assert [path.name for path in finished.files] == ["check4.md", "check4.csv", "check4.png"]
    text = finished.files[0].read_text(encoding="utf-8")
    assert "**Result: passed.**" in text and "{" not in text and "nan" not in text
    table = pd.read_csv(finished.files[1])
    assert table.groupby(["mechanism", "case"]).size().to_dict() == {
        ("F3AST", "toy"): 2, ("F3AST", "study"): 47,
        ("RBCS-F", "fair"): 40, ("RBCS-F", "fast"): 40, ("RBCS-F", "study"): 47,
        ("E3CS", "paper"): 100, ("E3CS", "study"): 47,
    }  # fmt: skip
    assert finished.files[2].read_bytes().startswith(b"\x89PNG")


def test_the_origin_says_what_was_drawn_with(finished: CheckResult) -> None:
    """No run is behind this check, so its seed and settings are what makes it repeatable."""
    path = finished.files[0].with_suffix(".meta.json")
    origin = json.loads(path.read_text(encoding="utf-8"))
    assert origin["runs"] == [] and not origin["trial"]
    assert set(origin["drawn"]) == {"seed", "config_hash"}


# -------------------------------------------------------------------------------- how it is played
def small_stage(online: list[list[int]], rows: list[int], k: int) -> Stage:
    """A stage small enough to follow by hand."""
    marks = np.array(online, dtype=np.bool_)
    names = tuple(f"station {number}" for number in range(marks.shape[1]))
    return Stage("small", names, np.array(rows), k, marks, np.ones(marks.shape), 1.0, 0)


def test_the_weights_are_read_from_the_averaged_model() -> None:
    """E3CS with 1 of 4 rows returned: that station counts 0.25 and the old model 0.75."""
    config = e3cs_cases(CONFIG, 0)[0].selection
    played = play(E3CS(config), small_stage([[1, 0]], [100, 300], 2))
    assert played.weights.tolist() == [[0.25, 0.0]]
    assert played.kept.tolist() == [0.75]
    assert played.returned.tolist() == [[True, False]]


def test_the_state_is_the_one_the_round_used() -> None:
    """The first reported rate is the starting rate, not the one after the first round."""
    toy = f3ast_cases(CONFIG, 0)[0]
    played = play(F3AST(toy.selection), small_stage([[1, 1], [1, 1]], [100, 100], 1))
    assert played.states["rate"][0].tolist() == [0.5, 0.5]
    assert played.states["rate"][1] == pytest.approx([0.5005, 0.4995])


def test_an_offline_or_missing_station_does_not_fill_a_place() -> None:
    """Of three rounds only the first has the one online station and nobody else."""
    stage = small_stage([[1, 0], [1, 0], [1, 0]], [1, 1], 2)
    selected = np.array([[True, False], [True, True], [False, False]])
    played = Played(stage, selected, np.zeros((3, 2)), np.ones(3), {})
    assert places_filled(played).tolist() == [True, False, False]


def test_a_state_that_is_not_reported_fails() -> None:
    """A mechanism that reports nothing must not pass because there is nothing to compare."""
    rule = same_numbers_rule("rates", {"toy": np.array([0.0, np.nan])})
    assert not rule.passed and "inf" in rule.found


def test_the_share_so_far_counts_from_the_first_round() -> None:
    """Selected in rounds 1 and 2 but not 3: 1, 1 and 2 / 3."""
    stage = small_stage([[1], [1], [1]], [1], 1)
    selected = np.array([[True], [True], [False]])
    played = Played(stage, selected, np.zeros((3, 1)), np.ones(3), {})
    case = replace(f3ast_cases(CONFIG, 0)[0], stage=stage)
    share = share_so_far(Outcome(case, played), np.array([True]))
    assert share == pytest.approx([1, 1, 2 / 3])


# ------------------------------------------------------------------------------- broken mechanisms
class ForgetfulF3AST(NeverLearns):
    """An F3AST that never learns, registered like the simulator's own."""

    def __init__(self, config: SelectionConfig) -> None:
        """Wrap the correct one."""
        super().__init__(F3AST(config))


@pytest.fixture
def forgetful() -> Iterator[None]:
    """Put a broken F3AST in place of the correct one until the test ends."""
    original = MECHANISMS["f3ast"].target
    MECHANISMS.register("f3ast", f"{__name__}:ForgetfulF3AST")
    yield
    MECHANISMS.register("f3ast", original)


def judge_only(name: str, limits: ValidationConfig) -> list[bool]:
    """Judge one mechanism without its planted mistakes and return which rules passed."""
    subject = next(one for one in SUBJECTS if one.name == name)
    cases: list[Case] = subject.cases(CONFIG, 0)
    outcomes = {case.key: Outcome(case, play(case.build(), case.stage)) for case in cases}
    return [rule.passed for rule in subject.judge(outcomes, limits)]


@pytest.mark.usefixtures("forgetful")
def test_a_broken_mechanism_fails_its_rules() -> None:
    """The rates, the score, the weights and the paper's example are all wrong."""
    assert not all(judge_only("F3AST", CONFIG.validation))


def test_a_wrapper_that_changes_nothing_is_accepted() -> None:
    """So a planted mistake is rejected for its mistake and not for being wrapped."""
    toy = f3ast_cases(CONFIG, 0)[0]
    stage = replace(toy.stage, online=toy.stage.online[:200], times=toy.stage.times[:200])
    plain, wrapped = (play(one, stage) for one in (toy.build(), PassedOn(toy.build())))
    assert np.array_equal(plain.selected, wrapped.selected)
    assert np.array_equal(plain.weights, wrapped.weights)


# ------------------------------------------------------------------------------ trials and command
@pytest.mark.parametrize(
    ("setting", "reasons"),
    [
        ("validation.check4_toy_tolerance=0.1", ["validation.check4_toy_tolerance"]),
        ("validation.check2_station_limit=5", []),  # the limit of another check
        ("engine.name=native", []),
    ],
)
def test_a_changed_setting_makes_a_trial(setting: str, reasons: list[str]) -> None:
    """Only what can change the outcome counts."""
    config = load_config(experiment="validation_check4", overrides=[setting])
    assert trial_reasons("check4", config, [0], [0]) == reasons


def test_the_command_logs_every_mechanism_and_mistake(
    finished: CheckResult, command_output: str, root: Path
) -> None:
    """The log has the limits, the settings and the outcome of every play."""
    assert finished.passed and "check4 passed" in command_output
    folder = next((validation_folder(root) / "logs").iterdir())
    events = read_events(folder / EVENTS_FILE)
    of = {name: [one["data"] for one in events if one["event"] == name] for name in _EVENTS}
    assert of["validation_started"][0]["limits"]["check4_toy_tolerance"] == 0.02
    assert [one["mechanism"] for one in of["mechanism_checked"]] == ["F3AST", "RBCS-F", "E3CS"]
    assert all(one["accepted"] for one in of["mechanism_checked"])
    assert of["mechanism_checked"][0]["cases"][0]["expected"] == {"step": 0.001, "start": 0.5}
    assert len(of["wrong_mechanism_checked"]) == sum(len(one.faults) for one in SUBJECTS)
    assert all(one["broken_rules"] for one in of["wrong_mechanism_checked"])


def test_a_failed_check_has_an_exit_status_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A script can tell a failed check from a crash."""
    failed = CheckResult("check4", (Rule("a rule", "0", "1", passed=False),), (Path("check4.md"),))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ambagai.experiments.check4.run.run_check4", lambda *_: failed)
    done = CliRunner().invoke(app, ["validate", "check4"])
    assert done.exit_code == EXIT_CHECK_FAILED
    assert "check4 FAILED; report:" in done.output and "Traceback" not in done.output
