"""A small Experiment 2 from the pilot to the choice, on made-up data with real runs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.experiments.exp2.choice_file import ChoiceFileError, read_choice
from ambagai.experiments.planner import PlanError
from ambagai.experiments.runner import run_experiment
from ambagai.logging.read_events import Event, read_events
from tests.small_plans import copy_dataset, small_overrides

# Every station is selected whenever it is online, so 12 rounds are enough to be feasible.
SETTINGS = (
    "timing.median_bandwidth=79.1",
    "fl.T=12",
    "fl.K=47",
    "selection.floor.rho=0.0",
    "exp2.K_grid=[47]",
    "exp2.rho_grid=[0.0, 0.05]",
    "exp2.mechanisms=[f3ast, rbcs_f]",
    "exp.seeds=[0]",
    "model.mlp.hidden=[8, 8]",
    # Fast enough that the scores differ after 12 rounds.
    "train.lr=0.3",
)


@pytest.fixture(scope="module")
def played(
    small_dataset: Path, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[str], list[Event]]:
    """Run it once.

    Returns:
        The project root, the ``--set`` values and the events of its log.
    """
    root = copy_dataset(small_dataset, tmp_path_factory.mktemp("exp2") / "project")
    changed = small_overrides(small_dataset, *SETTINGS)
    _, log = run_experiment("exp2", root, changed, workers=3)
    return root, changed, read_events(log / "events.jsonl")


def data_of(events: list[Event], name: str) -> list[dict]:
    """The numbers of every event with a name."""
    return [event["data"] for event in events if event["event"] == name]


def test_the_pilot_runs_first_and_its_runs_are_used_again(
    played: tuple[Path, list[str], list[Event]],
) -> None:
    """Three stages: the pilot, the rest of the grid, one step past its edge."""
    root, _, events = played
    pilot, rest, beyond = [
        [(c["settings"]["selection.mechanism"], c["settings"]["fl.K"],
          c["settings"]["selection.floor.rho"]) for c in plan["conditions"]]
        for plan in data_of(events, "plan_made")
    ]  # fmt: skip
    assert pilot == [("f3ast", 47, 0.0), ("rbcs_f", 47, 0.0)]
    assert rest == [("f3ast", 47, 0.05), ("rbcs_f", 47, 0.05)]
    # A grid with one K goes on at 42, for the winner alone.
    assert len({mechanism for mechanism, _, _ in beyond}) == 1 and {42} <= {k for _, k, _ in beyond}
    folders = {path.parent.name for path in (root / "runs/exp2").glob("*/seed_0")}
    assert len(folders) == len(pilot) + len(rest) + len(beyond)
    assert len(data_of(events, "pilot_measured")) == 2
    assert len(data_of(events, "grid_extended")) == 1


def test_the_choice_follows_from_the_logged_numbers(
    played: tuple[Path, list[str], list[Event]],
) -> None:
    """The highest mean of the feasible ones, worked out again from the log."""
    root, _, events = played
    choice = read_choice(root / "results/exp2/trial/exp2_choice.json", trial=True)
    ranked = data_of(events, "configuration_ranked")
    best = max((one for one in ranked if one["feasible"]), key=lambda one: one["mean_val_ba"])
    assert choice.settings["selection.mechanism"] == best["mechanism"]
    assert choice.chosen is not None and choice.chosen["feasible"]
    assert choice.chosen["lowest_participation"] >= choice.participation_target
    # The log has eight decimals.
    assert choice.chosen["mean_val_ba"] == pytest.approx(best["mean_val_ba"], abs=1e-7)
    assert len(choice.configurations) == len(ranked)
    [chosen] = data_of(events, "configuration_chosen")
    assert chosen["chosen"]["condition_id"] == choice.chosen["condition_id"]


def test_a_trial_leaves_nothing_for_experiment_3(
    played: tuple[Path, list[str], list[Event]],
) -> None:
    root, _, _ = played
    assert not (root / "results/exp2_choice.json").exists()
    path = root / "results/exp2/trial/exp2_choice.json"
    assert json.loads(path.read_text())["trial"] is True
    with pytest.raises(ChoiceFileError, match="only a trial"):
        read_choice(path)


def test_the_choice_names_an_engine_that_is_not_the_usual_one(
    played: tuple[Path, list[str], list[Event]],
) -> None:
    """The engine is part of a run's hash, so without its name a full set could not be read."""
    root, _, _ = played
    stored = json.loads((root / "results/exp2/trial/exp2_choice.json").read_text())
    assert stored["without_effect"] == {"engine.name": "native"}


def test_a_broken_floor_stops_the_experiment(
    played: tuple[Path, list[str], list[Event]], tmp_path: Path
) -> None:
    """One bad round in one finished run is enough: nothing is chosen, and the log says where."""
    root = copy_dataset(played[0], tmp_path / "project")
    choice = root / "results/exp2/trial/exp2_choice.json"
    choice.unlink()
    [summary] = root.glob("runs/exp2/rbcs_f_S2_K47_rho0.05_*/seed_0/summary.json")
    summary.write_text(json.dumps(json.loads(summary.read_text()) | {"floor_violations": 1}))
    with pytest.raises(PlanError, match=r"in RBCS-F, K 47, floor 0.05. That is a mistake"):
        run_experiment("exp2", root, played[1], workers=3)
    assert not choice.exists()
    log = max((root / "runs/exp2/logs").iterdir()) / "events.jsonl"
    events = read_events(log)
    assert len(data_of(events, "floor_broken")) == 1 and not data_of(events, "configuration_chosen")


def test_the_same_command_again_runs_nothing(played: tuple[Path, list[str], list[Event]]) -> None:
    """All stages are found finished, and the choice is the same file."""
    root, changed, _ = played
    path = root / "results/exp2/trial/exp2_choice.json"
    before = path.read_bytes()
    _, log = run_experiment("exp2", root, changed, workers=3)
    assert not data_of(read_events(log / "events.jsonl"), "run_finished")
    assert path.read_bytes() == before


def test_the_dry_run_lists_the_whole_grid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """And not only the pilot, which is what runs first."""
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["exp", "exp2", "--dry-run"])
    assert result.exit_code == 0
    assert "39 conditions, 390 runs, 0 of them done" in result.output
