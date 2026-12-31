"""``ambagai results check``: nothing is missing, damaged or wrongly paired without a word."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.experiments.completeness import Completeness, check_completeness
from ambagai.experiments.completeness_text import describe
from ambagai.experiments.exp1 import REPORTED_MEASURES
from ambagai.experiments.pairing import require_paired
from ambagai.experiments.planner import PlanError
from ambagai.experiments.run_state import RunState
from ambagai.experiments.runner import plan_jobs, run_experiment
from ambagai.logging.read_events import Event, read_events
from ambagai.logging.summary import METRIC_FIELDS
from ambagai.reporting.catalog import REPORTS, Report, read_input, write_report
from ambagai.reporting.checked import UncheckedRunsError, read_checked_input
from ambagai.reporting.run_groups import GroupError
from tests.small_plans import BY_HAND, QUICK, copy_dataset, play, small_overrides

Small = tuple[Path, list[str]]


@pytest.fixture
def small(small_experiments: Small, tmp_path: Path) -> Small:
    """A copy of the small experiments that a test may break."""
    return copy_dataset(small_experiments[0], tmp_path / "project"), small_experiments[1]


def folder_of(root: Path, scenario: str, seed: int = 0, experiment: str = "exp1") -> Path:
    """The folder of one run of a scenario."""
    [folder] = root.glob(f"runs/{experiment}/*_{scenario}_*/seed_{seed}")
    return folder


def change_json(path: Path, **changed: object) -> None:
    """Give some fields of a JSON file another value."""
    path.write_text(json.dumps(json.loads(path.read_text()) | changed))


def states(result: Completeness) -> dict[str, tuple[RunState, str]]:
    """State and reason of every run that is not finished, by its name."""
    return {one.job.name: (one.verdict.state, one.verdict.reason) for one in result.not_usable}


def options(overrides: list[str]) -> list[str]:
    """The ``--set`` values as they are typed."""
    return [part for one in overrides for part in ("--set", one)]


# ------------------------------------------------------------------------------- a complete set
def test_a_complete_small_set_passes_as_a_small_version_only(small_experiments: Small) -> None:
    result = check_completeness("exp1", *small_experiments)
    text = "\n".join(describe(result))
    assert result.passed and len(result.finished) == 6 and result.pairing.n_compared == 6
    assert "passed as a small version only" in text and "the full set is complete" not in text
    assert any(reason.startswith("exp.seeds is [0, 1],") for reason in result.why_small)


def test_experiment_3_counts_the_baseline_of_experiment_1(small_experiments: Small) -> None:
    root, changed = small_experiments
    result = check_completeness("exp3", root, [*changed, *BY_HAND])
    assert result.passed and len(result.finished) == 12
    assert [job.experiment for job in result.finished].count("exp1") == 6


def test_the_full_set_is_looked_for_without_the_settings_of_the_small_one(
    small_experiments: Small,
) -> None:
    """The made-up runs have other settings, so not one of the 80 is there."""
    root, changed = small_experiments
    data_only = [one for one in changed if one.startswith(("data.", "features."))]
    result = check_completeness("exp1", root, [*data_only, QUICK[0]])
    assert not result.passed and result.counts == {RunState.missing: 80}
    assert len(result.extra.left_out) == 6
    assert "  missing: every condition: seeds 0, 1, 2, 3, 4, 5, 6, 7, 8 and 9" in describe(result)


def test_the_settings_can_come_from_a_file(small_experiments: Small, tmp_path: Path) -> None:
    root, changed = small_experiments
    file = tmp_path / "small.yaml"
    file.write_text("exp:\n  seeds: [0, 1]\n")
    rest = [one for one in changed if not one.startswith("exp.seeds")]
    result = check_completeness("exp1", root, rest, file)
    assert result.passed
    assert any(reason.startswith("exp.seeds is [0, 1],") for reason in result.why_small)


@pytest.mark.parametrize("name", ["exp1", "exp2", "exp3"])
def test_the_check_and_the_report_look_for_the_same_runs(tmp_path: Path, name: str) -> None:
    given = list(BY_HAND) if name == "exp3" else []
    planned = {
        job.condition.label: job.config.config_hash() for job in plan_jobs(name, tmp_path, given)
    }
    config = load_config(name, overrides=given)
    report: Report = REPORTS.get_entry(name).resolve()
    asked = {
        label: load_config(
            name, overrides=[*given, *(f"{key}={json.dumps(one)}" for key, one in settings.items())]
        ).config_hash()
        for label, settings in report.conditions(config).items()
    }
    assert asked == planned


# -------------------------------------------------------------------------------- what can be wrong
def test_a_missing_and_an_unfinished_run_are_named(small: Small) -> None:
    root, changed = small
    shutil.rmtree(folder_of(root, "S0", 1))
    going = folder_of(root, "S2", 0)
    going.rename(going.with_name(f"unfinished_{going.name}"))
    result = check_completeness("exp1", root, changed)
    assert states(result) == {
        "S0, seed 1": (RunState.missing, ""),
        "S2, seed 0": (RunState.missing, "it was stopped or is still going"),
    }
    text = "\n".join(describe(result))
    assert "missing: S0: seed 1\n" in text and "did NOT pass" in text
    assert "run `ambagai exp exp1 --set" in text


def test_a_damaged_run_is_named_with_its_file(small: Small) -> None:
    root, changed = small
    (folder_of(root, "S2") / "station_rounds.parquet").write_bytes(b"cut off")
    [(state, reason)] = states(check_completeness("exp1", root, changed)).values()
    assert state is RunState.damaged and reason.startswith("station_rounds.parquet")


def test_a_run_without_a_measure_that_the_tables_need_is_damaged(small: Small) -> None:
    """Such a run comes from an older version. No table may stop halfway at it."""
    root, changed = small
    summary = folder_of(root, "S2", 0) / "summary.json"
    fields = json.loads(summary.read_text())
    del fields["station_test_ba"]
    summary.write_text(json.dumps(fields | {"min_u": None}))
    result = check_completeness("exp1", root, changed)
    reason = "summary.json: it has no value for min_u, station_test_ba"
    assert states(result) == {"S2, seed 0": (RunState.damaged, reason)}


def test_an_empty_run_folder_is_a_missing_run_for_the_report_too(small: Small) -> None:
    root, changed = small
    folder = folder_of(root, "S2", 0)
    shutil.rmtree(folder)
    folder.mkdir()
    result = check_completeness("exp1", root, changed)
    assert states(result) == {"S2, seed 0": (RunState.missing, "")}
    assert len(read_checked_input("exp1", root, None, changed).runs) == 5


def test_a_run_without_a_station_does_not_count(small: Small) -> None:
    root, changed = small
    change_json(folder_of(root, "S2") / "summary.json", n_skipped_trainings=2)
    [(state, reason)] = states(check_completeness("exp1", root, changed)).values()
    assert state is RunState.skipped_station and "2 trainings" in reason


def test_runs_on_another_build_of_the_data_do_not_count(small: Small) -> None:
    root, changed = small
    with (root / "data/lrd-manifest.json").open("a") as file:
        file.write("\n")
    result = check_completeness("exp1", root, changed)
    assert result.counts == {RunState.other_data: 6} and not result.without_data
    assert any("put the same workbooks back" in line for line in describe(result))


def test_without_the_data_the_runs_are_compared_with_each_other(small: Small) -> None:
    root, changed = small
    shutil.rmtree(root / "data/processed")
    result = check_completeness("exp1", root, changed)
    assert result.passed and result.without_data
    assert any("not on this computer" in line for line in describe(result))
    file = folder_of(root, "S2") / "provenance.json"
    other = json.loads(file.read_text())["data_manifests"] | {"clients": "0" * 64}
    change_json(file, data_manifests=other)
    assert states(check_completeness("exp1", root, changed))["S2, seed 0"][0] is RunState.other_data


# ------------------------------------------------------------------------------------ the pairs
def _other_times(folder: Path) -> None:
    """One station gets another speed; the deadline stays, so the run by itself looks whole."""
    speeds = json.loads((folder / "timing.json").read_text())["u"]
    change_json(folder / "timing.json", u=[speeds[0] * 2, *speeds[1:]])


def _other_first_model(folder: Path) -> None:
    """The run started from other weights."""
    lines = (folder / "events.jsonl").read_text().splitlines()
    events = [json.loads(line) for line in lines]
    for event in events:
        if event["event"] == "model_built":
            event["data"]["first_weights_sha256"] = "0" * 64
    (folder / "events.jsonl").write_text("\n".join(map(json.dumps, events)) + "\n")


@pytest.mark.parametrize(
    ("change", "named"),
    [(_other_times, "other station times"), (_other_first_model, "other first models")],
)
def test_a_run_that_met_other_conditions_is_named(
    small: Small, change: Callable[[Path], None], named: str
) -> None:
    """Experiment 1 pairs every scenario with S0, which has the same stations and first model."""
    root, changed = small
    change(folder_of(root, "S2", 1))
    result = check_completeness("exp1", root, changed)
    [mismatch] = result.pairing.mismatches
    assert not result.passed and not result.not_usable
    assert mismatch.text == f"seed 1: {named} in S2 than in S0; S4@0.1"
    with pytest.raises(PlanError, match="did not meet the same conditions"):
        require_paired(result.finished)
    with pytest.raises(UncheckedRunsError, match=named):
        read_checked_input("exp1", root, None, changed)


def test_other_tiers_than_under_the_other_seeds_are_named(
    small: Small, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No seed decides the tiers, and a figure colours each station by its one tier."""
    root, changed = small
    path = folder_of(root, "S2", 1) / "tiers.json"
    stations = json.loads(path.read_text())["stations"]
    stations[0]["tier"] = "low" if stations[0]["tier"] != "low" else "high"
    change_json(path, stations=stations)
    [mismatch] = check_completeness("exp1", root, changed).pairing.mismatches
    assert mismatch.text == "other station tiers in S2, seed 1 than in the other 5 runs"
    monkeypatch.chdir(root)
    command = ["results", "report", "-e", "exp1", "--out-dir", "made", *options(changed)]
    assert "station tiers" in CliRunner().invoke(app, command).output
    # Without the check the report stops too, and before its first table.
    with pytest.raises(GroupError, match="change their tier"):
        write_report("exp1", root / "made", read_input("exp1", root, None, changed))
    assert not list((root / "made").rglob("T-*"))


def test_an_experiment_concludes_nothing_from_such_runs(small: Small) -> None:
    """All runs are finished, so the same command goes straight to the conclusion, and stops."""
    root, changed = small
    _other_times(folder_of(root, "S2", 1))
    shutil.rmtree(root / "results/exp3")
    with pytest.raises(PlanError, match="other station times in S2"):
        run_experiment("exp3", root, [*changed, *BY_HAND], workers=2)
    assert not (root / "results/exp3").exists()


def test_other_stations_online_are_noticed_between_the_approaches(
    small: Small, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenarios may differ in who is online, the two approaches in one scenario may not."""
    from ambagai.experiments import run_state

    root, changed = small
    path = folder_of(root, "S2", 0, "exp3") / "availability.npy"
    np.save(path, ~np.load(path))
    # Such a file contradicts the round table too. Without that look, only the pair shows it.
    monkeypatch.setattr(run_state, "find_damage", lambda job: "")
    result = check_completeness("exp3", root, [*changed, *BY_HAND])
    [mismatch] = result.pairing.mismatches
    assert mismatch.part == "times at which stations were online"
    assert {"S2, f3ast", "S2, baseline"} == {
        name for one in mismatch.names.values() for name in one
    }


# -------------------------------------------------------------------------------- beside the plan
def test_runs_of_another_seed_are_left_out_and_stop_nothing(small_experiments: Small) -> None:
    root, changed = small_experiments
    one_seed = [*(one for one in changed if not one.startswith("exp.seeds")), "exp.seeds=[0]"]
    result = check_completeness("exp1", root, one_seed)
    assert result.passed and len(result.extra.left_out) == 3
    assert any(line.startswith("left out: 3 finished runs") for line in describe(result))


def test_a_copied_run_in_a_wrong_place_stops_the_check(small: Small) -> None:
    """Every report would stop at it, so the check does not pass either."""
    root, changed = small
    run = folder_of(root, "S2", 0)
    shutil.copytree(run, run.with_name("seed_7"))
    result = check_completeness("exp1", root, changed)
    assert not result.passed and list(result.extra.unusable) == [f"{run.parent.name}/seed_7"]
    with pytest.raises(UncheckedRunsError, match="copied or renamed"):
        read_checked_input("exp1", root, None, changed)


# ------------------------------------------------------------------- what follows from the runs
EXP2 = (
    "timing.median_bandwidth=79.1", "fl.T=12", "fl.K=47", "selection.floor.rho=0.0",
    "exp2.K_grid=[47]", "exp2.rho_grid=[0.0]", "exp2.mechanisms=[f3ast]", "exp.seeds=[0]",
    "model.mlp.hidden=[4, 4]",
)  # fmt: skip


def test_the_step_past_the_edge_of_the_grid_belongs_to_experiment_2(
    small_dataset: Path, tmp_path: Path
) -> None:
    """The plan names one configuration. Its result asks for more, and so does the check."""
    root = copy_dataset(small_dataset, tmp_path / "project")
    changed = small_overrides(small_dataset, *EXP2)
    play("exp2", root, changed)
    result = check_completeness("exp2", root, changed)
    assert result.passed and len(result.checked) > 1
    beyond = result.checked[-1].job
    shutil.rmtree(beyond.folder)
    again = check_completeness("exp2", root, changed)
    assert [one.job.name for one in again.not_usable] == [beyond.name]
    write_report("exp2", tmp_path / "made", read_checked_input("exp2", root, None, changed))
    table = (tmp_path / "made/trial/tables/T-exp2.md").read_text()
    assert "the completeness check did not pass" in table
    [summary] = root.glob("runs/exp2/f3ast_S2_K47_rho0_*/seed_0/summary.json")
    change_json(summary, floor_violations=1)
    broken = check_completeness("exp2", root, changed)
    assert not broken.passed and "mistake in the code" in broken.open_end


# ----------------------------------------------------------------------- the report and the command
def test_a_report_on_incomplete_runs_carries_the_reason(small: Small) -> None:
    root, changed = small
    assert read_checked_input("exp1", root, None, changed).not_passed == []
    shutil.rmtree(folder_of(root, "S0", 1))
    [reason] = read_checked_input("exp1", root, None, changed).not_passed
    assert "5 of 6 runs are finished" in reason and "ambagai results check exp1" in reason


@pytest.mark.parametrize("experiment", ["exp1", "exp3"])
def test_every_table_of_a_report_says_that_the_check_did_not_pass(
    small: Small, monkeypatch: pytest.MonkeyPatch, experiment: str
) -> None:
    """All runs are there and read the same data. Only the check knows that it is not today's.

    The runs lack every measure that the experiment does not name as needed, so this also shows
    that a report reads no other one.
    """
    root, changed = small
    kept = {"overall_val_ba_final", "floor_slot_share", "n_below_rho", *REPORTED_MEASURES}
    for summary in root.glob("runs/*/*/seed_*/summary.json"):
        change_json(summary, **dict.fromkeys(set(METRIC_FIELDS) - kept))
    with (root / "data/lrd-manifest.json").open("a") as file:
        file.write("\n")
    given = [*changed, *BY_HAND] if experiment == "exp3" else changed
    monkeypatch.chdir(root)
    command = ["results", "report", "-e", experiment, "--out-dir", "made", *options(given)]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output
    tables = [path.read_text() for path in (root / "made").rglob("T-*.md")]
    assert tables and all("the completeness check did not pass" in text for text in tables)


def test_damaged_runs_stop_a_report(small: Small, monkeypatch: pytest.MonkeyPatch) -> None:
    """No table reads the final model, so only the check can notice that it is gone."""
    root, changed = small
    (folder_of(root, "S2", 0) / "final_model.pt").unlink()
    monkeypatch.chdir(root)
    command = ["results", "report", "-e", "exp1", "--out-dir", "made", *options(changed)]
    result = CliRunner().invoke(app, command)
    assert result.exit_code != 0 and "S2, seed 0 is damaged" in result.output
    assert not list((root / "made").rglob("T-*"))


def last_log(root: Path, experiment: str) -> list[Event]:
    """The events of the last check."""
    folder = max((root / "results" / experiment / "logs").glob("results-check_*"))
    return read_events(folder / "events.jsonl")


def test_the_command_says_what_the_log_says(small: Small, monkeypatch: pytest.MonkeyPatch) -> None:
    root, changed = small
    monkeypatch.chdir(root)
    passed = CliRunner().invoke(app, ["results", "check", "exp1", *options(changed)])
    assert passed.exit_code == 0, passed.output
    [verdict] = [e for e in last_log(root, "exp1") if e["event"] == "completeness_checked"]
    assert verdict["data"]["passed"] is True and verdict["data"]["full_set"] is False
    shutil.rmtree(root / "results/exp1/logs")
    (folder_of(root, "S2") / "timing.json").unlink()
    failed = CliRunner().invoke(app, ["results", "check", "exp1", *options(changed)])
    assert failed.exit_code == 4 and "timing.json" in failed.output
    [said] = [e for e in last_log(root, "exp1") if e["event"] == "completeness_checked"]
    assert said["message"].startswith("the completeness check did not pass: exp1: 5 of 6")
    events = {event["event"]: event["data"] for event in last_log(root, "exp1")}
    assert events["completeness_checked"]["states"] == {"damaged": 1, "finished": 5}
    [run] = events["runs_not_usable"]["runs"]
    assert (run["condition"], run["seed"]) == ("S2", 0) and "timing.json" in run["reason"]
    assert set(events["runs_expected"]["conditions"]) == {"S0", "S2", "S4@0.1"}


@pytest.mark.parametrize("command", ["check", "collect"])
def test_an_unknown_experiment_and_a_missing_choice_end_with_a_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.chdir(tmp_path)
    unknown = CliRunner().invoke(app, ["results", command, "exp9"])
    assert unknown.exit_code == 2 and "exp1" in unknown.output
    waiting = CliRunner().invoke(app, ["results", command, "exp3"])
    assert waiting.exit_code == 3 and "exp3.adapted.K" in waiting.output
