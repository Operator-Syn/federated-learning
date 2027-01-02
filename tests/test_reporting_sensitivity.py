"""The report of a sensitivity run: Experiment 3's tables, and how often stations were late."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.logging.finished_run import open_run
from ambagai.reporting.late_table import late_share
from ambagai.study.compare import Difference
from ambagai.study.extent import covered, not_started
from ambagai.study.remake import State, remake_study, study_experiments
from ambagai.study.verify import Verified, verify_study
from tests.small_plans import copy_dataset, play
from tests.small_relabelling import made_up_builds
from tests.test_experiments_exp3 import by_hand

FOUR = ["T-exp3", "T-exp3-measures", "T-exp3-tiers", "T-exp3-verdict"]
NAMES = ("sensitivity_surge13", "sensitivity_random_tiers", "sensitivity_round_noise_high")
PLACE = "trial/rbcs_f_K5_rho0.1/tables"


@pytest.fixture(scope="module")
def small(
    small_experiments: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[str]]:
    """Three finished variants with K = 5 on made-up data, each with its report."""
    root = copy_dataset(small_experiments[0], tmp_path_factory.mktemp("reports") / "project")
    quick = [*small_experiments[1], "exp3.scenarios=[S0, S2]", *by_hand("rbcs_f", 5, 0.1)]
    with made_up_builds():
        for name in NAMES:
            play(name, root, quick)
    return root, quick


@pytest.fixture
def project(
    small: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[str]]:
    """A copy that a test may break, entered as the current folder."""
    root = copy_dataset(small[0], tmp_path / "project")
    monkeypatch.chdir(root)
    return root, small[1]


def rows_of(root: Path, name: str, table: str) -> list[dict[str, str]]:
    """The rows of a stored table."""
    path = root / "results" / name / PLACE / f"{table}.csv"
    return list(csv.DictReader(path.read_text(encoding="utf-8").splitlines()))


def results(what: str, *names: str, quick: list[str]) -> Result:
    """Give a command of ``ambagai results``."""
    options = [part for one in quick for part in ("--set", one)]
    return CliRunner().invoke(app, ["results", what, *names, *options])


def about_variants(found: Verified) -> list[Difference]:
    """The differences in files of the sensitivity runs."""
    return [one for one in found.differences if one.file.startswith("sensitivity_")]


# --------------------------------------------------------------------------------------- the tables
@pytest.mark.parametrize("name", NAMES)
def test_every_variant_has_the_tables_of_experiment_3(
    name: str, small: tuple[Path, list[str]]
) -> None:
    """And T-late where late updates are dropped. Every title names the variant."""
    folder = small[0] / "results" / name / PLACE
    late = ["T-late"] if "noise" in name else []
    assert sorted(path.stem for path in folder.glob("*.csv")) == [*FOUR, *late]
    assert not (folder.parent / "figures").exists()
    for path in folder.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        title = text.splitlines()[0]
        assert "TRIAL" in title and f"variant {name.removeprefix('sensitivity_')} (" in title
        assert "no second answer to RQ5" in text


def test_the_runs_for_tau_are_in_no_table(small: tuple[Path, list[str]]) -> None:
    """K = 5 is compared. The S0 runs with K = 10 give tau, and the note says where it is from."""
    root, _ = small
    rows = rows_of(root, "sensitivity_surge13", "T-exp3-measures")
    assert [(row["Scenario"], row["Approach"], row["Runs"]) for row in rows] == [
        (scenario, approach, "2")
        for scenario in ("S0", "S2")
        for approach in ("Baseline", "RBCS-F")
    ]
    text = (root / "results/sensitivity_surge13" / PLACE / "T-exp3.md").read_text(encoding="utf-8")
    assert "from this variant's own S0 runs of the baseline" in text
    assert "S0 runs of Experiment 1" not in text


def test_drawn_tiers_have_a_mean_number_of_stations_that_lack_a_level(
    small: tuple[Path, list[str]],
) -> None:
    """Each seed has other stations in a tier, so the number of one seed would be wrong."""
    root, quick = small
    rows = rows_of(root, "sensitivity_random_tiers", "T-exp3-tiers")
    runs = [open_run(path) for path in (root / "runs/sensitivity_random_tiers").glob("*S0*/seed_*")]
    for row in rows[:3]:
        counts = {run.seed: run.summary["tier_n_flagged"][row["Tier"]] for run in runs}
        shown = float(row["Stations that lack a level"])
        assert shown == pytest.approx(sum(counts.values()) / 2)
        assert row["Stations"] == {"high": "16", "medium": "15", "low": "16"}[row["Tier"]]
    assert quick


def test_the_late_share_is_counted_from_the_rounds(small: tuple[Path, list[str]]) -> None:
    """Each place is on time, late or offline, so the three shares add up to one."""
    root, _ = small
    rows = rows_of(root, "sensitivity_round_noise_high", "T-late")
    assert len(rows) == 4
    for row in rows:
        shares = [float(row[name]) for name in ("Late", "Offline", "Update counted")]
        assert sum(shares) == pytest.approx(1)
    [folder] = (root / "runs/sensitivity_round_noise_high").glob("baseline_fedavg_S2_*")
    runs = [open_run(folder / f"seed_{seed}") for seed in (0, 1)]
    again = []
    for run in runs:
        table = run.rounds(["selected", "timeouts"])
        late = sum(len(stations) for stations in table["timeouts"])
        again.append(late / sum(len(stations) for stations in table["selected"]))
    assert [late_share(run) for run in runs] == again
    [row] = [r for r in rows if (r["Scenario"], r["Approach"]) == ("S2", "Baseline")]
    assert float(row["Late"]) == pytest.approx(sum(again) / 2)


# ------------------------------------------------------------- the commands for runs and results
@pytest.mark.parametrize("name", NAMES)
def test_check_collect_and_report_work_for_a_variant(
    name: str, project: tuple[Path, list[str]]
) -> None:
    root, quick = project
    check = results("check", name, quick=quick)
    assert check.exit_code == 0 and "passed as a small version only" in check.output
    collected = results("collect", name, quick=quick)
    assert collected.exit_code == 0
    assert (root / "results" / name / "trial/rbcs_f_K5_rho0.1/runs.parquet").is_file()
    before = {path: path.read_bytes() for path in (root / "results" / name / PLACE).iterdir()}
    shutil.rmtree(root / "results" / name / PLACE)
    assert results("report", "--experiment", name, quick=quick).exit_code == 0
    assert {path: path.read_bytes() for path in before} == before


def test_a_missing_run_of_a_variant_is_named_with_its_command(
    project: tuple[Path, list[str]],
) -> None:
    root, quick = project
    shutil.rmtree(next((root / "runs/sensitivity_surge13").glob("rbcs_f_S2_*/seed_1")))
    check = results("check", "sensitivity_surge13", quick=quick)
    assert check.exit_code != 0 and "S2, rbcs_f: seed 1" in check.output
    assert "ambagai exp sensitivity_surge13 --set" in check.output


def test_the_study_asks_for_all_variants_once_one_is_started(
    project: tuple[Path, list[str]],
) -> None:
    """Before that Experiments 1 to 3 can be finished and checked alone."""
    root, quick = project
    remade = {one.name: one for one in remake_study(root, root / "results", quick)}
    assert len(remade) == 10
    assert {remade[name].state for name in NAMES} == {State.small}
    assert remade["sensitivity_surge20"].state is State.waiting
    assert "surge20" in remade["sensitivity_surge20"].leaves_open
    for name in NAMES:
        shutil.rmtree(root / "runs" / name)
    assert study_experiments(root, quick) == ["exp1", "exp2", "exp3"]


def test_the_stored_tables_of_a_variant_are_held_against_its_runs(
    project: tuple[Path, list[str]],
) -> None:
    root, quick = project
    found = verify_study(root, root / "results", quick)
    counted = {check.file for check in found.counted}
    # The main experiments of this project were never written as tables.
    assert not about_variants(found)
    for name in NAMES:
        for table in ("T-exp3-measures", "T-exp3-verdict"):
            assert f"{name}/{PLACE}/{table}.csv, counted again" in counted
    path = root / "results/sensitivity_surge13" / PLACE / "T-exp3-measures.meta.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"title": "another"}))
    [difference] = about_variants(verify_study(root, root / "results", quick))
    assert difference.file.endswith("T-exp3-measures.meta.json")


def test_the_last_line_says_how_much_was_looked_at() -> None:
    three = ["exp1", "exp2", "exp3"]
    assert covered(three) == "Experiments 1 to 3"
    assert covered([*three, *NAMES]) == "Experiments 1 to 3 and 3 sensitivity variants"
    [line] = not_started(three)
    assert "not started" in line and not not_started([*three, NAMES[0]])
