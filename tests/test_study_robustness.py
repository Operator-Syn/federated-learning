"""T-sens in ``results all`` and ``results verify``, from real small runs of two variants (CP8)."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import CONFIG_DIR_ENV, load_config
from ambagai.experiments.sensitivity import experiment_of
from ambagai.reporting import robustness_tables
from ambagai.study.compare import FileCheck
from ambagai.study.remake import State, remake_study
from ambagai.study.robustness import make_robustness
from ambagai.study.verify import Verified, verify_study
from tests.small_plans import copy_dataset, play
from tests.small_relabelling import made_up_builds
from tests.small_study import CONFIGS
from tests.test_experiments_exp3 import by_hand

# One variant with a tau of its own, and one with the main tau.
VARIANTS = ("surge13", "deadline_long")
TABLES = "sensitivity/trial/rbcs_f_K5_rho0.1/tables"

Project = tuple[Path, list[str]]


def two_variants(root: Path) -> Path:
    """Copy ``configs/`` with two sensitivity variants only, because seven take long to run."""
    place = root / "configs"
    shutil.copytree(CONFIGS, place)
    base = yaml.safe_load((place / "base.yaml").read_text(encoding="utf-8"))
    every = base["sensitivity"]["variants"]
    base["sensitivity"]["variants"] = {name: every[name] for name in VARIANTS}
    (place / "base.yaml").write_text(yaml.safe_dump(base), encoding="utf-8")
    return place


@pytest.fixture(scope="module")
def finished(
    small_experiments: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory
) -> Project:
    """Experiment 3 and two variants with K = 5, two scenarios and two seeds, with all results."""
    root = copy_dataset(small_experiments[0], tmp_path_factory.mktemp("robustness") / "project")
    quick = [*small_experiments[1], "exp3.scenarios=[S0, S2]", *by_hand("rbcs_f", 5, 0.1)]
    with pytest.MonkeyPatch.context() as patch, made_up_builds():
        patch.setenv(CONFIG_DIR_ENV, str(two_variants(root)))
        for name in ("exp3", *(f"sensitivity_{one}" for one in VARIANTS)):
            play(name, root, quick)
        results = root / "results"
        make_robustness(remake_study(root, results, quick), results, quick)
    return root, quick


@pytest.fixture
def project(finished: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    """A copy that a test may break, entered as the current folder."""
    root = copy_dataset(finished[0], tmp_path / "project")
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root / "configs"))
    monkeypatch.chdir(root)
    return root, finished[1]


def results(what: str, quick: list[str]) -> Result:
    """Give a command of ``ambagai results``."""
    options = [part for one in quick for part in ("--set", one)]
    return CliRunner().invoke(app, ["results", what, *options])


def rows_of(root: Path) -> list[dict[str, str]]:
    """The rows of T-sens as they are stored."""
    text = (root / "results" / TABLES / "T-sens.csv").read_text(encoding="utf-8")
    return list(csv.DictReader(text.splitlines()))


def checks_of(found: Verified) -> list[FileCheck]:
    """What was compared of the robustness tables."""
    return [one for one in [*found.files, *found.counted] if one.file.startswith("sensitivity/")]


def remove_a_run(root: Path, experiment: str) -> None:
    """Take one run of the mechanism away."""
    shutil.rmtree(next((root / "runs" / experiment).glob("rbcs_f_S2_*/seed_1")))


def test_the_same_tables_come_from_one_command(project: Project) -> None:
    """``results all`` makes them last, from every set of runs."""
    root, quick = project
    before = {path: path.read_bytes() for path in (root / "results" / TABLES).iterdir()}
    assert len(before) == 9
    shutil.rmtree(root / "results/sensitivity")
    output = results("all", quick).output
    assert "robustness: 3 of 3 sets of runs have numbers\n" in output
    assert f"wrote results/{TABLES}/T-sens.md" in output
    assert {path: path.read_bytes() for path in before} == before


def test_a_difference_is_that_of_the_variants_own_table(finished: Project) -> None:
    """One way to a number: the cell of T-sens and that of the variant's T-exp3."""
    root, _ = finished
    for name in VARIANTS:
        place = root / f"results/sensitivity_{name}/trial/rbcs_f_K5_rho0.1/tables/T-exp3.csv"
        own = {
            (row["Scenario"], row["Measure"]): row["Difference"]
            for row in csv.DictReader(place.read_text(encoding="utf-8").splitlines())
        }
        ours = {(r["Scenario"], r["Measure"]): r[f"{name}: difference"] for r in rows_of(root)}
        # Without a tau, T-exp3 leaves out the row, while T-sens always has one row per finding.
        assert {row: text for row, text in ours.items() if text} == own
        assert len(ours) == 2 * 5 and len(own) >= 2 * 4


def test_what_a_change_cannot_reach_is_named(finished: Project) -> None:
    """The server waits for everyone it can reach, and no mechanism looks at the labels."""
    for row in rows_of(finished[0]):
        if row["Measure"] == "Time to tau":
            continue
        # The chapter says which change reaches which measure, and the runs agree.
        expected = {
            "Lowest u": {"surge13", "deadline_long"},
            "Round duration": {"surge13"},
        }.get(row["Measure"], {"deadline_long"})
        # So little data gives some other equal scores as well, by chance.
        assert expected <= set(row["Same numbers in"].split(", ")), row


def test_the_record_names_the_runs_behind_every_column(finished: Project) -> None:
    """Two scenarios, two approaches and two seeds for each set. Runs for tau alone are not in."""
    record = json.loads((finished[0] / "results" / TABLES / "T-sens.meta.json").read_text())
    assert len(record["runs"]) == 3 * 8 and record["trial"]


# -------------------------------------------------------------------------------- results verify
def test_every_file_is_compared_and_the_main_numbers_are_counted_again(project: Project) -> None:
    root, quick = project
    checks = checks_of(verify_study(root, root / "results", quick))
    assert not [one for check in checks for one in check.differences]
    assert len(checks) == 9 + 1
    # Two scenarios x four measures: a difference and a sign for each of 3 columns, and the answer.
    assert checks[-1].file.endswith("T-sens.csv, counted again")
    assert checks[-1].values == 2 * 4 * (3 * 2 + 1)


def test_a_changed_number_is_found_twice(project: Project) -> None:
    """Beside the table made again, and beside the plain means of the summaries."""
    root, quick = project
    path, rows = root / "results" / TABLES / "T-sens.csv", rows_of(root)
    rows[0]["surge13: difference"] = "0.987"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    wrong = [check.file for check in checks_of(verify_study(root, root / "results", quick))
             if check.differences]  # fmt: skip
    assert wrong == [f"{TABLES}/T-sens.csv", f"{TABLES}/T-sens.csv, counted again"]


def test_a_mistake_in_the_code_of_the_table_is_found(
    project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Columns in the wrong order: the table made again has the same mistake."""
    root, quick = project
    in_order = robustness_tables._in_each_set

    def mixed_up(finding, sets):  # noqa: ANN001, ANN202
        """Put the main run's numbers under the first variant and the other way round."""
        (first, one), (second, other), *rest = in_order(finding, sets)
        return [(first, other), (second, one), *rest]

    monkeypatch.setattr(robustness_tables, "_in_each_set", mixed_up)
    make_robustness(remake_study(root, root / "results", quick), root / "results", quick)
    wrong = [check.file for check in checks_of(verify_study(root, root / "results", quick))
             if check.differences]  # fmt: skip
    assert wrong == [f"{TABLES}/T-sens.csv, counted again"]


# ----------------------------------------------------------------------------- what is not there
def test_a_variant_that_lacks_a_run_is_named_by_both_commands(project: Project) -> None:
    """The complete table stays stored, and the new one says what it lacks."""
    root, quick = project
    remove_a_run(root, "sensitivity_surge13")
    made = results("all", quick)
    assert made.exit_code == 5
    assert "robustness: 2 of 3 sets of runs have numbers, so the tables are NOT complete" in (
        made.output
    )
    assert "  surge13, not finished: S2 lacks a run" in made.output
    assert {row["Robust"] for row in rows_of(root)} <= {"cannot tell", "no", "no direction"}
    checked = results("verify", quick)
    assert checked.exit_code != 0
    assert "robustness tables: NOT checked, because these have no numbers:" in checked.output


def test_a_variant_with_damaged_runs_is_a_column_that_says_so(project: Project) -> None:
    root, quick = project
    [broken] = (root / "runs/sensitivity_surge13").glob("rbcs_f_S2_*/seed_1/summary.json")
    broken.write_text("{")
    made = results("all", quick)
    assert made.exit_code == 3
    assert "surge13, cannot be used: " in made.output
    assert {row["surge13: result"] for row in rows_of(root)} == {"cannot be used"}


def test_a_variant_with_only_an_unfinished_run_is_begun(project: Project) -> None:
    """Otherwise a run that was stopped would hide that the tables are not there yet."""
    root, quick = project
    shutil.rmtree(root / f"runs/{experiment_of(VARIANTS[1])}")
    first = root / f"runs/{experiment_of(VARIANTS[0])}"
    for run in first.glob("*/seed_*"):
        (run / "summary.json").unlink()
    made = make_robustness(remake_study(root, root / "results", quick), root / "results", quick)
    assert made is not None
    assert [one.name for one in made.open] == list(load_config().sensitivity.variants)


def test_without_a_sensitivity_run_there_is_no_table(project: Project) -> None:
    """Experiments 1 to 3 can be finished and checked alone."""
    root, quick = project
    for name in VARIANTS:
        shutil.rmtree(root / f"runs/sensitivity_{name}")
    shutil.rmtree(root / "results/sensitivity")
    remade = remake_study(root, root / "results", quick)
    assert [one.state for one in remade][2] is State.small
    assert make_robustness(remade, root / "results", quick) is None
    assert not (root / "results/sensitivity").exists()
    assert verify_study(root, root / "results", quick).robustness is None
