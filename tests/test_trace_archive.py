"""The archive of the run summaries: complete, the same every time, and without station names."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

import pytest

from ambagai.trace.archive import ArchiveResult, archive_runs
from ambagai.trace.run_index import Whereabouts
from ambagai.trace.run_lists import RunListError, read_lists
from tests.small_archive import CONDITION, STATION, add_run, add_table, named_run, small_project

LISTS = Path("results/run-summaries")


def archive(root: Path, trials: bool = False) -> ArchiveResult:
    """Archive the runs of a project."""
    return archive_runs(root, root / "results", trials)


def everything_in(path: Path) -> dict[str, str]:
    """Read every file of an archive."""
    with zipfile.ZipFile(path) as file:
        return {name: file.read(name).decode("utf-8") for name in file.namelist()}


def test_the_named_runs_are_packed_and_listed(tmp_path: Path) -> None:
    """A run that no result names stays out."""
    root = small_project(tmp_path)
    add_run(root, run=named_run(seed=5))
    result = archive(root)
    assert [(one.experiment, one.runs) for one in result.archived] == [("exp1", 1)]
    inside = everything_in(root / LISTS / "exp1.zip")
    assert list(inside) == [
        f"runs/exp1/{CONDITION}/seed_0/{name}"
        for name in ("summary.json", "config.resolved.yaml", "provenance.json")
    ]
    [listed] = read_lists(root / LISTS)
    [run] = listed.runs
    assert (run.name, run.config_hash) == (named_run().name, named_run().config_hash)
    assert run.commit == "c0"


def test_the_same_runs_give_the_same_archive(tmp_path: Path) -> None:
    root = small_project(tmp_path)
    archive(root)
    before = {path.name: path.read_bytes() for path in (root / LISTS).iterdir()}
    for path in (root / "runs").rglob("*.json"):
        path.touch()
    archive(root)
    assert before == {path.name: path.read_bytes() for path in (root / LISTS).iterdir()}
    assert sorted(before) == ["exp1.csv", "exp1.meta.json", "exp1.zip"]


def test_a_run_that_nobody_has_is_named(tmp_path: Path) -> None:
    root = small_project(tmp_path)
    add_table(root, named_run(), named_run(seed=3), name="T-exp1")
    result = archive(root)
    assert [(str(one.run.name), one.where) for one in result.lost] == [
        (f"{CONDITION}/seed_3", Whereabouts.nowhere)
    ]
    assert result.archived[0].runs == 1


def test_an_archive_never_loses_runs_that_are_not_here(tmp_path: Path) -> None:
    """A clone has the list and not the runs, and must not write an empty one over it."""
    root = small_project(tmp_path)
    add_run(root, run=named_run(seed=1))
    add_table(root, named_run(), named_run(seed=1))
    archive(root)
    before = (root / LISTS / "exp1.csv").read_bytes()
    shutil.rmtree(root / "runs/exp1" / CONDITION / "seed_1")
    [one] = archive(root).archived
    assert one.left == "1 of its 2 runs are not on this computer" and not one.files
    assert (root / LISTS / "exp1.csv").read_bytes() == before


def test_a_run_of_two_experiments_is_kept_for_both(tmp_path: Path) -> None:
    """Experiment 3 has the chosen configuration of Experiment 2 under S2 too."""
    root = small_project(tmp_path)
    for experiment in ("exp2", "exp3"):
        add_run(root, experiment)
        add_table(root, named_run(), folder=f"{experiment}/tables", name=f"T-{experiment}")
    assert [(one.experiment, one.runs) for one in archive(root).archived] == [
        ("exp1", 1), ("exp2", 1), ("exp3", 1),
    ]  # fmt: skip
    for listed in read_lists(root / LISTS):
        assert [run.name for run in listed.runs] == [named_run().name]
        inside = everything_in(listed.archive)
        assert all(name.startswith(f"runs/{listed.experiment}/") for name in inside) and inside


def test_an_archive_keeps_a_run_that_only_another_experiment_has_here(tmp_path: Path) -> None:
    """Written again, Experiment 3's archive would be without it, although the run is known."""
    root = small_project(tmp_path)
    own, shared = named_run(seed=1), named_run()
    add_run(root, "exp3", own)
    add_run(root, "exp3", shared)
    add_table(root, own, shared, folder="exp3/tables", name="T-exp3")
    archive(root)
    shutil.rmtree(root / "runs/exp3" / CONDITION / "seed_0")
    left = {one.experiment: one.left for one in archive(root).archived}
    assert left == {"exp1": "", "exp3": "1 of its 2 runs are not on this computer"}
    assert [len(one.runs) for one in read_lists(root / LISTS)] == [1, 2]


def test_trials_have_an_archive_of_their_own(tmp_path: Path) -> None:
    root = small_project(tmp_path)
    add_run(root, run=named_run(seed=7))
    add_table(root, named_run(seed=7), folder="exp1/trial/tables", trial=True)
    archive(root)
    archive(root, trials=True)
    seeds = [
        [run.seed for run in read_lists(root / place)[0].runs] for place in (LISTS, LISTS / "trial")
    ]
    assert seeds == [[0], [7]]


def test_nothing_is_written_without_results(tmp_path: Path) -> None:
    result = archive(tmp_path)
    assert (result.outputs, result.archived, result.lost) == (0, [], [])
    assert not (tmp_path / LISTS).exists()


@pytest.mark.parametrize("damage", ["", "condition_id,seed\na,x\n"])
def test_a_damaged_list_is_an_error(tmp_path: Path, damage: str) -> None:
    """A run may be missing from it, so nothing is written over it."""
    root = small_project(tmp_path)
    archive(root)
    (root / LISTS / "exp1.csv").write_text(damage, encoding="utf-8")
    with pytest.raises(RunListError, match=r"exp1\.csv"):
        archive(root)


# --------------------------------------------------------------------------------- station names
def station_names(root: Path) -> set[str]:
    """The names of all stations, which every run folder has in its ``tiers.json``."""
    return {
        station["station_id"]
        for path in root.glob("runs/*/*/seed_*/tiers.json")
        for station in json.loads(path.read_text(encoding="utf-8"))["stations"]
    }


def test_the_file_with_the_station_names_stays_out(tmp_path: Path) -> None:
    root = small_project(tmp_path)
    archive(root)
    written = json.dumps(everything_in(root / LISTS / "exp1.zip"))
    assert STATION not in written and "tiers.json" not in written


def test_no_station_of_real_runs_is_in_an_archive_or_a_list(
    finished_study: Path, tmp_path: Path
) -> None:
    """The lists are public, and both they and the archives come from folders that have names."""
    root = tmp_path / "project"
    shutil.copytree(finished_study, root)
    names = station_names(root)
    assert len(names) > 1
    result = archive(root)
    assert {one.experiment for one in result.archived} == {"exp1", "exp2", "exp3"}
    assert not result.lost
    for listed in read_lists(root / LISTS):
        folders = {path.parent for path in root.glob(f"runs/{listed.experiment}/*/*/summary.json")}
        assert len(listed.runs) == len(folders)
    written = [path.read_text(encoding="utf-8") for path in (root / LISTS).glob("exp*.[cm]*")]
    written += [
        text for path in (root / LISTS).glob("*.zip") for text in everything_in(path).values()
    ]
    assert len(written) > 6
    assert [name for name in names if any(name in text for text in written)] == []
