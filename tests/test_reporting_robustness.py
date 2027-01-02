"""T-sens and its two companions on made-up runs of Experiment 3 and its seven variants (M8)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from ambagai.config.changes import flat_settings
from ambagai.config.loader import load_config
from ambagai.experiments.catalog import find_experiment
from ambagai.experiments.sensitivity import (
    SensitivityRuns,
    experiment_of,
    variant_in,
    without_change,
)
from ambagai.metrics.tau_file import make_tau, write_tau
from ambagai.reporting.catalog import ReportInput
from ambagai.reporting.exp3_compared import compare_runs
from ambagai.reporting.robustness import (
    as_run_set,
    held_to_one_change,
    main_run,
    write_robustness,
)
from ambagai.reporting.robustness_tables import Progress, RunSet, finding_rows_to_read
from ambagai.reporting.tau_times import reference_config
from ambagai.stats.ci import MeanInterval
from ambagai.stats.compare import HIGHER, LOWER, NOT_TESTED, PairedResult
from ambagai.stats.robustness import Finding, Robustness, SameVerdict
from tests.made_up_pairs import SETUP, Fate, report_input

CHANGES = load_config("exp3").sensitivity.variants
TABLES = ["T-sens", "T-sens-flips", "T-sens-verdict"]
RATE, SCORE = "Lowest u", "Test BA"

Fates = Mapping[str, Fate]


# ----------------------------------------------------------------------------------- made-up sets
def made_up(
    root: Path,
    name: str = "",
    fates: Fates | None = None,
    *overrides: str,
    scenarios: Sequence[str] | None = None,
    seeds: Sequence[int] = range(10),
    with_tau: bool = True,
) -> ReportInput:
    """The finished runs of a variant, or of Experiment 3 when it has no name."""
    experiment = f"sensitivity_{name}" if name else "exp3"
    place = root / experiment
    data = report_input(
        place, SETUP, scenarios, seeds, *overrides, fates=fates, experiment=experiment
    )
    if "labels.upper_ratio" in CHANGES.get(name, {}):
        # Other labels are other prepared data.
        for run in data.runs:
            run.__dict__["provenance"] = run.provenance | {"data_manifests": {"clients": name}}
    if with_tau:
        s0 = reference_config(without_change(data.runs[0].config))
        data.results.mkdir(parents=True)
        tau = make_tau(s0.condition_id(), s0.config_hash(), range(10), [0.6] * 10, 1.0)
        write_tau(data.results / "tau.json", tau)
    return data


def all_sets(
    root: Path, main: Fates | None = None, **of_variants: Fates
) -> tuple[RunSet, list[RunSet]]:
    """Experiment 3 and every variant, complete, each with its own fates."""
    first = main_run(compare_runs(made_up(root, fates=main)))
    variants = [
        held_to_one_change(
            first,
            as_run_set(name, compare_runs(made_up(root, name, of_variants.get(name)))),
            change,
        )
        for name, change in CHANGES.items()
    ]
    return first, variants


def table(folder: Path, name: str = "T-sens") -> pd.DataFrame:
    """A table as it is used for calculating, every cell as it is written."""
    return pd.read_csv(folder / "tables" / f"{name}.csv", dtype=str, keep_default_na=False)


def rows(folder: Path, name: str = "T-sens") -> dict[tuple[str, str], dict[str, str]]:
    """The same by scenario and measure, or by scenario and nothing where there is no measure."""
    found = table(folder, name).to_dict("records")
    return {
        (str(row["Scenario"]), str(row.get("Measure", ""))): {
            str(k): str(v) for k, v in row.items()
        }
        for row in found
    }


def text(folder: Path, name: str = "T-sens") -> str:
    """A table as it is read."""
    return (folder / "tables" / f"{name}.md").read_text(encoding="utf-8")


def cells(folder: Path, name: str, *row: str) -> dict[str, str]:
    """One row of a table as it is read, by its heading."""
    lines = [line for line in text(folder, name).splitlines() if line.startswith("|")]
    split = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    [found] = [one for one in split if tuple(one[: len(row)]) == row]
    return dict(zip(split[0], found, strict=True))


# In S1 the mechanism is less accurate. In S3 the lowest rate is the baseline's.
MAIN = {"S1": Fate(ba=-0.05), "S3": Fate(min_u=0.05)}


@pytest.fixture(scope="module")
def complete(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """All eight sets with ten seeds: surge13 flips two findings, deadline_long loses one."""
    root = tmp_path_factory.mktemp("complete")
    others = {
        "surge13": {**MAIN, "S1": Fate(ba=0.05), "S2": Fate(min_u=0.01)},
        "deadline_long": {**MAIN, "S0": Fate(min_u=0.05)},
    }
    main, variants = all_sets(root, MAIN, **{name: others.get(name, MAIN) for name in CHANGES})
    write_robustness(root / "sensitivity", main, variants)
    return root / "sensitivity"


# -------------------------------------------------------------------------------- the complete set
def test_eight_complete_sets_give_three_results(complete: Path) -> None:
    assert sorted(path.stem for path in (complete / "tables").glob("*.md")) == TABLES
    assert not (complete / "trial").exists()
    assert all("TRIAL" not in text(complete, name) for name in TABLES)
    assert all("NOT COMPLETE" not in text(complete, name) for name in TABLES)


def test_rows_are_scenario_by_measure_and_columns_the_sets(complete: Path) -> None:
    """Chapter 11: rows = measure x scenario, columns = the main run and each variant."""
    found = rows(complete)
    scenarios = load_config("exp3").exp3.scenarios
    assert len(found) == len(scenarios) * 5
    heads = list(cells(complete, "T-sens", "S2", RATE))
    assert heads[5:-1] == ["Main run", *CHANGES]


def test_the_answers_of_the_findings(complete: Path) -> None:
    """Everything else has the same sign everywhere."""
    found = rows(complete)
    told = {key: row["Robust"] for key, row in found.items() if row["Robust"] != "yes"}
    assert told == {
        ("S0", RATE): "no",
        ("S1", SCORE): "no",
        ("S2", RATE): "no",
        ("S3", RATE): "no direction",
        # The made-up runs give both approaches the same station scores and round durations.
        **{(s, "Station BA, low"): "no direction" for s in load_config("exp3").exp3.scenarios},
        **{(s, "Round duration"): "no direction" for s in load_config("exp3").exp3.scenarios},
        **{(s, "Time to tau"): "no direction" for s in load_config("exp3").exp3.scenarios},
    }
    assert found["S1", SCORE]["Flips in"] == "surge13"
    assert found["S0", RATE]["Zero in"] == "deadline_long"


def test_a_cell_has_sign_interval_and_what_the_test_found(complete: Path) -> None:
    rate, score = cells(complete, "T-sens", "S2", RATE), cells(complete, "T-sens", "S1", SCORE)
    assert rate["Main run"] == "+0.050 ± 0.000, significant"
    assert rate["surge13"] == "-0.040 ± 0.000, significant"
    assert score["Main run"] == "-0.050 ± 0.005, significant"
    assert score["surge13"] == "+0.049 ± 0.005, significant"
    assert rate["Because"] == "flips in surge13"


def test_a_cell_says_when_zero_is_inside_the_interval(complete: Path) -> None:
    """Such a difference has a sign that luck alone can have given."""
    inside = cells(complete, "T-sens", "S2", SCORE)["Main run"]
    assert inside.startswith("-0.001 ± 0.00") and inside.endswith(", zero inside, not significant")
    assert "zero inside" in cells(complete, "T-sens", "S2", "Round duration")["Main run"]


def test_no_significance_where_nothing_was_tested(complete: Path) -> None:
    """Only the two measures of the outperform rule have a p value (Yash, Dec 31)."""
    for (scenario, measure), row in rows(complete).items():
        tested = measure in (RATE, SCORE)
        read = cells(complete, "T-sens", scenario, measure)
        for name in ("Main run", *CHANGES):
            assert ("significant" in read[name]) is tested
            assert (row[f"{name}: corrected p"] != "") is tested
            assert (row[f"{name}: result"] == "not tested") is not tested


def test_the_csv_has_the_parts_of_every_cell(complete: Path) -> None:
    row = rows(complete)["S2", RATE]
    assert (row["surge13: sign"], row["Main run: sign"]) == ("-", "+")
    assert float(row["surge13: difference"]) == pytest.approx(-0.04)
    assert float(row["surge13: 95% low"]) == pytest.approx(-0.04)
    # Sixteen tests in each set of runs: 16 x 2 / 1024.
    assert float(row["surge13: corrected p"]) == pytest.approx(16 * 2 / 1024)


def test_the_verdict_of_every_scenario_in_every_set(complete: Path) -> None:
    found = {scenario: row for (scenario, _), row in rows(complete, "T-sens-verdict").items()}
    assert {scenario: row["Same verdict"] for scenario, row in found.items()} == {
        "S0": "no", "S1": "no", "S2": "no", "S3": "yes",
        "S4@0.1": "yes", "S4@0.3": "yes", "S4@0.5": "yes", "S4@0.7": "yes",
    }  # fmt: skip
    assert [found["S1"][name] for name in ("Main run", "surge13", "surge20")] == ["no", "yes", "no"]
    assert found["S2"]["Because"] == "changes in surge13"
    # The same answer stands in every row of its own scenario, in the CSV and for a reader.
    for (scenario, measure), row in rows(complete).items():
        assert row["Same verdict here"] == found[scenario]["Same verdict"]
        shown = cells(complete, "T-sens", scenario, measure)
        assert shown["Same verdict here"] == found[scenario]["Same verdict"]


def test_every_flip_is_listed_for_the_discussion(complete: Path) -> None:
    """CP8: any finding whose direction flips."""
    found = table(complete, "T-sens-flips")
    columns = ["Scenario", "Measure", "Variant", "What happens", "Both intervals leave out zero"]
    assert found[columns].to_numpy().tolist() == [
        ["S1", SCORE, "surge13", "flips", "yes"],
        ["S2", RATE, "surge13", "flips", "yes"],
        ["S0", RATE, "deadline_long", "is zero", "no"],
    ]
    # For a reader the sign is there also when it is a plus, and the CSV has the plain numbers.
    row = cells(complete, "T-sens-flips", "S2", RATE)
    assert (row["Main run, difference"][0], row["Variant, difference"][0]) == ("+", "-")
    assert float(found["Main run, difference"][1]) > 0 > float(found["Variant, difference"][1])


# --------------------------------------------------------------- what agrees by itself, and by name
def test_a_variant_with_the_main_runs_numbers_is_named(complete: Path) -> None:
    """Its agreement is no sign of robustness. Here only the given fates are others."""
    others = [name for name in CHANGES if name != "surge13"]
    assert rows(complete)["S2", RATE]["Same numbers in"] == ", ".join(others)
    assert rows(complete)["S2", SCORE]["Same numbers in"] == ", ".join(CHANGES)
    note = text(complete)
    assert "**Agreement that says nothing.**" in note
    every = "Test BA; Lowest u; Station BA, low; Time to tau; Round duration"
    assert f"- deadline_short: {every}\n" in note
    assert "- surge13: Test BA in 7 of 8 scenarios; Lowest u in 7 of 8 scenarios; " in note


def test_a_verdict_is_the_same_by_itself_when_no_tested_value_changed(complete: Path) -> None:
    """All scenarios count: one other p value can change the correction of the rest."""
    found = {row["Same numbers in"] for row in rows(complete, "T-sens-verdict").values()}
    unchanged = [name for name in CHANGES if name not in {"surge13", "deadline_long"}]
    assert found == {", ".join(unchanged)}
    assert f"In {', '.join(unchanged)} both tested measures have" in text(
        complete, "T-sens-verdict"
    )


def test_one_other_value_in_one_seed_is_enough_to_count(tmp_path: Path) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    data = small(tmp_path, "deadline_long")
    pair = {one.scenario: one for one in compare_runs(data).pairs}["S2"]
    [run] = [one for one in pair.adapted.runs if one.seed == 1]
    run.summary["min_u"] += 1e-6
    other = as_run_set("deadline_long", compare_runs(data))
    same = held_to_one_change(main, other, CHANGES["deadline_long"]).same_as_main
    assert ("S2", "min_u") not in same and ("S0", "min_u") in same
    # The last digit can come from another processor.
    run.summary["min_u"] -= 1e-6
    run.summary["min_u"] *= 1 + 1e-14
    again = as_run_set("deadline_long", compare_runs(data))
    again = held_to_one_change(main, again, CHANGES["deadline_long"])
    assert ("S2", "min_u") in again.same_as_main


def test_without_any_shared_number_there_is_no_note(tmp_path: Path) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    write_robustness(tmp_path / "out", main, [replace(main, name="surge13")])
    assert "Agreement that says nothing" not in text(tmp_path / "out" / TRIAL)


@pytest.mark.parametrize("name", [one for one in CHANGES if not one.startswith("surge")])
def test_a_variant_with_the_main_labels_has_the_main_tau(tmp_path: Path, name: str) -> None:
    """The file is that of the main run, and the variant's change is undone to find it."""
    main = made_up(tmp_path, scenarios=["S0", "S2"], seeds=[0, 1])
    data = small(tmp_path, name)
    data.results.mkdir(parents=True)
    shutil.copy(main.results / "tau.json", data.results / "tau.json")
    ours, theirs = compare_runs(data).tau.tau, compare_runs(main).tau.tau
    assert ours is not None and ours == theirs


def test_every_variant_is_listed_under_its_own_name() -> None:
    """Two of them swapped would put the numbers of one into the column of the other."""
    for name, change in CHANGES.items():
        config = load_config(experiment_of(name))
        assert variant_in(config) == name
        registered = find_experiment(experiment_of(name))
        assert isinstance(registered, SensitivityRuns) and registered.name == experiment_of(name)
        settings = flat_settings(config.to_dict())
        assert {key: settings[key] for key in change} == change


def test_every_table_says_what_each_variant_changes(complete: Path) -> None:
    for name in TABLES:
        assert "surge13 has labels.upper_ratio = 1.3" in text(complete, name)
        assert "timing.per_round_jitter = 0.5 and timing.timeout_reachable = True" in text(
            complete, name
        )
        assert "RBCS-F with K = 10 and a participation floor of 0.1" in text(complete, name)


def test_the_record_names_every_run_of_every_set(complete: Path) -> None:
    for name in TABLES:
        record = json.loads((complete / "tables" / f"{name}.meta.json").read_text())
        assert len(record["runs"]) == 8 * 160 and not record["trial"]
        assert len({(run["condition_id"], run["seed"]) for run in record["runs"]}) == 8 * 160


def result(outcome: str, mean: float, dropped: int = 0) -> PairedResult:
    """One comparison of S2 with an interval that leaves out zero."""
    interval = MeanInterval(mean, mean - 0.01, mean + 0.01, 10)
    return PairedResult("S2", "min_u", 10 - dropped, list(range(dropped)), interval, outcome)


@pytest.mark.parametrize(
    ("found", "text"),
    [
        (result(HIGHER, 0.05), "+0.050 ± 0.010, significant"),
        # One seed that is far off pulls the mean below zero, and nine of ten ranks say higher.
        (result(HIGHER, -0.05), "-0.050 ± 0.010, significant the other way, by ranks"),
        (result(LOWER, 0.05), "+0.050 ± 0.010, significant the other way, by ranks"),
        (result(NOT_TESTED, 0.05, dropped=9), "+0.050 ± 0.010, 1 of 10 pairs"),
    ],
)
def test_a_cell_never_contradicts_itself_without_saying_so(found: PairedResult, text: str) -> None:
    sets = [RunSet(name, Progress.compared) for name in ("Main run", "surge13")]
    findings = [Finding("S2", "min_u", found, {"surge13": found})]
    [row] = finding_rows_to_read(
        Robustness(findings, [SameVerdict("S2", None, {"surge13": None})]), sets
    )
    assert row["Main run"] == row["surge13"] == text


# -------------------------------------------------------------------------- what is not complete
TRIAL = "trial/rbcs_f_K10_rho0.1"


def small(root: Path, name: str = "", fates: Fates | None = None, *overrides: str) -> ReportInput:
    """A set with two scenarios and two seeds."""
    return made_up(
        root, name, fates, *overrides, scenarios=["S0", "S2"], seeds=[0, 1], with_tau=False
    )


def test_two_seeds_show_directions_and_decide_no_verdict(tmp_path: Path) -> None:
    """A trial: the signs can be read, and no verdict is called the same."""
    main = main_run(compare_runs(small(tmp_path)))
    other = as_run_set("surge13", compare_runs(small(tmp_path, "surge13")))
    write_robustness(tmp_path / "out", main, [other])
    folder = tmp_path / "out" / TRIAL
    assert text(folder).startswith("# TRIAL, NOT A RESULT: T-sens")
    assert cells(folder, "T-sens", "S2", RATE)["Main run"] == "+0.050 ± 0.000, cannot decide"
    assert rows(folder)["S2", RATE]["Robust"] == "yes"
    assert set(table(folder, "T-sens-verdict")["Same verdict"]) == {"cannot tell"}
    # The same reason in both columns is said once.
    assert text(folder).count("exp.seeds is [0, 1]") == 1


def test_a_run_of_a_variant_that_skipped_a_station_makes_a_trial(tmp_path: Path) -> None:
    """The main run and the other variants are results, and the reason names where it lies."""
    main = main_run(compare_runs(made_up(tmp_path)))
    data = made_up(tmp_path, "surge13")
    data.runs[0].summary["has_skipped_trainings"] = True
    other = as_run_set("surge13", compare_runs(data))
    assert main.compared and not main.compared.why_trial
    write_robustness(tmp_path / "out", main, [other])
    assert not (tmp_path / "out/tables").exists()
    found = text(tmp_path / "out" / TRIAL)
    assert found.startswith("# TRIAL, NOT A RESULT: T-sens")
    assert "- surge13: " in found and "went on without a station that failed twice" in found


def test_a_variant_has_the_reasons_of_its_own_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not those of Experiment 3, although its comparison is the same code."""
    variant = type(find_experiment("sensitivity_surge13"))
    monkeypatch.setattr(variant, "why_trial", lambda self, config: ["a reason of the variant"])
    data = small(tmp_path, "surge13")
    assert "a reason of the variant" in compare_runs(data, "sensitivity_surge13").why_trial
    assert "a reason of the variant" not in compare_runs(data, "exp3").why_trial


def test_without_tau_its_row_stays_and_says_so(tmp_path: Path) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    write_robustness(tmp_path / "out", main, [replace(main, name="surge13")])
    row = cells(tmp_path / "out" / TRIAL, "T-sens", "S2", "Time to tau")
    assert (row["Main run"], row["Robust"]) == ("no tau", "cannot tell")


def test_a_variant_that_lacks_a_run_is_no_column_with_numbers(tmp_path: Path) -> None:
    """Never compared in part, named in every file, and no finding is robust."""
    main = main_run(compare_runs(small(tmp_path)))
    data = small(tmp_path, "surge13")
    part = as_run_set("surge13", compare_runs(replace(data, runs=data.runs[:-1])))
    write_robustness(tmp_path / "out", main, [part, replace(main, name="surge20")])
    folder = tmp_path / "out" / TRIAL
    for name in TABLES:
        assert "(NOT COMPLETE: 1 of 3 columns have no numbers)" in text(folder, name)
        assert "surge13, not finished: S2 lacks a run" in text(folder, name)
        record = json.loads((folder / "tables" / f"{name}.meta.json").read_text())
        assert "surge13 has no numbers, S2 lacks a run" in record["why_trial"][0]
        assert len(record["runs"]) == 2 * 8
    row = cells(folder, "T-sens", "S0", RATE)
    assert (row["surge13"], row["Robust"]) == ("not finished", "cannot tell")
    assert row["Because"] == "no number in surge13"
    assert "yes" not in set(table(folder)["Robust"])
    assert "so far; " in text(folder, "T-sens-flips")


def test_a_flip_is_listed_while_another_variant_is_missing(tmp_path: Path) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    worse = {"S2": Fate(min_u=0.01)}
    flipped = as_run_set("surge13", compare_runs(small(tmp_path, "surge13", worse)))
    missing = RunSet("surge20", Progress.unfinished, why_open="no run yet")
    write_robustness(tmp_path / "out", main, [flipped, missing])
    folder = tmp_path / "out" / TRIAL
    assert table(folder, "T-sens-flips")["Variant"].tolist() == ["surge13"]
    row = cells(folder, "T-sens", "S2", RATE)
    assert (row["Robust"], row["surge20"]) == ("no", "not finished")
    assert row["Because"] == "flips in surge13; no number in surge20"


def test_without_the_main_run_nothing_holds(tmp_path: Path) -> None:
    main = RunSet("Main run", Progress.unfinished, why_open="no run yet")
    other = as_run_set("surge13", compare_runs(small(tmp_path, "surge13")))
    write_robustness(tmp_path / "out", main, [other])
    assert set(table(tmp_path / "out" / TRIAL)["Robust"]) == {"cannot tell"}


def test_without_any_run_there_is_no_table(tmp_path: Path) -> None:
    empty = RunSet("Main run", Progress.unfinished, why_open="no run yet")
    assert write_robustness(tmp_path / "out", empty, [replace(empty, name="surge13")]) == []
    assert not (tmp_path / "out").exists()


# ----------------------------------------------------------------------------------- mixed runs
@pytest.mark.parametrize(
    ("name", "overrides", "found"),
    [
        ("deadline_long", ["train.lr=0.5"], "S0, baseline: train.lr is 0.5 and not "),
        ("deadline_long", ["timing.deadline_scale=0.5"], "timing.deadline_scale is not 1.5"),
        ("round_noise_low", ["timing.timeout_reachable=false"], "timing.timeout_reachable is not"),
    ],
)
def test_a_variant_with_more_than_its_change_is_not_compared(
    tmp_path: Path, name: str, overrides: list[str], found: str
) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    other = as_run_set(name, compare_runs(small(tmp_path, name, None, *overrides)))
    held = held_to_one_change(main, other, CHANGES[name])
    assert held.progress is Progress.unusable and found in held.why_open
    write_robustness(tmp_path / "out", main, [held])
    row = cells(tmp_path / "out" / TRIAL, "T-sens", "S2", RATE)
    assert (row[name], row["Robust"]) == ("cannot be used", "cannot tell")


def test_another_mechanism_is_not_compared(tmp_path: Path) -> None:
    """A table with one method in the main run and another one in a variant compares methods."""
    main = main_run(compare_runs(small(tmp_path)))
    setup = replace(SETUP, mechanism="f3ast")
    data = report_input(
        tmp_path / "other", setup, ["S0", "S2"], [0, 1], experiment="sensitivity_deadline_long"
    )
    other = as_run_set("deadline_long", compare_runs(data))
    held = held_to_one_change(main, other, CHANGES["deadline_long"])
    assert "S0, mechanism: selection.mechanism is f3ast and not rbcs_f" in held.why_open


@pytest.mark.parametrize(
    ("name", "data_of", "found"),
    [
        ("surge13", {"clients": "a"}, "its data was not labelled again"),
        ("deadline_long", {"clients": "b"}, "it read other prepared data"),
    ],
)
def test_only_other_labels_need_other_data(
    tmp_path: Path, name: str, data_of: dict[str, str], found: str
) -> None:
    main = main_run(compare_runs(small(tmp_path)))
    data = small(tmp_path, name)
    assert (
        held_to_one_change(main, as_run_set(name, compare_runs(data)), CHANGES[name]).progress
        is Progress.compared
    )
    for run in data.runs:
        run.__dict__["provenance"] = run.provenance | {"data_manifests": data_of}
    held = held_to_one_change(main, as_run_set(name, compare_runs(data)), CHANGES[name])
    assert found in held.why_open


def test_the_engine_is_no_second_change(tmp_path: Path) -> None:
    """Both engines end at the same model."""
    main = main_run(compare_runs(small(tmp_path)))
    data = small(tmp_path, "deadline_long", None, "engine.name=native")
    other = as_run_set("deadline_long", compare_runs(data))
    assert held_to_one_change(main, other, CHANGES["deadline_long"]).progress is Progress.compared
