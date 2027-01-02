"""T-exp3 and its companions, the figures of Experiment 3, and the one command behind them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.container import ErrorbarContainer
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.experiments.adapted_setup import AdaptedSetup
from ambagai.metrics.tau_file import make_tau, write_tau
from ambagai.reporting.catalog import ReportInput
from ambagai.reporting.exp3 import write, write_tables
from ambagai.reporting.exp3_compared import compare_runs
from ambagai.reporting.looks import ADAPTED, BASELINE
from ambagai.reporting.run_groups import group_runs
from ambagai.reporting.run_pairs import PairedGroup, pair_groups
from ambagai.reporting.sweep_figures import draw_sweep, draw_times
from ambagai.reporting.tau_times import find_tau_times, reference_config
from tests.made_up_pairs import SETUP, Fate, report_input
from tests.small_plans import copy_dataset, play, small_overrides

TABLES = ("T-exp3", "T-exp3-measures", "T-exp3-tiers", "T-exp3-verdict")
FIGURES = ("F-1", "F-2", "F-3", "F-5", "F-6")
BY_HAND = ("mechanism", "K", "rho")


def names(folder: Path, suffix: str) -> tuple[str, ...]:
    """The files of one kind in a folder, without their ending."""
    return tuple(sorted(path.name.removesuffix(suffix) for path in folder.glob(f"*{suffix}")))


def table(folder: Path, name: str) -> pd.DataFrame:
    """A table as it is used for calculating."""
    return pd.read_csv(folder / "tables" / f"{name}.csv")


def text(folder: Path, name: str) -> str:
    """A table as it is read."""
    return (folder / "tables" / f"{name}.md").read_text(encoding="utf-8")


def leave_tau(data: ReportInput, *, ba_base: float = 0.65, seeds: int = 10) -> None:
    """Leave the ``tau.json`` that Experiment 1 writes from complete runs."""
    s0 = reference_config(data.runs[0].config)
    data.results.mkdir(parents=True, exist_ok=True)
    tau = make_tau(s0.condition_id(), s0.config_hash(), range(seeds), [ba_base] * seeds, 1.0)
    write_tau(data.results / "tau.json", tau)


# ------------------------------------------------------------------------------ the complete set
# In S2, S4@0.1 and S4@0.5 the mechanism reaches more stations and loses no accuracy.
MIXED = {
    "S0": Fate(min_u=0.01),
    "S1": Fate(ba=-0.05),
    "S3": Fate(min_u=0.05),
    "S4@0.3": Fate(ba=-0.05),
    "S4@0.7": Fate(min_u=0.05),
}


@pytest.fixture(scope="module")
def complete(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The report on all 160 runs of the setup that Experiment 2 chose, without tau."""
    root = tmp_path_factory.mktemp("complete")
    write(root / "results/exp3", report_input(root, fates=MIXED))
    return root / "results/exp3"


def test_every_table_and_figure_is_written(complete: Path) -> None:
    assert names(complete / "tables", ".md") == TABLES
    assert names(complete / "figures", ".png") == names(complete / "figures", ".pdf") == FIGURES
    assert not (complete / "trial").exists()
    assert all("TRIAL" not in text(complete, name) for name in TABLES)


def test_every_table_says_what_was_compared(complete: Path) -> None:
    for name in TABLES:
        assert "RBCS-F with K = 10 and a participation floor of 0.1" in text(complete, name)
        assert "mechanism, K, rho chosen by Experiment 2" in text(complete, name)


def test_the_verdict_of_every_scenario(complete: Path) -> None:
    """Ch3 3.5: yes only where the lowest rate is higher and the accuracy is not lower."""
    none = "no significant difference"
    verdict = table(complete, "T-exp3-verdict")
    found = verdict[["Scenario", "Lowest u", "Test BA", "Outperforms the baseline"]]
    assert found.to_numpy().tolist() == [
        ["S0", "lower", none, "no"],
        ["S1", "higher", "lower", "no"],
        ["S2", "higher", none, "yes"],
        ["S3", none, none, "no"],
        ["S4@0.1", "higher", none, "yes"],
        ["S4@0.3", "higher", "lower", "no"],
        ["S4@0.5", "higher", none, "yes"],
        ["S4@0.7", none, none, "no"],
    ]
    rates = [-0.04, 0.05, 0.05, 0.0, 0.05, 0.05, 0.05, 0.0]
    assert verdict["Lowest u, difference"].tolist() == pytest.approx(rates)
    # The luck of the ten seeds adds up to -0.005, and the loss in S1 and S4@0.3 is 0.05.
    scores = [-0.0005 - loss for loss in (0, 0.05, 0, 0, 0, 0.05, 0, 0)]
    assert verdict["Test BA, difference"].tolist() == pytest.approx(scores)


def test_every_row_repeats_the_verdict_of_its_scenario(complete: Path) -> None:
    verdict = table(complete, "T-exp3-verdict").set_index("Scenario")["Outperforms the baseline"]
    rows = table(complete, "T-exp3")
    assert rows["Outperforms the baseline here"].tolist() == [verdict[s] for s in rows["Scenario"]]


def test_the_sentence_on_s4_names_only_the_levels_where_it_outperforms(complete: Path) -> None:
    assert "outperforms the baseline at 0.1, 0.5." in text(complete, "T-exp3-verdict")


def test_it_can_outperform_nowhere_in_s4(tmp_path: Path) -> None:
    levels = ["S4@0.1", "S4@0.7"]
    data = report_input(tmp_path, SETUP, levels, fates={one: Fate(min_u=0.01) for one in levels})
    write(tmp_path / "exp3", data)
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    assert "outperforms the baseline at none of them." in text(folder, "T-exp3-verdict")


def test_a_row_of_the_comparison(complete: Path) -> None:
    """The difference is the mechanism minus the baseline, and only the settings' two are tested."""
    rows = table(complete, "T-exp3")
    s2 = rows[rows["Scenario"] == "S2"].set_index("Measure")
    assert len(rows) == 8 * len(s2)
    tested = s2[s2["p"].notna()]
    assert len(tested) == 2 and (tested["Tests corrected together"] == 16).all()
    [lowest] = [row for _, row in tested.iterrows() if row["Difference"] > 0]
    assert (lowest["Baseline"], lowest["RBCS-F"]) == (0.05, 0.1)
    assert set(s2[s2["p"].isna()]["Result"]) == {"not tested"}


def test_without_tau_the_tables_say_why(complete: Path) -> None:
    for name in ("T-exp3", "T-exp3-measures"):
        assert "The time to tau is left open: " in text(complete, name)
        assert str(complete) not in text(complete, name)
    assert "Time to tau" not in table(complete, "T-exp3-measures")


def test_only_the_mechanism_has_a_floor(complete: Path) -> None:
    rows = table(complete, "T-exp3-measures")
    shares = rows.groupby("Approach")["Places given by the floor"]
    assert shares.count().to_dict() == {"Baseline": 0, "RBCS-F": 8}


# ------------------------------------------------------------------------------------ parts of it
def test_a_setup_given_by_hand_goes_to_its_own_trial_folder(tmp_path: Path) -> None:
    """Even with every seed, and beside the trial of another method."""
    folders = []
    for mechanism, k in (("f3ast", 5), ("e3cs", 15)):
        setup = AdaptedSetup(mechanism, k, 0.05, BY_HAND)
        data = report_input(tmp_path / mechanism, setup, ["S2"], [0, 1])
        write(tmp_path / "exp3", data)
        folders.append(tmp_path / "exp3/trial" / f"{mechanism}_K{k}_rho0.05")
        assert "TRIAL, NOT A RESULT" in text(folders[-1], "T-exp3")
        assert "exp3.adapted.K" in text(folders[-1], "T-exp3")
    assert all(names(folder / "tables", ".md") == TABLES for folder in folders)
    assert not (tmp_path / "exp3/tables").exists()


def test_two_seeds_decide_nothing(tmp_path: Path) -> None:
    """The smallest p that two pairs can have is 0.5, which is no sign of equal approaches."""
    data = report_input(tmp_path, SETUP, ["S0", "S4@0.1"], [0, 1])
    write(tmp_path / "exp3", data)
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    words = table(folder, "T-exp3-verdict")["Outperforms the baseline"]
    assert words.tolist() == ["cannot decide"] * 2
    assert "cannot be told from these runs" in text(folder, "T-exp3-verdict")


def test_a_missing_run_leaves_the_comparison_open(tmp_path: Path) -> None:
    """Fewer tests would be corrected less, so nothing is tested before every run is there."""
    data = report_input(tmp_path, SETUP, ["S0", "S2"], [0, 1, 2])
    write(tmp_path / "exp3", replace(data, runs=data.runs[:-1]))
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    for name in ("T-exp3", "T-exp3-verdict"):
        assert "S2 lacks a run of the baseline or of the mechanism for seeds [2]" in text(
            folder, name
        )
    assert len(table(folder, "T-exp3-measures")) == 4


def test_a_remark_stands_in_every_title(tmp_path: Path) -> None:
    """The same tables come from the sensitivity runs, and nobody may take one for the other."""
    found = compare_runs(report_input(tmp_path, SETUP, ["S2"], [0, 1]))
    for path in write_tables(tmp_path, found, ["About."], "; sensitivity variant surge13"):
        assert path.read_text().splitlines()[0].endswith("; sensitivity variant surge13")
        assert "surge13" in json.loads(path.with_suffix(".meta.json").read_text())["title"]


def test_every_file_of_a_trial_is_marked(tmp_path: Path) -> None:
    """The figures too: a picture is the first thing that is copied into a document."""
    write(tmp_path / "exp3", report_input(tmp_path, SETUP, ["S2", "S4@0.1"], [0, 1]))
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    metas = [json.loads(path.read_text()) for path in folder.rglob("*.meta.json")]
    assert len(metas) == len(TABLES) + len(FIGURES)
    assert all(meta["trial"] and meta["why_trial"] for meta in metas)
    assert all("TRIAL, NOT A RESULT" in text(folder, name) for name in TABLES)


def test_without_a_measure_of_the_rule_nothing_is_judged(tmp_path: Path) -> None:
    only = "stats.tested={exp3: [min_u]}"
    write(tmp_path / "exp3", report_input(tmp_path, SETUP, ["S2"], [0, 1], only))
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    [reason] = table(folder, "T-exp3-verdict")["Not judged"]
    assert reason == "stats.tested leaves out a measure of the outperform rule"
    assert set(table(folder, "T-exp3")["Outperforms the baseline here"]) == {"not tested"}


def test_without_s4_there_is_no_sweep(tmp_path: Path) -> None:
    """A figure from an earlier report is removed, so it is not taken for one of these runs."""
    old = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1/figures/F-5.png"
    old.parent.mkdir(parents=True)
    old.touch()
    write(tmp_path / "exp3", report_input(tmp_path, SETUP, ["S1"], [0, 1]))
    assert names(old.parent, ".png") == ("F-1", "F-2", "F-3", "F-6")


def test_what_is_tested_comes_from_the_settings(tmp_path: Path) -> None:
    """A third measure is tested when the settings ask for it, and the correction counts it."""
    three = "stats.tested={exp3: [overall_test_ba, min_u, low_tier_mean_ba]}"
    data = report_input(tmp_path, SETUP, ["S2"], [0, 1], three)
    write(tmp_path / "exp3", data)
    rows = table(tmp_path / "exp3/trial/rbcs_f_K10_rho0.1", "T-exp3")
    assert (rows["p"].notna().sum(), rows["Tests corrected together"].max()) == (3, 3)


# ---------------------------------------------------------------------------------- the time to tau
def test_the_time_to_tau_is_compared_when_it_is_there(tmp_path: Path) -> None:
    """tau 0.605: seed 0 ends at 0.60 and never gets there, seed 1 does in the third round of 9."""
    data = report_input(tmp_path, SETUP, ["S0", "S2"], [0, 1])
    leave_tau(data, ba_base=0.605)
    write(tmp_path / "exp3", data)
    folder = tmp_path / "exp3/trial/rbcs_f_K10_rho0.1"
    rows = table(folder, "T-exp3-measures")
    assert rows["Time to tau"].tolist() == [27.0] * 4
    assert rows["Runs that reached tau"].tolist() == ["1 of 2"] * 4
    assert "tau is 0.605, from the baseline's S0 runs" in text(folder, "T-exp3")
    assert len(table(folder, "T-exp3")) == 2 * 5


@pytest.mark.parametrize("mechanism", ["f3ast", "rbcs_f", "e3cs"])
def test_tau_holds_for_every_k(tmp_path: Path, mechanism: str) -> None:
    """Experiment 1 measures it at K = 10, and a report with K = 5 uses the same number."""
    data = report_input(tmp_path, AdaptedSetup(mechanism, 5, 0.05, BY_HAND), ["S2"], [0])
    leave_tau(data)
    times = find_tau_times(data.results, data.runs[0].config, data.runs)
    assert times.tau is not None and times.tau.tau == 0.65


def test_tau_of_other_settings_is_not_used(tmp_path: Path) -> None:
    data = report_input(tmp_path, SETUP, ["S2"], [0])
    leave_tau(report_input(tmp_path / "other", SETUP, ["S2"], [0], "train.lr=0.1"))
    (tmp_path / "other/results").rename(tmp_path / "results")
    times = find_tau_times(data.results, data.runs[0].config, data.runs)
    assert times.tau is None and "settings are not those of these runs" in times.why_open


def test_a_run_without_its_partner_is_asked_for_its_time_too(tmp_path: Path) -> None:
    """A sensitivity variant has such runs: those that only give it a tau of its own."""
    data = report_input(tmp_path, SETUP, ["S2"], [0, 1])
    leave_tau(data)
    found = compare_runs(replace(data, runs=data.runs[:-1]))
    alone = data.runs[1]
    assert alone.seed == 1 and alone not in found.runs
    assert not found.tau.of(alone).reached


def pairs_of(data: ReportInput) -> list[PairedGroup]:
    """Both approaches in every scenario of some made-up runs."""
    scenarios = data.config.exp3.scenarios
    groups = group_runs(data.conditions, data.config.exp.seeds, data.runs)
    labels = [(f"{one}, baseline", f"{one}, rbcs_f") for one in scenarios]
    return pair_groups(scenarios, labels, groups)


def means_of(axes: Axes) -> dict[str, list[float]]:
    """The points of a panel for each approach, which its colour tells."""
    names = {BASELINE: "baseline", ADAPTED: "adapted"}
    lines = [bars.lines[0] for bars in axes.containers if isinstance(bars, ErrorbarContainer)]
    return {
        names[str(line.get_color())]: [float(value) for value in np.asarray(line.get_ydata())]
        for line in lines
    }


def times_figure(data: ReportInput) -> tuple[Axes, Axes]:
    """The two panels of F-6 for some runs."""
    times = find_tau_times(data.results, data.runs[0].config, data.runs)
    to_tau, duration = draw_times(pairs_of(data), times, "t_interval_95").axes
    return to_tau, duration


def test_the_empty_panel_says_what_it_waits_for(tmp_path: Path) -> None:
    fast = {"S2": Fate(changed={"mean_round_duration": 5.0})}
    data = report_input(tmp_path, SETUP, ["S1", "S2"], [0, 1], fates=fast)
    to_tau, duration = times_figure(data)
    assert "Left open" in to_tau.texts[0].get_text()
    assert means_of(duration) == {"baseline": [9.0, 9.0], "adapted": [9.0, 5.0]}


@pytest.mark.parametrize(
    ("base", "better", "below"),
    [(0.605, 0.0, "S2\n1 | 1 of 2"), (0.605, 0.05, "S2\n1 | 2 of 2"), (0.5, 0.0, "S2")],
)
def test_the_figure_says_how_many_runs_reached_tau(
    tmp_path: Path, base: float, better: float, below: str
) -> None:
    """Only when some did not: a mean of the fast ones alone would look too good."""
    data = report_input(tmp_path, SETUP, ["S2"], [0, 1], fates={"S2": Fate(ba=better)})
    leave_tau(data, ba_base=base)
    to_tau, _ = times_figure(data)
    assert [label.get_text() for label in to_tau.get_xticklabels()] == [below]


def test_the_sweep_shows_each_measure_of_each_approach(tmp_path: Path) -> None:
    """Every panel has other numbers, and the levels go from rarely to often online."""
    changed = {
        level: {
            "tier_mean_u": {"high": 0.3, "medium": 0.2, "low": low_u},
            "tier_mean_ba": {"high": 0.5, "medium": 0.6, "low": low_ba},
        }
        for level, low_u, low_ba in (("S4@0.7", 0.4, 0.7), ("S4@0.1", 0.2, 0.8))
    }
    fates = {level: Fate(0.1, 0.05, more) for level, more in changed.items()}
    fates["S4@0.7"] = Fate(0.12, 0.1, changed["S4@0.7"])
    data = report_input(tmp_path, SETUP, ["S4@0.7", "S0", "S4@0.1"], [0, 1], fates=fates)
    figure = draw_sweep(pairs_of(data), 0.10, "t_interval_95")
    assert figure is not None
    [legend] = figure.legends
    colours = [str(line.get_color()) for line in legend.get_lines()[:2]]
    named = [entry.get_text().split(",")[0] for entry in legend.get_texts()[:2]]
    assert dict(zip(named, colours, strict=True)) == {"Baseline": BASELINE, "RBCS-F": ADAPTED}
    rate, low_rate, score, low_score = [means_of(axes) for axes in figure.axes]
    assert rate == {"baseline": [0.05, 0.05], "adapted": [0.1, 0.12]}
    assert low_rate == {"baseline": [0.05, 0.05], "adapted": [0.2, 0.4]}
    # The baseline's two seeds score 0.60 and 0.61, and luck takes 0.0005 from the mechanism.
    assert score["baseline"] == pytest.approx([0.605, 0.605])
    assert score["adapted"] == pytest.approx([0.6545, 0.7045])
    assert low_score == {"baseline": [1.0, 1.0], "adapted": [0.8, 0.7]}


# ------------------------------------------------------------------------------- the whole command
def test_one_command_from_the_plan_to_the_report(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The baseline comes from Experiment 1, and the report can be made again on its own."""
    root = copy_dataset(small_dataset, tmp_path / "project")
    quick = ["timing.median_bandwidth=79.1", "exp.seeds=[0, 1]", "exp3.scenarios=[S2, 'S4@0.1']"]
    given = [
        f"exp3.adapted.{part}={value}"
        for part, value in zip(BY_HAND, ("e3cs", 10, 0.1), strict=True)
    ]
    settings = small_overrides(small_dataset, *quick)
    play("exp1", root, settings)
    conclusion, _ = play("exp3", root, [*settings, *given])
    folder = root / "results/exp3/trial/e3cs_K10_rho0.1"
    assert {path.parent for path in conclusion.files} == {folder / "tables", folder / "figures"}
    assert conclusion.lines == ["8 runs are finished, 4 of them from Experiment 1"]
    before = {path.name: path.read_bytes() for path in folder.glob("tables/*.csv")}
    meta = json.loads((folder / "tables/T-exp3.meta.json").read_text())
    assert len(meta["runs"]) == 8

    monkeypatch.chdir(root)
    options = [part for one in [*settings, *given] for part in ("--set", one)]
    result = CliRunner().invoke(app, ["results", "report", "-e", "exp3", *options])
    assert result.exit_code == 0, result.output
    assert {path.name: path.read_bytes() for path in folder.glob("tables/*.csv")} == before


def test_the_report_without_a_choice_says_how_to_go_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["results", "report", "-e", "exp3"])
    assert result.exit_code not in (0, 1) and "exp3.adapted.K" in result.output
