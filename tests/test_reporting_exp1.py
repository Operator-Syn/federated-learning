"""T-exp1, T-exp1-tiers, T-exp1-paired and F-1 to F-3, from made-up and from real short runs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.collections import PathCollection
from matplotlib.colors import to_hex
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.engine.native import NativeEngine
from ambagai.logging.finished_run import FinishedRunError
from ambagai.logging.run_folder import run_folder_path
from ambagai.reporting.catalog import ReportInput
from ambagai.reporting.curve_figure import draw_curves, mean_curve
from ambagai.reporting.exp1 import write
from ambagai.reporting.exp1_tables import check_fields, scenario_rows, tier_rows
from ambagai.reporting.figures import scenario_panels, thesis_style, write_figure
from ambagai.reporting.interval_cells import PValue, cell_text, for_csv, for_reader
from ambagai.reporting.looks import BASELINE, REFERENCE, TIER_LOOKS
from ambagai.reporting.participation_figure import draw_participation
from ambagai.reporting.run_groups import GroupError, RunGroup
from ambagai.reporting.station_means import common_tiers
from ambagai.reporting.station_score_figure import draw_station_scores
from ambagai.reporting.trial import reasons_for_trial
from ambagai.stats.ci import MeanInterval, mean_interval
from tests.made_up_results import PROVENANCE, config_of, made_up_run
from tests.small_dataset import data_overrides

T_INTERVAL = "t_interval_95"


def group(label: str, n: int = 3, **changed: object) -> RunGroup:
    """The runs of one scenario with seeds 0 to n - 1."""
    return RunGroup(label, [made_up_run(label, seed, **changed) for seed in range(n)], [])


# ---------------------------------------------------------------------------------- the tables
def test_a_row_of_t_exp1() -> None:
    """Test scores 0.6, 0.7 and 0.8 average to 0.7; a round of 9 is 75% of the deadline 12."""
    [row] = scenario_rows([group("S2")], 0.10, T_INTERVAL)
    text = {name: cell_text(cell) for name, cell in row.items()}
    assert (text["Scenario"], text["Runs"], text["Test BA"]) == ("S2", "3", "0.700 ± 0.248")
    assert text["Round duration / D"] == "0.750 ± 0.000"
    assert text["Stations with u below 0.10"] == "1.000 ± 0.000"
    means = [text[f"Mean u, {tier}"] for tier in ("high", "medium", "low")]
    assert means == ["0.300 ± 0.000", "0.200 ± 0.000", "0.050 ± 0.000"]
    scores = [text[f"Station BA, {tier}"] for tier in ("high", "medium", "low")]
    assert scores == ["0.500 ± 0.000", "0.600 ± 0.000", "1.000 ± 0.000"]
    assert text["Station BA, high minus low"] == "-0.500 ± 0.000"
    assert "Stations with d(s) > D" in text


def test_the_rows_of_the_tiers() -> None:
    """The low tier leads, and beside it stands that both of its stations lack a level."""
    high, medium, low = for_reader(tier_rows([group("S2")], T_INTERVAL)).to_dict("records")
    assert (high["Stations"], medium["Stations"], low["Stations"]) == ("1", "1", "2")
    assert (low["Station BA"], low["Stations that lack a level"]) == ("1.000 ± 0.000", "2")
    assert low["Recall, below usual"] == "n/a" and low["Recall, surge"] == "1.000 ± 0.000"


def test_the_csv_has_every_digit_and_both_ends() -> None:
    """One column for a reader is three for a calculation."""
    rows = scenario_rows([group("S2")], 0.10, T_INTERVAL)
    [found] = for_csv(rows).to_dict("records")
    wanted = mean_interval([0.6, 0.7, 0.8])
    assert found["Test BA"] == pytest.approx(wanted.mean)
    assert found["Test BA (95% low)"] == pytest.approx(wanted.low)
    assert found["Test BA (95% high)"] == pytest.approx(wanted.high)


def test_how_a_mean_is_written() -> None:
    """A single seed has no interval, a long time no decimals, and no p value reads 0.000."""
    assert cell_text(mean_interval([0.7])) == "0.700"
    assert cell_text(mean_interval([123862.7])) == "123,863"
    assert cell_text(mean_interval([90000.0, 90100.0])) == "90,050 ± 635"
    # A difference in time around 0 can be small and its interval long: both are whole then.
    assert cell_text(mean_interval([-1000.0, 900.0])) == "-50 ± 12,071"
    # A bootstrap interval is not even around its mean, so one half would be wrong.
    assert [cell_text(PValue(p)) for p in (0.00195, 0.0004)] == ["0.002", "< 0.001"]
    assert cell_text(MeanInterval(0.7, 0.65, 0.73, 10)) == "0.700 (0.650 to 0.730)"


def test_a_run_from_an_older_version_stops_the_report() -> None:
    """It has no value for a new field, and an average over the others would hide that."""
    old = group("S2")
    old.runs[1].summary["min_u"] = None
    with pytest.raises(FinishedRunError, match=r"min_u in baseline_fedavg_S2_\w+/seed_1"):
        check_fields([group("S0"), old])


# --------------------------------------------------------------------------------- the figures
def bars_of(axes: Axes) -> list[Rectangle]:
    """The bars of a panel, from left to right."""
    return [patch for patch in axes.patches if isinstance(patch, Rectangle)]


def heights(line: Line2D) -> list[float]:
    """The heights of a drawn line."""
    return np.asarray(line.get_ydata()).tolist()


def points_of(axes: Axes) -> list[PathCollection]:
    """The groups of points in a panel."""
    return [item for item in axes.collections if isinstance(item, PathCollection)]


def places_of(points: PathCollection) -> list[tuple[float, float]]:
    """Where the points of a group are, as (x, y)."""
    return [(float(x), float(y)) for x, y in np.asarray(points.get_offsets())]


def test_the_curve_leaves_out_rounds_that_were_not_scored() -> None:
    """Round 2 has no score; round 3 averages 0.6, 0.7 and 0.8."""
    curve = mean_curve(group("S2").runs, T_INTERVAL)
    assert curve["round"].tolist() == [1, 3]
    assert curve["mean"].tolist() == pytest.approx([0.4, 0.7])
    assert curve["high"].iloc[1] == pytest.approx(0.7 + 4.302653 * 0.1 / 3**0.5)
    assert np.isnan(mean_curve(group("S2", 1).runs, T_INTERVAL)["low"]).all()


def test_curves_are_compared_with_s0() -> None:
    """S2 has a second line, S0 does not; without S0 there is nothing to compare with."""
    [s0, s2] = draw_curves([group("S0"), group("S2")], T_INTERVAL).axes
    assert (len(s0.lines), len(s2.lines)) == (1, 2)
    # The line drawn last lies on top. It is the dashed one, or it would be hidden by the other.
    own, undisturbed = s2.lines
    assert (own.get_color(), undisturbed.get_color()) == (BASELINE, REFERENCE)
    assert own.get_zorder() <= undisturbed.get_zorder() and undisturbed.is_dashed()
    [alone] = draw_curves([group("S2", 1)], T_INTERVAL).axes
    assert len(alone.lines) == 1


def test_the_second_line_is_s0_and_not_the_scenario_itself() -> None:
    """S0 ends at 0.9 and S2 at 0.7, so a curve that is drawn twice shows."""
    s0 = group("S0", overall_test_ba=0.9)
    _, panel = draw_curves([s0, group("S2")], T_INTERVAL).axes
    own, undisturbed = panel.lines
    assert heights(own) == pytest.approx([0.4, 0.7])
    assert heights(undisturbed) == pytest.approx([0.4, 0.9])


def test_the_curve_to_compare_with_has_a_colour_of_its_own() -> None:
    """Neither the grey of the baseline nor the colour of a tier."""
    assert REFERENCE not in {BASELINE, *(look.colour for look in TIER_LOOKS.values())}


def test_participation_is_sorted_and_coloured_by_tier() -> None:
    """The bars fall from 0.3 to 0 and carry the colours high, medium, low, low."""
    [axes] = draw_participation([group("S2")], 0.10).axes
    bars = bars_of(axes)
    assert [bar.get_height() for bar in bars] == pytest.approx([0.3, 0.2, 0.1, 0.0])
    wanted = [TIER_LOOKS[tier].colour for tier in ("high", "medium", "low", "low")]
    assert [to_hex(bar.get_facecolor()) for bar in bars] == wanted
    assert heights(axes.lines[0]) == [0.10, 0.10]


def mixed_group() -> RunGroup:
    """Two seeds whose stations are in no order: neither their tiers nor their values are sorted.

    The means over the two seeds are 0.1, 0.4, 0.2 and 0.3 for ``u``, and 0.9, 0.4, 0.6 and 0.5 for
    the test score. The first seed alone has another order.
    """
    first = made_up_run("S2", 0, u=[0.2, 0.3, 0.0, 0.6], station_test_ba=[0.8, 0.5, 0.4, 0.7])
    second = made_up_run("S2", 1, u=[0.0, 0.5, 0.4, 0.0], station_test_ba=[1.0, 0.3, 0.8, 0.3])
    for run in (first, second):
        run.__dict__["tiers"] = ["low", "high", "low", "medium"]
    return RunGroup("S2", [first, second], [])


def test_a_bar_keeps_the_tier_of_its_station_and_the_mean_of_its_seeds() -> None:
    """After sorting, the bars belong to the stations 1, 3, 2 and 0: high, medium, low, low."""
    [axes] = draw_participation([mixed_group()], 0.10).axes
    bars = bars_of(axes)
    assert [bar.get_height() for bar in bars] == pytest.approx([0.4, 0.3, 0.2, 0.1])
    wanted = [TIER_LOOKS[tier].colour for tier in ("high", "medium", "low", "low")]
    assert [to_hex(bar.get_facecolor()) for bar in bars] == wanted


def test_a_point_stands_where_its_score_is_and_not_its_station() -> None:
    """The low tier has stations 0 (0.9) and 2 (0.6); from left to right the scores rise."""
    [axes] = draw_station_scores([mixed_group()]).axes
    places = sorted(place for item in points_of(axes) for place in places_of(item))
    # Tiers from left to right: high, medium, low.
    assert [score for _, score in places] == pytest.approx([0.4, 0.5, 0.6, 0.9])
    assert [round(place) for place, _ in places] == [0, 1, 2, 2]


def test_station_scores_show_who_lacks_a_level() -> None:
    """Station 2 is hollow; station 3 has no test month, so it has no score and no point."""
    [axes] = draw_station_scores([group("S2")]).axes
    shown = sorted(y for item in points_of(axes) for _, y in places_of(item))
    assert shown == pytest.approx([0.5, 0.6, 1.0])
    [hollow] = [i for i in points_of(axes) if not np.size(i.get_facecolor()) and places_of(i)]
    assert [y for _, y in places_of(hollow)] == [1.0]


def test_tiers_that_change_with_the_seed_have_no_station_figure() -> None:
    """The sensitivity run with random tiers: a station has no colour of its own."""
    runs = group("S2").runs
    runs[1].__dict__["tiers"] = ["low", "medium", "low", "high"]
    with pytest.raises(GroupError, match="change their tier"):
        common_tiers(runs)


def test_every_column_of_panels_has_its_numbers() -> None:
    """Five scenarios leave three places empty in the second row."""
    _, panels = scenario_panels(["S0", "S1", "S2", "S3", "S4@0.1"], "Round", "Score")
    assert [axes.get_xlabel() for axes in panels] == ["", "Round", "Round", "Round", "Round"]


def test_the_style_has_the_colours_of_the_tiers() -> None:
    """One order of colours in the style file and in the code, and 300 dpi in a serif font."""
    from matplotlib import rcParams

    with thesis_style():
        colours = rcParams["axes.prop_cycle"].by_key()["color"]
        assert [f"#{colour.lstrip('#')}" for colour in colours] == [
            look.colour for look in TIER_LOOKS.values()
        ]
        assert (rcParams["savefig.dpi"], rcParams["font.family"]) == (300, ["serif"])


def test_a_figure_is_the_same_twice_and_marked_as_a_trial(tmp_path: Path) -> None:
    """The files hold no time and no version; the mark is in the picture and in the meta file."""
    runs = group("S2").runs

    def draw(folder: Path, why: list[str]) -> list[bytes]:
        with thesis_style():
            figure = draw_participation([group("S2")], 0.10)
            path = write_figure(folder, "F-2", figure, "Title", runs, why)
        assert bool(figure.get_suptitle()) == bool(why)
        assert json.loads((folder / "F-2.meta.json").read_text())["trial"] == bool(why)
        return [path.read_bytes(), path.with_suffix(".pdf").read_bytes()]

    first, second = draw(tmp_path / "a", []), draw(tmp_path / "b", [])
    assert first == second and first != draw(tmp_path / "c", ["only 3 seeds"])
    assert first[0].startswith(b"\x89PNG") and first[1].startswith(b"%PDF")


# ----------------------------------------------------------------- each scenario against S0
def report_of(folder: Path, groups: dict[str, list[float]], *settings: str) -> tuple[Path, str]:
    """Write the report of these test scores per scenario; return T-exp1-paired's CSV and text."""
    seeds = f"exp.seeds={list(range(max(map(len, groups.values()))))}"
    own = config_of("S0")
    config = load_config("exp1", overrides=[f"exp3.scenarios={json.dumps([*groups])}", seeds,
                                            *settings])  # fmt: skip
    conditions = {label: config_of(label, *settings) for label in groups}
    runs = [
        made_up_run(label, seed, *settings, overall_test_ba=score, min_u=0.1 + score / 10)
        for label, scores in groups.items()
        for seed, score in enumerate(scores)
    ]
    write(folder, ReportInput(own, config, conditions, runs))
    [table] = folder.rglob("T-exp1-paired.csv")
    return table, table.with_suffix(".md").read_text("utf-8")


HIGH = [0.70 + 0.01 * seed for seed in range(10)]


def test_each_scenario_is_compared_with_s0(tmp_path: Path) -> None:
    """S2 is lower under every seed, S3 now higher and now lower. Two scenarios with three measures
    are 6 tests: 6 x 2 / 1024 = 0.0117."""
    lower = [score - 0.05 - 0.001 * seed for seed, score in enumerate(HIGH)]
    mixed = [score + 0.01 * (-1) ** seed for seed, score in enumerate(HIGH)]
    table, text = report_of(tmp_path, {"S0": HIGH, "S2": lower, "S3": mixed})
    found = {
        (row["Scenario"], row["Measure"]): row for row in pd.read_csv(table).to_dict("records")
    }
    s2, s3 = found["S2", "Test BA"], found["S3", "Test BA"]
    assert list(dict.fromkeys(scenario for scenario, _ in found)) == ["S2", "S3"]
    assert (s2["Result"], s2["p"], s2["Corrected p"]) == ("lower", 2 / 1024, 6 * 2 / 1024)
    assert s2["Difference"] == pytest.approx(-0.0545)
    assert s3["Result"] == "no significant difference" and s3["p"] > 0.5
    assert {(row["Tests corrected together"], row["Pairs"]) for row in found.values()} == {(6, 10)}
    assert "the scenario minus S0" in text
    # The tier scores are the same everywhere, so nothing is found there and nothing stops.
    same = found["S2", "Station BA, low"]
    assert (same["p"], same["Equal pairs"], s2["Equal pairs"]) == (1.0, 10, 0)
    assert same["Result"] == "no significant difference"
    assert "An equal pair has the same value on both sides" in text


def test_a_correction_for_each_measure_makes_a_trial(tmp_path: Path) -> None:
    """Ch3 3.5.5 corrects within each experiment, so a table that does not is marked."""
    _, text = report_of(tmp_path, {"S0": HIGH, "S2": HIGH}, "stats.holm_family=per_metric")
    assert "TRIAL, NOT A RESULT" in text and "stats.holm_family is per_metric" in text


def test_the_same_setting_in_the_base_file_makes_a_trial_too() -> None:
    """Then it is the experiment's own setting, and still not the one of Ch3."""
    edited = config_of("S0", "stats.holm_family=per_metric", "timing.median_bandwidth=87.2")
    [reason] = reasons_for_trial(edited, edited, [], [])
    assert "departs from Ch3 3.5.5" in reason
    ours = config_of("S0", "timing.median_bandwidth=87.2")
    assert reasons_for_trial(ours, ours, [], []) == []


def test_an_unfinished_experiment_is_not_compared(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Fewer tests would be corrected less. The file says what is missing in the table's place."""
    table, text = report_of(tmp_path, {"S0": HIGH, "S2": HIGH[:7]})
    assert "waits for runs" in text and "S2 lacks the runs of seeds [7, 8, 9]" in text
    assert "Corrected p" not in table.read_text("utf-8")
    assert "no comparison with S0" in caplog.text


@pytest.mark.parametrize(
    ("groups", "settings", "reason"),
    [
        ({"S2": HIGH, "S3": HIGH}, (), "the comparison needs S0"),
        ({"S0": HIGH}, (), "at least one other scenario"),
        ({"S0": HIGH, "S2": HIGH}, ("stats.tested.exp1=[]",), "names no measure for exp1"),
    ],
)
def test_a_report_without_a_comparison_says_why(
    tmp_path: Path, groups: dict[str, list[float]], settings: tuple[str, ...], reason: str
) -> None:
    assert reason in report_of(tmp_path, groups, *settings)[1]


def test_two_seeds_cannot_show_anything(tmp_path: Path) -> None:
    """A trial: the smallest p of two pairs is 0.5."""
    table, text = report_of(tmp_path, {"S0": HIGH[:2], "S2": HIGH[2:4]})
    assert set(pd.read_csv(table)["Result"]) == {"cannot decide"}
    assert "3 of the tests cannot decide" in text and "| no significant difference" not in text


def test_every_table_warns_when_the_runs_have_other_sources(tmp_path: Path) -> None:
    """A run of another processor may stand in the table, but its reader has to know."""
    config, runs = config_of("S0"), group("S0", 2).runs
    made_with = "All runs were made with the `flower` engine."

    def texts(folder: Path) -> list[str]:
        write(folder, ReportInput(config, config, {"S0": config}, runs))
        return [path.read_text("utf-8") for path in sorted(folder.rglob("T-*.md"))]

    same = texts(tmp_path / "same")
    assert len(same) == 3 and all(made_with in text and "Warning" not in text for text in same)
    other = {"processor": "Q", "torch": {"instructions": "AVX2"}}
    runs[1].__dict__["provenance"] = PROVENANCE | {"arithmetic": other}
    mixed = texts(tmp_path / "mixed")
    assert all("**Warning:** these runs come from 2 kinds of processor" in text for text in mixed)


# --------------------------------------------------------------------------- the whole command
SETTINGS = (
    "engine.name=native",
    "fl.T=4",
    'exp3.scenarios=["S0", "S4@0.3"]',
    "exp.seeds=[0, 1]",
    "model.mlp.hidden=[8, 4]",
)


def report(*settings: str) -> tuple[int, str]:
    """Use ``ambagai results report`` for Experiment 1."""
    options = [part for setting in settings for part in ("--set", setting)]
    result = CliRunner().invoke(app, ["results", "report", "-e", "exp1", *options])
    return result.exit_code, result.output


def test_the_command_from_runs_to_files(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three real runs of four: everything is written, marked, and says which run is missing."""
    monkeypatch.chdir(tmp_path)
    settings = (*data_overrides(small_dataset), *SETTINGS)
    status, output = report(*settings)
    assert status == 3 and "no finished runs yet" in output
    for label, seed in (("S0", 0), ("S0", 1), ("S4@0.3", 0)):
        config = config_of(label, *settings)
        NativeEngine(small_dataset).run(
            config, seed, run_folder_path(tmp_path / "runs", "exp1", config, seed)
        )
    status, output = report(*settings)
    assert status == 0, output
    folder = tmp_path / "results/exp1/trial"
    tables, figures = folder / "tables", folder / "figures"
    kinds = {"csv", "md", "meta.json"}
    assert {p.name for p in tables.iterdir()} == {
        f"{name}.{kind}" for name in ("T-exp1", "T-exp1-tiers", "T-exp1-paired") for kind in kinds
    }
    assert {p.name for p in figures.iterdir()} == {
        f"F-{n}.{kind}" for n in (1, 2, 3) for kind in ("png", "pdf", "meta.json")
    }
    text = (tables / "T-exp1.md").read_text(encoding="utf-8")
    assert "TRIAL, NOT A RESULT" in text and "- S4@0.3 has 1 of 2 runs" in text
    assert "with the `native` engine" in text
    meta = json.loads((tables / "T-exp1.meta.json").read_text())
    assert [run["engine"] for run in meta["runs"]] == ["native"] * 3
    table = pd.read_csv(tables / "T-exp1.csv")
    assert table["Scenario"].tolist() == ["S0", "S4@0.3"] and table["Runs"].tolist() == [2, 1]
    assert (table["status"] == "trial").all()
    assert "BHS" not in "".join(p.read_text("utf-8") for p in folder.rglob("*.m*"))
    [log] = [p for p in (tmp_path / "results/exp1/logs").iterdir() if "wrote F-3" in
             (p / "log.txt").read_text(encoding="utf-8")]  # fmt: skip
    assert "wrote T-exp1-tiers" in (log / "log.txt").read_text(encoding="utf-8")


def test_an_experiment_without_a_report_is_named() -> None:
    """Exit status 2, as for every wrong option."""
    result = CliRunner().invoke(app, ["results", "report", "-e", "pilot"])
    assert result.exit_code == 2 and "valid options: exp1, exp2, exp3" in result.output


def test_the_scenarios_are_the_eight_of_the_experiment() -> None:
    """S0 to S3 and four levels of S4, all with the baseline."""
    config = load_config("exp1")
    configs = [config_of(label) for label in config.exp3.scenarios]
    assert len({one.config_hash() for one in configs}) == 8
    assert {one.selection.mechanism for one in configs} == {"baseline_fedavg"}
