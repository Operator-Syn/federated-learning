"""T-exp2, T-exp2-best and F-4, from made-up runs of the whole grid and from real short ones."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from typer.testing import CliRunner

from ambagai.cli import app
from ambagai.config.loader import load_config
from ambagai.experiments.exp2.grid import Cell, planned_cells
from ambagai.experiments.planner import as_overrides
from ambagai.experiments.runner import run_experiment
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting import exp2
from ambagai.reporting.catalog import ReportInput
from ambagai.reporting.exp2 import conditions_past_the_edge, read_grid, write
from ambagai.reporting.exp2_tables import BEST, CHOSEN, best_rows, grid_rows
from ambagai.reporting.grid_figure import GridPoint, draw_grids
from ambagai.reporting.interval_cells import cell_text
from ambagai.reporting.origin import TRIAL_MARK
from ambagai.reporting.run_groups import GroupError, group_runs
from tests.made_up_results import PROVENANCE, TIERS, MadeUpRun, summary_of
from tests.small_plans import copy_dataset, small_overrides

T_INTERVAL = "t_interval_95"
SEEDS = (0, 1)
# Two seeds only, so that the grid is quick to make up. Everything else is the experiment's own.
CONFIG = load_config("exp2", overrides=["exp.seeds=[0, 1]"])
WINNER = Cell("rbcs_f", 10, 0.10)


class GridRun(MadeUpRun):
    """A made-up run that also says who was online and who was selected.

    Station 0 is always selected. Stations 1 and 2 are online in every round and never selected, so
    with a floor they are behind from the first round on.
    """

    def rounds(self, columns: object = None) -> pd.DataFrame:
        """Three rounds."""
        n = self.summary["T"]
        lists = {"available_all": [np.array([0, 1, 2])] * n, "selected": [np.array([0])] * n}
        return pd.DataFrame({"round": range(1, n + 1), **lists})


def grid_run(cell: Cell, seed: int, val_ba: float = 0.70, **changed: object) -> FinishedRun:
    """A finished run of one configuration; every floor of 0.10 and more is feasible."""
    config = load_config("exp2", overrides=["exp.seeds=[0, 1]", *as_overrides(cell.settings)])
    lowest = max(cell.rho, 0.02)
    summary = summary_of(config, seed) | {
        "overall_val_ba_final": val_ba + 0.01 * seed,
        "min_u": lowest,
        "u": [0.9, 0.5, 0.5, lowest],
        "floor_violations": 0 if cell.rho else None,
        "floor_slot_share": 0.25 if cell.rho else None,
    }
    run = GridRun(Path("nowhere"), summary | changed)
    run.__dict__.update(config=config, tiers=TIERS, provenance=PROVENANCE)
    return run


def grid_of(
    scores: Mapping[Cell, float], cells: list[Cell] | None = None, **changed: object
) -> ReportInput:
    """The runs of some configurations, by default of the whole grid.

    Args:
        scores: the validation score of the configurations that do not have 0.70.
        cells: the configurations with runs.
        changed: summary fields with another value in every run.
    """
    planned = planned_cells(CONFIG.exp2)
    cells = planned if cells is None else cells
    configs = {
        cell.label: load_config(
            "exp2", overrides=["exp.seeds=[0, 1]", *as_overrides(cell.settings)]
        )
        for cell in dict.fromkeys([*planned, *cells])
    }
    runs = [grid_run(c, seed, scores.get(c, 0.70), **changed) for c in cells for seed in SEEDS]
    return ReportInput(CONFIG, CONFIG, configs, runs)


@pytest.fixture(scope="module")
def finished() -> ReportInput:
    """The whole grid, won by RBCS-F in its middle, where nothing has to be added."""
    return grid_of({WINNER: 0.74, Cell("f3ast", 15, 0.20): 0.72, Cell("e3cs", 10, 0.0): 0.90})


def rows_of(data: ReportInput) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Both tables as a reader sees them."""
    results = read_grid(data, group_runs(data.conditions, data.config.exp.seeds, data.runs))
    return tuple(
        [{name: cell_text(cell) for name, cell in row.items()} for row in rows]
        for rows in (grid_rows(results, T_INTERVAL), best_rows(results, T_INTERVAL))
    )  # type: ignore[return-value]


# ---------------------------------------------------------------------------------- the tables
def test_t_exp2_has_39_rows_and_names_one_winner(finished: ReportInput) -> None:
    """13 rows for each mechanism. E3CS without a floor has the best score and is not feasible."""
    rows, _ = rows_of(finished)
    assert [row["Mechanism"] for row in rows] == ["F3AST"] * 13 + ["RBCS-F"] * 13 + ["E3CS"] * 13
    [winner] = [row for row in rows if row["Choice"] == CHOSEN]
    assert (winner["Mechanism"], winner["K"], winner["Floor"]) == ("RBCS-F", "10", "0.10")
    assert winner["Validation BA"].startswith("0.745 ± ") and winner["Lowest u"] == "0.100"
    others = {(row["Mechanism"], row["K"], row["Floor"]) for row in rows if row["Choice"] == BEST}
    # Among equal scores the higher lowest rate wins, then the smaller K.
    assert others == {("F3AST", "15", "0.20"), ("E3CS", "10", "0.20")}
    [highest] = [row for row in rows if row["Validation BA"].startswith("0.905")]
    assert (highest["Mechanism"], highest["Feasible"], highest["Choice"]) == ("E3CS", "no", "")


def test_the_lowest_rate_is_the_worst_seed_and_not_the_mean() -> None:
    """0.02 and 0.30 in two seeds: the mean would hide a station that was hardly reached."""
    data = grid_of({}, cells=[WINNER])
    first, second = data.runs
    for run, lowest in ((first, 0.02), (second, 0.30)):
        run.summary.update(min_u=lowest, u=[0.9, 0.5, 0.5, lowest])
    [row], _ = rows_of(data)
    assert (row["Lowest u"], row["Feasible"]) == ("0.020", "no")


def test_what_the_floor_did_stands_in_the_row(finished: ReportInput) -> None:
    """A quarter of the places, and in all three rounds someone waited; nothing without a floor."""
    rows, _ = rows_of(finished)
    by_floor = {row["Floor"]: row for row in rows if row["K"] == "10"}
    share, waits = "Places filled by the floor", "Rounds in which one behind the floor waited"
    assert (by_floor["0.10"][share], by_floor["0.10"][waits]) == ("0.250 ± 0.000", "3.000 ± 0.000")
    assert (by_floor["0.00"][share], by_floor["0.00"][waits]) == ("n/a", "n/a")


def test_no_table_shows_a_test_score(finished: ReportInput) -> None:
    """The configurations are compared without it (Ch3 3.5)."""
    for rows in rows_of(finished):
        assert not [name for name in rows[0] if "test" in name.lower()]


def test_the_best_of_each_mechanism_stand_beside_the_winner(finished: ReportInput) -> None:
    """The difference is taken seed by seed, so equal steps between the seeds leave no spread."""
    _, best = rows_of(finished)
    assert [row["Mechanism"] for row in best] == ["RBCS-F", "F3AST", "E3CS"]
    differences = [row["Chosen minus this one"] for row in best]
    assert differences == ["n/a", "0.020 ± 0.000", "0.040 ± 0.000"]


# ------------------------------------------------------------------------ before and after the grid
def test_an_unfinished_grid_has_no_winner_and_is_a_trial(tmp_path: Path) -> None:
    """The table holds what is there; feasible means the first target of 0.10."""
    data = grid_of({}, cells=[WINNER, Cell("f3ast", 10, 0.05)])
    rows, best = rows_of(data)
    assert len(rows) == 2 and not best and {row["Choice"] for row in rows} == {""}
    assert [row["Feasible"] for row in rows] == ["no", "yes"]
    files = write(tmp_path, data)
    assert [path.name for path in files] == ["T-exp2.md", "F-4.png"]
    text = files[0].read_text("utf-8")
    assert files[0].is_relative_to(tmp_path / "trial")
    assert "TRIAL, NOT A RESULT" in text and "No configuration is chosen here" in text
    assert "- E3CS, K 15, floor 0.20 has 0 of 2 runs" in text


def test_a_winner_on_the_edge_asks_for_the_next_step() -> None:
    """RBCS-F with K = 15 goes on at 20; other mechanisms do not, nor does an unfinished grid."""
    edge = Cell("rbcs_f", 15, 0.10)
    data = grid_of({edge: 0.74})
    added = conditions_past_the_edge(data.config, data.conditions, data.runs)
    assert added and all(
        (s["selection.mechanism"], s["fl.K"]) == ("rbcs_f", 20) for s in added.values()
    )
    assert conditions_past_the_edge(data.config, data.conditions, data.runs[1:]) == {}
    # While those are not there, no winner is named; with them, the choice includes them.
    waiting = read_grid(data, group_runs(data.conditions, SEEDS, data.runs))
    assert waiting.state is None
    new = [Cell("rbcs_f", 20, rho) for rho in CONFIG.exp2.rho_grid]
    better = Cell("rbcs_f", 20, 0.15)
    full = grid_of({edge: 0.74, better: 0.75}, cells=[*planned_cells(CONFIG.exp2), *new])
    assert conditions_past_the_edge(full.config, full.conditions, full.runs) == {}
    rows, _ = rows_of(full)
    assert len(rows) == 44
    assert [(row["K"], row["Floor"]) for row in rows if row["Choice"] == CHOSEN] == [("20", "0.15")]


def test_a_lowered_target_is_said(tmp_path: Path) -> None:
    """Nobody reaches 0.10, and a lowest rate of 0.06 is enough for 0.05."""
    [table, best, _] = write(tmp_path, grid_of({WINNER: 0.74}, min_u=0.06))
    text = table.read_text("utf-8")
    assert "below 0.05 in any seed" in text and "No configuration reached 0.10" in text
    assert "Chosen for Experiment 3: RBCS-F, K 10, floor 0.10." in text and best.exists()


def test_a_report_without_a_winner_leaves_no_earlier_one(
    finished: ReportInput, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A run went missing after the first report, so nothing in the folder may name a winner."""
    unfinished = replace(finished, runs=finished.runs[1:])
    # The same folder in both reports, although only the second one is a trial.
    first = write(tmp_path / "trial", finished)
    assert "T-exp2-best.md" in [path.name for path in first]
    with caplog.at_level("INFO"):
        write(tmp_path, unfinished)
    left = {path.name for path in (tmp_path / "trial/tables").iterdir()}
    assert left == {"T-exp2.csv", "T-exp2.md", "T-exp2.meta.json"}
    assert "removed T-exp2-best of an earlier report: this report has no winner" in caplog.text
    # With nothing left to remove, the log says nothing.
    caplog.clear()
    write(tmp_path, unfinished)
    assert "removed" not in caplog.text


@pytest.mark.parametrize("is_trial", [True, False])
def test_the_heat_maps_of_a_trial_carry_its_mark(
    finished: ReportInput, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_trial: bool
) -> None:
    """In the picture and beside it, so that a copied picture keeps it. A result has none."""
    drawn: list[Figure] = []

    def keep(points: list[GridPoint], target: float) -> Figure:
        drawn.append(draw_grids(points, target))
        return drawn[-1]

    monkeypatch.setattr(exp2, "draw_grids", keep)
    data = replace(finished, runs=finished.runs[1:]) if is_trial else finished
    *_, picture = write(tmp_path, data)
    assert drawn[0].get_suptitle() == (TRIAL_MARK if is_trial else "")
    meta = json.loads(picture.with_name("F-4.meta.json").read_text())
    assert meta["trial"] is is_trial and ("trial" in picture.parts) is is_trial


def test_the_table_says_what_was_added_past_the_edge(tmp_path: Path) -> None:
    """RBCS-F wins with K = 15; K = 20 is tried with every floor and is no better."""
    edge = Cell("rbcs_f", 15, 0.10)
    new = [Cell("rbcs_f", 20, rho) for rho in CONFIG.exp2.rho_grid]
    data = grid_of({edge: 0.74}, cells=[*planned_cells(CONFIG.exp2), *new])
    text = write(tmp_path, data)[0].read_text("utf-8")
    assert "lay on its edge, so 5 were added" in text and "edge of what was tried" not in text
    # A winner at the new edge stays, because the grid takes one step only.
    beyond = grid_of({edge: 0.74, new[2]: 0.75}, cells=[*planned_cells(CONFIG.exp2), *new])
    text = write(tmp_path, beyond)[0].read_text("utf-8")
    assert "RBCS-F, K 20, floor 0.10" in text and "It lies on the edge of what was tried" in text


def test_the_rows_do_not_follow_the_order_of_the_runs(finished: ReportInput) -> None:
    """Mechanism, K and floor rise from row to row, whatever order the configurations come in."""
    turned = replace(finished, conditions=dict(reversed(list(finished.conditions.items()))))
    assert rows_of(turned)[0] == rows_of(finished)[0]


def test_a_broken_floor_stops_the_report() -> None:
    """Nothing may be read from such runs, as in the experiment itself."""
    data = grid_of({}, cells=[WINNER], floor_violations=1)
    with pytest.raises(GroupError, match="mistake in the code"):
        rows_of(data)


# ---------------------------------------------------------------------------------- the figure
def points_for(*cells: Cell) -> list[GridPoint]:
    """Configurations with rising scores; the first one is chosen, those without a floor fail."""
    return [
        GridPoint(cell, 0.6 + 0.01 * i, cell.rho, cell.rho >= 0.1, i == 0)
        for i, cell in enumerate(cells)
    ]


def numbers_in(axes: Axes) -> dict[tuple[float, float], str]:
    """The numbers of a panel by their place."""
    return {text.get_position(): text.get_text() for text in axes.texts}


def test_every_number_stands_at_its_k_and_floor() -> None:
    """One column per mechanism; a mechanism without the K of another one has an empty place."""
    cells = [Cell("rbcs_f", 10, 0.1), Cell("rbcs_f", 20, 0.1), Cell("f3ast", 10, 0.0)]
    figure = draw_grids(points_for(*cells), 0.10)
    f3ast, rbcs, f3ast_u, rbcs_u = figure.axes[:4]
    assert [f3ast.get_title(loc=side) for side in ("left", "center")].count("F3AST") == 1
    assert numbers_in(rbcs) == {(0, 1): "0.600", (1, 1): "0.610"}
    assert numbers_in(f3ast) == {(0, 0): "0.620"}
    assert numbers_in(rbcs_u) == {(0, 1): "0.100", (1, 1): "0.100"}
    assert numbers_in(f3ast_u) == {(0, 0): "0.000"}
    assert [label.get_text() for label in f3ast_u.get_xticklabels()] == ["10", "20"]


def test_the_chosen_one_has_a_frame_and_an_unfeasible_one_a_cross() -> None:
    """In both rows of panels, and the legend explains both signs."""
    figure = draw_grids(points_for(Cell("rbcs_f", 10, 0.1), Cell("f3ast", 10, 0.0)), 0.10)
    for f3ast, rbcs in (figure.axes[:2], figure.axes[2:4]):
        frames = [patch for patch in rbcs.patches if isinstance(patch, Rectangle)]
        assert [frame.get_xy() for frame in frames] == [(-0.5, 0.5)] and not f3ast.patches
        assert len(f3ast.lines) == 1 and not rbcs.lines
    [legend] = figure.legends
    assert [text.get_text() for text in legend.get_texts()] == [
        "chosen",
        "not feasible: a station is below 0.10 in some seed",
    ]


# --------------------------------------------------------------------------- the whole command
def test_the_command_from_runs_to_files(
    small_dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real experiment that goes past its edge: the report finds those runs and the winner."""
    root = copy_dataset(small_dataset, tmp_path / "project")
    settings = small_overrides(
        small_dataset, "timing.median_bandwidth=79.1", "fl.T=6", "fl.K=47", "exp.seeds=[0]",
        "exp2.K_grid=[47]", "exp2.rho_grid=[0.05]", "exp2.mechanisms=[f3ast, rbcs_f]",
        "exp2.participation_target=0.01", "exp2.participation_target_fallback=0.005",
        "selection.floor.rho=0.05", "model.mlp.hidden=[8, 8]",
    )  # fmt: skip
    run_experiment("exp2", root, settings, workers=3)
    monkeypatch.chdir(root)
    options = [part for setting in settings for part in ("--set", setting)]
    result = CliRunner().invoke(app, ["results", "report", "-e", "exp2", *options])
    assert result.exit_code == 0, result.output
    folder = root / "results/exp2/trial"
    table = pd.read_csv(folder / "tables/T-exp2.csv")
    chosen = table[table["Choice"] == CHOSEN]
    settings_of = json.loads((folder / "exp2_choice.json").read_text())["settings"]
    names = {"f3ast": "F3AST", "rbcs_f": "RBCS-F"}
    assert len(table) > 2 and len(chosen) == 1
    assert chosen["Mechanism"].item() == names[settings_of["selection.mechanism"]]
    assert chosen["K"].item() == settings_of["fl.K"]
    assert chosen["Floor"].item() == settings_of["selection.floor.rho"]
    assert (table["status"] == "trial").all()
    text = (folder / "tables/T-exp2.md").read_text("utf-8")
    assert "Experiment 3 does not use it" in text and "Chosen for Experiment 3" not in text
    assert (folder / "tables/T-exp2-best.md").exists() and (folder / "figures/F-4.pdf").exists()
    assert "BHS" not in "".join(path.read_text("utf-8") for path in folder.rglob("*.m*"))
