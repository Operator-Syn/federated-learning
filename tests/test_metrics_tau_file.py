"""``results/tau.json``: what it holds, and which files are refused."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.finished_run import FinishedRun
from ambagai.metrics.tau_file import (
    Tau,
    TauFileError,
    make_tau,
    read_tau,
    tau_from_runs,
    write_tau,
)


def example() -> Tau:
    """tau of two made-up seeds: 0.9 x (0.68 + 0.72) / 2 = 0.63."""
    return make_tau("baseline_fedavg_S0_K10_00000000", "0" * 64, [0, 1], [0.68, 0.72], 0.9)


def test_tau_reads_back_with_its_origin(tmp_path: Path) -> None:
    """The folder is made when needed, and a second write replaces the first."""
    path = tmp_path / "results/tau.json"
    write_tau(path, example())
    write_tau(path, example())
    tau = read_tau(path)
    assert tau == example()
    assert tau.tau == pytest.approx(0.63) and tau.ba_base == pytest.approx(0.70)
    assert [item.name for item in path.parent.iterdir()] == ["tau.json"]


def test_a_missing_file_says_which_runs_to_do_first(tmp_path: Path) -> None:
    """tau is needed long before anyone thinks of the S0 runs."""
    with pytest.raises(TauFileError, match="S0 runs of Experiment 1"):
        read_tau(tmp_path / "tau.json")


@pytest.mark.parametrize("damage", ["not json", "[]", '{"tau": 0.6}'])
def test_a_damaged_file_is_refused(tmp_path: Path, damage: str) -> None:
    """Cut off, another kind of content, or fields missing."""
    (tmp_path / "tau.json").write_text(damage)
    with pytest.raises(TauFileError, match="not a tau file"):
        read_tau(tmp_path / "tau.json")


def test_a_tau_that_does_not_follow_from_its_scores_is_refused(tmp_path: Path) -> None:
    """Someone changed the number and not where it comes from."""
    path = tmp_path / "tau.json"
    write_tau(path, example())
    path.write_text(json.dumps(json.loads(path.read_text()) | {"tau": 0.5}))
    with pytest.raises(TauFileError, match="changed by hand"):
        read_tau(path)


@pytest.mark.parametrize("seeds", [[0, 0], [0, 1, 2]])
def test_every_seed_counts_once(seeds: list[int]) -> None:
    """A seed that is there twice would count double in the mean."""
    with pytest.raises(TauFileError, match="one score per seed"):
        make_tau("c", "h", seeds, [0.68, 0.72], 0.9)


# --------------------------------------------------------------------------------- from the runs
class RunOf(FinishedRun):
    """A finished run without a folder: its settings are given instead of read."""

    config: ResolvedConfig  # type: ignore[assignment]


def run_of(seed: int, score: float, skipped: bool = False, **sections: dict[str, object]) -> RunOf:
    """Make a finished baseline run under S0, or with other ``sections`` of the config."""
    data = {
        "selection": {"mechanism": "baseline_fedavg"},
        "availability": {"scenario": "S0"},
        "exp": {"seeds": [0, 1]},
        **sections,
    }
    config = ResolvedConfig.model_validate(data)
    summary = {
        "condition_id": config.condition_id(),
        "config_hash": config.config_hash(),
        "seed": seed,
        "overall_val_ba_final": score,
        "has_skipped_trainings": skipped,
    }
    run = RunOf(Path("nowhere"), summary)
    run.__dict__["config"] = config
    return run


def test_tau_of_the_reference_runs() -> None:
    """The same numbers as above, taken from the summaries."""
    runs = [run_of(0, 0.68), run_of(1, 0.72)]
    tau = tau_from_runs(runs, 0.9)
    assert (tau.seeds, tau.final_val_ba) == ([0, 1], [0.68, 0.72])
    assert (tau.condition_id, tau.config_hash) == (runs[0].condition_id, runs[0].config_hash)
    assert tau.tau == pytest.approx(0.63)


@pytest.mark.parametrize(
    ("runs", "message"),
    [
        ([], "exactly one condition"),
        ([run_of(0, 0.7), run_of(1, 0.7, fl={"K": 5})], "exactly one condition"),
        ([run_of(0, 0.7, availability={"scenario": "S2"})], "not from baseline_fedavg_S2"),
        ([run_of(0, 0.7, selection={"mechanism": "f3ast"})], "not from f3ast_S0"),
        ([run_of(0, 0.7), run_of(1, 0.7, skipped=True)], r"seeds \[1\]"),
        ([run_of(0, 0.7), run_of(1, 0.7), run_of(4, 0.7)], r"seeds \[4\] are not in the plan"),
        ([run_of(1, 0.7)], r"those of seeds \[0\] are missing"),
        ([run_of(0, 0.7), run_of(0, 0.7), run_of(1, 0.7)], "one score per seed"),
    ],
)
def test_other_runs_give_no_tau(runs: list[FinishedRun], message: str) -> None:
    """A tau from the wrong runs would be wrong in every later comparison."""
    with pytest.raises(TauFileError, match=message):
        tau_from_runs(runs, 0.9)


def test_a_tau_from_fewer_runs_is_a_trial_and_stays_one(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """It has to be asked for when it is made and again when it is read."""
    tau = tau_from_runs([run_of(1, 0.7)], 0.9, trial=True)
    assert (tau.seeds, tau.missing_seeds) == ([1], [0])
    path = tmp_path / "tau.json"
    write_tau(path, tau)
    assert caplog.records[-1].levelname == "WARNING"
    assert "only a trial, seeds [0] are missing" in caplog.records[-1].getMessage()
    with pytest.raises(TauFileError, match=r"only a trial: the runs of seeds \[0\]"):
        read_tau(path)
    assert read_tau(path, trial=True) == tau


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ba_base": 0.8}, "changed by hand"),
        ({"seeds": [0]}, "one score per seed"),
        ({"final_val_ba": [0.68, 7.2]}, "not a tau file"),
    ],
)
def test_a_tau_file_must_agree_with_itself(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    """Another base, a seed without a score, and a score that is none."""
    path = tmp_path / "tau.json"
    write_tau(path, example())
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(TauFileError, match=message):
        read_tau(path)
