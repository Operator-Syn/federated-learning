"""Which runs are averaged with each other, and when their numbers are only a trial."""

from __future__ import annotations

import logging

import pytest

from ambagai.logging.events import EVENT_DATA
from ambagai.logging.finished_run import FinishedRun
from ambagai.reporting.run_groups import GroupError, group_runs
from ambagai.reporting.trial import reasons_for_trial
from tests.made_up_results import config_of, made_up_run

FROZEN = "timing.median_bandwidth=50"


def expected(*labels: str) -> dict:
    """The configs of some scenarios."""
    return {label: config_of(label) for label in labels}


def test_only_runs_with_the_same_settings_come_together(caplog: pytest.LogCaptureFixture) -> None:
    """Another T, another seed and another S4 level are left out and named, whatever their order."""
    caplog.set_level(logging.INFO)
    runs = [
        made_up_run("S4@0.3", 1),
        made_up_run("S4@0.3", 0),
        made_up_run("S4@0.5", 0),
        made_up_run("S4@0.3", 2, "fl.T=20"),
        made_up_run("S4@0.3", 9),
    ]
    [low, half] = group_runs(expected("S0", "S4@0.3", "S4@0.5"), [0, 1, 2], runs)
    assert (low.label, [run.seed for run in low.runs], low.missing_seeds) == ("S4@0.3", [0, 1], [2])
    assert (half.label, half.missing_seeds) == ("S4@0.5", [1, 2])
    [record] = [r for r in caplog.records if r.getMessage().startswith("use 3 runs")]
    assert record.levelname == "WARNING"
    assert "left out 2 with other settings or seeds" in record.getMessage()
    left_out = {f"{run.condition_id}/seed_{run.seed}" for run in runs[3:]}
    assert set(getattr(record, EVENT_DATA)["left_out"]) == left_out


def test_when_nothing_fits_the_changed_setting_is_named() -> None:
    """The usual cause: the runs were made with ``--set`` and the report without."""
    with pytest.raises(GroupError, match="no finished runs yet"):
        group_runs(expected("S0"), [0], [])
    with pytest.raises(GroupError, match=r"fl\.T is 20 instead of 150\. .*--set"):
        group_runs(expected("S1", "S0"), [0], [made_up_run("S0", 0, "fl.T=20")])
    with pytest.raises(GroupError, match="only the seed differs"):
        group_runs(expected("S0"), [0], [made_up_run("S0", 5)])


def test_runs_on_different_data_are_refused() -> None:
    """The settings are equal, but the prepared data was built again in between."""
    old, new = made_up_run("S0", 0), made_up_run("S0", 1)
    new.__dict__["provenance"] = {"data_manifests": {"clients": "b"}}
    with pytest.raises(GroupError, match="different builds of the prepared data"):
        group_runs(expected("S0"), [0, 1], [old, new])


def reasons(labels: list[str], runs: list[FinishedRun], *overrides: str) -> list[str]:
    """The reasons for runs that were made with some settings, with two seeds planned."""
    seeds = "exp.seeds=[0, 1]"
    used = config_of("S0", seeds, *overrides)
    configs = {label: config_of(label, seeds, *overrides) for label in labels}
    groups = group_runs(configs, [0, 1], runs)
    return reasons_for_trial(config_of("S0", seeds, FROZEN), used, labels, groups)


def both(label: str, *overrides: str, **changed: object) -> list[FinishedRun]:
    """The runs of both seeds."""
    settings = ("exp.seeds=[0, 1]", *overrides)
    return [made_up_run(label, seed, *settings, **changed) for seed in (0, 1)]


def test_complete_runs_with_fixed_settings_are_results() -> None:
    """The engine and the log change no number."""
    assert reasons(["S0", "S2"], [*both("S0", FROZEN), *both("S2", FROZEN)], FROZEN) == []
    native = (FROZEN, "engine.name=native", "log.round_level=summary")
    assert reasons(["S0"], both("S0", *native), *native) == []


def test_the_seeds_decide_about_a_trial_although_the_hash_leaves_them_out() -> None:
    """Fewer or more than the ten planned seeds are a trial, also when all runs are there."""
    own = config_of("S0", FROZEN)

    def reasons_with(seeds: list[int]) -> list[str]:
        used = config_of("S0", FROZEN, f"exp.seeds={seeds}")
        assert used.config_hash() == own.config_hash()
        runs = [made_up_run("S0", seed, FROZEN) for seed in seeds]
        return reasons_for_trial(own, used, ["S0"], group_runs({"S0": used}, seeds, runs))

    assert reasons_with(list(range(10))) == reasons_with(list(range(9, -1, -1))) == []
    [more] = reasons_with(list(range(11)))
    assert more.startswith("exp.seeds is [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], and")
    [reason] = reasons_with([0, 1])
    assert reason.startswith("exp.seeds is [0, 1], and the experiment's own setting is [0, 1, 2,")


def test_every_reason_for_a_trial() -> None:
    """Not fixed yet, changed by hand, missing runs and a run without one of its stations."""
    placeholder = "timing.median_bandwidth=1.0"
    text = "\n".join(reasons(["S0"], both("S0", placeholder), placeholder))
    assert "not fixed yet" in text and "timing.median_bandwidth is 1.0" in text
    short = (FROZEN, "fl.T=20")
    assert reasons(["S0"], both("S0", *short), *short) == [
        "fl.T is 20, and the experiment's own setting is 150"
    ]
    assert reasons(["S0", "S2"], both("S0", FROZEN)[:1], FROZEN) == [
        "S0 has 1 of 2 runs",
        "S2 has 0 of 2 runs",
    ]
    skipped = both("S0", FROZEN, has_skipped_trainings=True)
    assert "seed 0, went on without a station" in reasons(["S0"], skipped, FROZEN)[0]
