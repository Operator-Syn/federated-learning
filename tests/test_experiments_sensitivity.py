"""The sensitivity runs: Experiment 3 with one change, and a tau that fits the labels (M8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ambagai.config.changes import hash_differences
from ambagai.config.loader import load_config
from ambagai.data.labels import CLASS_NAMES
from ambagai.experiments.completeness import check_completeness
from ambagai.experiments.data_variants import VARIANTS_FOLDER, data_root
from ambagai.experiments.pairing import compare_paired_runs
from ambagai.experiments.planner import Job, PlanError
from ambagai.experiments.runner import plan_jobs, why_trial
from ambagai.experiments.sensitivity import (
    experiment_of,
    has_own_tau,
    is_for_tau_alone,
    sensitivity_experiments,
    variant_in,
    without_change,
)
from ambagai.logging.finished_run import open_run
from ambagai.reporting.tau_times import find_tau_times, reference_config
from tests.small_plans import copy_dataset, play
from tests.small_relabelling import made_up_builds
from tests.test_experiments_exp3 import by_hand, choose

VARIANTS = load_config().sensitivity.variants
RELABELLED = ("surge13", "surge20")
OTHERS = [name for name in VARIANTS if name not in RELABELLED]
SURGE = CLASS_NAMES.index("surge")
PLAYED = ("surge13", "random_tiers", "round_noise_high")


def jobs_of(variant: str, root: Path, *overrides: str) -> list[Job]:
    """Every planned run of a variant."""
    return plan_jobs(experiment_of(variant), root, overrides or by_hand())


def every_file(folder: Path) -> dict[str, bytes]:
    """The content of every file below a folder."""
    files = (path for path in sorted(folder.rglob("*")) if path.is_file())
    return {str(path.relative_to(folder)): path.read_bytes() for path in files}


# ------------------------------------------------------------------------------------- the plan
def test_every_variant_of_the_settings_is_an_experiment() -> None:
    """Seven, in the order of ``sensitivity.variants``."""
    assert sensitivity_experiments() == [f"sensitivity_{name}" for name in VARIANTS]
    assert len(VARIANTS) == 7


@pytest.mark.parametrize("variant", VARIANTS)
def test_a_variant_is_experiment_3_with_nothing_else_changed(variant: str, tmp_path: Path) -> None:
    main = plan_jobs("exp3", tmp_path, by_hand())
    jobs = jobs_of(variant, tmp_path)
    assert len(jobs) == 160
    for one, other in zip(jobs, main, strict=True):
        assert (one.condition.label, one.seed) == (other.condition.label, other.seed)
        changed = {key: new for key, (_, new) in hash_differences(other.config, one.config).items()}
        assert changed == VARIANTS[variant]


def test_no_run_of_a_variant_has_the_id_of_another_run(tmp_path: Path) -> None:
    """Nothing of Experiments 1 to 3 can be taken for a sensitivity run, or the other way round."""
    main = [*plan_jobs("exp1", tmp_path, []), *plan_jobs("exp3", tmp_path, by_hand())]
    ids = {job.config.config_hash() for job in main}
    for variant in VARIANTS:
        own = {job.config.config_hash() for job in jobs_of(variant, tmp_path)}
        assert len(own) == 16 and not own & ids
        ids |= own


def test_the_choice_of_experiment_2_is_used_in_every_variant(tmp_path: Path) -> None:
    choose(tmp_path, "e3cs", 15, 0.05)
    for name in sensitivity_experiments():
        adapted = [job for job in plan_jobs(name, tmp_path, []) if "e3cs" in job.condition.label]
        assert {(job.config.fl.K, job.config.effective_rho) for job in adapted} == {(15, 0.05)}
        assert why_trial(name, []) == []


def test_without_a_choice_it_says_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(PlanError, match=r"exp exp2.*--set exp3\.adapted\.mechanism="):
        plan_jobs("sensitivity_surge13", tmp_path, [])


# ------------------------------------------------------------------------------------ which tau
def test_a_config_knows_its_variant() -> None:
    assert variant_in(load_config("exp3")) is None
    for variant in VARIANTS:
        config = load_config(experiment_of(variant))
        assert variant_in(config) == variant
        assert has_own_tau(config) == (variant in RELABELLED)


@pytest.mark.parametrize("variant", OTHERS)
@pytest.mark.parametrize("k", [5, 10])
def test_the_main_tau_fits_a_variant_with_the_main_labels(
    variant: str, k: int, tmp_path: Path
) -> None:
    """Undone, the baseline of any scenario leads to the S0 runs of Experiment 1."""
    wanted = plan_jobs("exp1", tmp_path, [])[0].config.config_hash()
    jobs = jobs_of(variant, tmp_path, *by_hand(k=k))
    for job in (jobs[0], jobs[6]):
        assert reference_config(without_change(job.config)).config_hash() == wanted


@pytest.mark.parametrize("variant", RELABELLED)
@pytest.mark.parametrize(
    ("overrides", "extra"),
    [
        (by_hand(k=10), 0),
        # tau is made at Experiment 1's K, and in S0, whatever is compared.
        (by_hand(k=5), 10),
        ([*by_hand(k=10), "exp3.scenarios=[S2]"], 10),
    ],
)
def test_a_surge_variant_has_the_runs_for_its_own_tau(
    variant: str, overrides: list[str], extra: int, tmp_path: Path
) -> None:
    jobs = jobs_of(variant, tmp_path, *overrides)
    wanted = reference_config(jobs[0].config).config_hash()
    for_tau = [job for job in jobs if job.config.config_hash() == wanted]
    assert [job.seed for job in for_tau] == list(range(10))
    assert sum(is_for_tau_alone(job.condition) for job in jobs) == extra


# --------------------------------------------------------------------------------- small real runs
@pytest.fixture(scope="module")
def small(
    small_experiments: tuple[Path, list[str]], tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, list[str], dict[str, bytes]]:
    """Three variants on the made-up data, beside the finished runs of Experiments 1 and 3.

    Returns:
        The project, the ``--set`` values, and every file that was there before the variants.
    """
    root = copy_dataset(small_experiments[0], tmp_path_factory.mktemp("sensitivity") / "project")
    quick = [*small_experiments[1], "exp3.scenarios=[S0, S2]", *by_hand("rbcs_f", 5, 0.1)]
    before = every_file(root)
    with made_up_builds():
        for variant in PLAYED:
            play(experiment_of(variant), root, quick)
    return root, quick, before


def finished(variant: str, small: tuple[Path, list[str], dict[str, bytes]]) -> list[Job]:
    """The finished runs of a variant in the small project."""
    root, quick, _ = small
    return check_completeness(experiment_of(variant), root, quick).finished


def test_the_main_data_runs_and_results_stay_as_they_were(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    root, _, before = small
    after = every_file(root)
    assert {name: after.get(name) for name in before} == before
    new = {Path(name).parts[:2] for name in after.keys() - before.keys()}
    places = {(top, experiment_of(name)) for top in ("runs", "results") for name in PLAYED}
    assert new == {*places, VARIANTS_FOLDER.parts}


def test_other_labels_are_read_from_a_build_of_their_own(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    """More months count as a surge above 1.3 times the median than above 1.5 times."""
    root, _, _ = small
    relabelled, same = (finished(name, small)[0] for name in ("surge13", "random_tiers"))
    assert data_root(same.config, root) == root
    place = data_root(relabelled.config, root)
    assert place.parent == root / VARIANTS_FOLDER
    surges = {
        where: int((pd.read_parquet(where / "data/processed/labelled.parquet")["y"] == SURGE).sum())
        for where in (root, place)
    }
    assert surges[place] > surges[root] > 0
    hashes = [open_run(one.folder).data_hashes for one in (relabelled, same)]
    assert hashes[0] != hashes[1]


def test_the_surge_variant_has_a_tau_of_its_own(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    root, _, _ = small
    jobs = finished("surge13", small)
    runs = [open_run(job.folder) for job in jobs]
    times = find_tau_times(root / "results", jobs[0].config, runs)
    scores = [
        open_run(job.folder).summary["overall_val_ba_final"]
        for job in jobs
        if is_for_tau_alone(job.condition)
    ]
    assert len(scores) == 2 and times.tau is not None
    assert times.tau.tau == pytest.approx(0.9 * (scores[0] + scores[1]) / 2)
    assert "surge13" in times.source and len(times.times) == len(runs)


def test_without_its_s0_runs_the_time_to_tau_stays_open(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    root, _, _ = small
    jobs = [job for job in finished("surge13", small) if not is_for_tau_alone(job.condition)]
    runs = [open_run(job.folder) for job in jobs]
    times = find_tau_times(root / "results", jobs[0].config, runs)
    assert times.tau is None and not times.times
    assert "surge13 has labels of its own" in times.why_open and "K = 10" in times.why_open


def test_random_tiers_change_with_the_seed_and_not_with_the_approach(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    jobs = finished("random_tiers", small)
    tiers = {(job.seed, tuple(open_run(job.folder).tiers)) for job in jobs}
    assert len(tiers) == 2, "one assignment for each of the two seeds"
    [first, second] = [one for _, one in sorted(tiers)]
    assert first != second and sorted(first) == sorted(second)


def test_both_approaches_meet_the_same_slow_rounds(
    small: tuple[Path, list[str], dict[str, bytes]],
) -> None:
    jobs = finished("round_noise_high", small)
    assert compare_paired_runs(jobs).mismatches == []
    times = {seed: set() for seed in (0, 1)}
    for job in jobs:
        times[job.seed].add((job.folder / "round_times.npy").read_bytes())
    assert [len(found) for found in times.values()] == [1, 1] and times[0] != times[1]


def test_slow_rounds_that_differ_are_noticed(
    small: tuple[Path, list[str], dict[str, bytes]], tmp_path: Path
) -> None:
    root, quick, _ = small
    other = copy_dataset(root, tmp_path / "project")
    jobs = check_completeness("sensitivity_round_noise_high", other, quick).finished
    path = jobs[0].folder / "round_times.npy"
    np.save(path, np.load(path) * 1.01)
    [mismatch] = compare_paired_runs(jobs).mismatches
    assert mismatch.part == "station times" and mismatch.seed == jobs[0].seed
