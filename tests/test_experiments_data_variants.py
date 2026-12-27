"""Prepared data for settings that differ from the repository's own build."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.data.pipeline import build
from ambagai.experiments import data_variants
from ambagai.experiments.data_variants import (
    build_variant,
    data_root,
    data_roots,
    one_job_per_variant,
    variant_hash,
)
from ambagai.experiments.planner import Condition, PlanError, list_jobs
from ambagai.logging.file_lock import FileLock
from ambagai.training.prepared import PreparedDataError, find_prepared_data
from tests.small_dataset import _mark_checks_passed, small_config
from tests.small_plans import copy_dataset, small_overrides


@pytest.fixture
def root(small_dataset: Path, tmp_path: Path) -> Path:
    """A project root with the made-up data built for a window of 3."""
    return copy_dataset(small_dataset, tmp_path / "project")


@pytest.fixture(autouse=True)
def made_up_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a build pass although made-up workbooks cannot meet the study's counts."""

    def build_made_up(config: ResolvedConfig, place: Path) -> None:
        build(config, place, strict=False)
        _mark_checks_passed(place)

    monkeypatch.setattr(data_variants, "build", build_made_up)


def window_6(root: Path) -> ResolvedConfig:
    """The longer input window, with paths inside the project as in configs/base.yaml."""
    inside = ("data.raw_dir=data/raw", "data.medicine_groups_file=groups.csv")
    return small_config(root, *inside, "features.input_window=6")


def forget_workbook_list(root: Path) -> None:
    """Remove the workbook list, which names no made-up workbook."""
    (root / "data/lrd-manifest.json").unlink()


def test_the_repositorys_own_data_is_used_when_it_fits(root: Path, small_dataset: Path) -> None:
    assert data_root(small_config(small_dataset), root) == root


def test_other_settings_get_a_folder_of_their_own_and_leave_the_first_alone(root: Path) -> None:
    config = window_6(root)
    place = data_root(config, root)
    assert place == root / "data/variants" / variant_hash(config, root) and not place.exists()
    before = (root / "data/processed/clients/manifest.json").read_bytes()
    forget_workbook_list(root)
    build_variant(config, root)
    find_prepared_data(config, place)
    assert (root / "data/processed/clients/manifest.json").read_bytes() == before
    assert list((place / "data/processed/logs").iterdir()), "the build left its log"


def test_a_variant_is_built_once_and_again_when_it_was_changed(root: Path) -> None:
    config = window_6(root)
    forget_workbook_list(root)
    build_variant(config, root)
    logs = data_root(config, root) / "data/processed/logs"
    build_variant(config, root)
    assert len(list(logs.iterdir())) == 1
    (data_root(config, root) / "data/processed/clients/pooled_val.parquet").unlink()
    build_variant(config, root)
    assert len(list(logs.iterdir())) == 2
    find_prepared_data(config, data_root(config, root))


def test_both_windows_have_the_same_validation_rows(root: Path) -> None:
    config = window_6(root)
    forget_workbook_list(root)
    build_variant(config, root)
    key = ["station_id", "medicine", "period", "y"]
    long, short = (
        pd.read_parquet(place / "data/processed/clients/pooled_val.parquet")[key]
        for place in (data_root(config, root), root)
    )
    pd.testing.assert_frame_equal(long, short)


def test_missing_workbooks_are_named(small_dataset: Path, tmp_path: Path) -> None:
    config = small_config(small_dataset, "features.input_window=6", "data.raw_dir=data/raw")
    with pytest.raises(PreparedDataError, match="workbooks is missing"):
        build_variant(config, tmp_path)


def test_a_second_builder_waits_and_gives_up_in_the_end(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = window_6(root)
    monkeypatch.setattr(data_variants, "_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(data_variants, "_LOOK_SECONDS", 0.05)
    folder = data_root(config, root)
    folder.parent.mkdir(parents=True)
    lock = FileLock(folder.with_name(folder.name + ".lock"))
    with pytest.raises(PlanError, match="another program"):
        build_variant(config, root)
    lock.release()


def test_runs_are_grouped_by_the_data_they_need(small_dataset: Path) -> None:
    conditions = [
        Condition("a", {"features.input_window": 3, "train.lr": 0.1}),
        Condition("b", {"features.input_window": 3, "train.lr": 0.01}),
        Condition("c", {"features.input_window": 6}),
    ]
    jobs = list_jobs("tuning", conditions, [0, 1], small_dataset, small_overrides(small_dataset))
    needed = one_job_per_variant(jobs, small_dataset)
    assert [job.condition.label for job in needed.values()] == ["a", "c"]
    roots = data_roots(jobs, small_dataset)
    assert roots[0] == roots[1] == roots[3] == small_dataset
    assert roots[2] == roots[5] == small_dataset / "data/variants" / list(needed)[1]


def test_a_damaged_manifest_counts_as_no_data(root: Path, small_dataset: Path) -> None:
    (root / "data/processed/clients/manifest.json").write_text(json.dumps({})[:1])
    assert data_root(small_config(small_dataset), root) != root
