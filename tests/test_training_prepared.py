"""A run refuses prepared data that is missing, stale, changed or half built (T-ENG-02)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from ambagai.data.pipeline import build
from ambagai.training.prepared import PreparedDataError, find_prepared_data
from tests.small_dataset import small_config


@pytest.fixture
def dataset(small_dataset: Path, tmp_path: Path) -> Path:
    """Copy the made-up dataset, so a test can damage it. The settings still name the original."""
    root = tmp_path / "root"
    shutil.copytree(small_dataset, root)
    return root


def refused(small_dataset: Path, root: Path, *overrides: str) -> str:
    """Return the message a run stops with on the data in ``root``."""
    with pytest.raises(PreparedDataError) as info:
        find_prepared_data(small_config(small_dataset, *overrides), root)
    return str(info.value)


def test_a_finished_build_is_accepted(small_dataset: Path) -> None:
    """Every file a run reads exists under the hash of its settings."""
    files = find_prepared_data(small_config(small_dataset), small_dataset)
    assert files.meta.is_file() and files.sequence.is_file() and files.window.is_file()
    assert files.feature_hash in files.sequence.name


def test_settings_that_do_not_touch_the_data_keep_it_usable(small_dataset: Path) -> None:
    """K, the scenario and the mechanism need no new build."""
    config = small_config(small_dataset, "fl.K=5", "availability.scenario=S0")
    find_prepared_data(config, small_dataset)


def test_no_build_yet(small_dataset: Path, tmp_path: Path) -> None:
    """An empty folder names the command to run."""
    message = refused(small_dataset, tmp_path)
    assert "not found" in message and "ambagai data build" in message


def test_a_build_with_other_settings(small_dataset: Path) -> None:
    """A surge ratio of 2.0 needs its own labels, so data built with 1.5 is refused."""
    message = refused(small_dataset, small_dataset, "labels.upper_ratio=2.0")
    assert "other settings" in message


@pytest.mark.parametrize("name", ["clients/pooled_val.parquet", "clients/BHS07/train.parquet"])
def test_a_file_changed_or_removed_after_the_build(
    small_dataset: Path, dataset: Path, name: str
) -> None:
    """One row less in one station's file is noticed, and so is a missing file."""
    path = dataset / "data/processed" / name
    pd.read_parquet(path).iloc[1:].to_parquet(path, index=False)
    assert "changed after the build" in refused(small_dataset, dataset)
    path.unlink()
    assert "missing" in refused(small_dataset, dataset)


def test_a_build_that_stopped_half_way(small_dataset: Path, dataset: Path) -> None:
    """New window records beside station files made from the old ones."""
    other = dataset.parent / "other"
    shutil.copytree(small_dataset, other)
    # Its empty list of workbooks would stop a second build of the made-up ones.
    (other / "data/lrd-manifest.json").unlink()
    overrides = ["data.window=[2024-01, 2025-11]"]
    build(small_config(small_dataset, *overrides), other, strict=False)
    for name in ("window.parquet", "window.parquet.manifest.json"):
        shutil.copyfile(other / "data/interim" / name, dataset / "data/interim" / name)
    assert "stopped half way" in refused(small_dataset, dataset)


def test_a_build_with_failed_checks(small_dataset: Path, dataset: Path) -> None:
    """The number of failed checks and the log to read are named."""
    path = dataset / "data/processed/cleaning_log.json"
    log = json.loads(path.read_text())
    log["counts"]["fail"] = 3
    path.write_text(json.dumps(log))
    message = refused(small_dataset, dataset)
    assert "3 failed checks" in message and "cleaning_log.md" in message


def test_a_cut_off_file(small_dataset: Path, dataset: Path) -> None:
    """A manifest that ends in the middle gives a message, not a traceback from the parser."""
    path = dataset / "data/processed/clients/manifest.json"
    path.write_text(path.read_text()[:40])
    assert "not readable" in refused(small_dataset, dataset)


def test_a_missing_groups_file(small_dataset: Path, tmp_path: Path) -> None:
    """The medicine groups are part of the settings, so their file has to exist."""
    missing = f"data.medicine_groups_file={tmp_path / 'none.csv'}"
    assert "medicine_groups_file" in refused(small_dataset, small_dataset, missing)
