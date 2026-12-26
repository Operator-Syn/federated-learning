"""The Flower engine with Flower's own simulation and its worker processes (T-ENG-06, #71).

Each run here starts and stops worker processes, which takes several seconds, so this file holds
only what needs them. The rest is in ``test_engine_flower.py``.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import psutil
import pytest
import ray

from ambagai.config.schema import ResolvedConfig
from ambagai.engine.flower.messages import StationFailedError
from ambagai.engine.flower_adapter import FlowerEngine
from ambagai.engine.native import NativeEngine
from tests.engine_faults import KILL_ONCE_VARIABLE, crashes, is_killed_once
from tests.run_folders import differing_files
from tests.small_dataset import small_config

ENGINE_FILES = {"config.resolved.yaml", "log.txt", "provenance.json", "summary.json"}


def ten_rounds(root: Path, *overrides: str) -> ResolvedConfig:
    """The 10-round baseline of #71 on the small dataset."""
    return small_config(root, "selection.mechanism=baseline_fedavg", "fl.T=10", *overrides)


def running_processes() -> set[int]:
    """List the living processes this one started, directly or not."""
    children = psutil.Process().children(recursive=True)
    return {child.pid for child in children if child.status() != psutil.STATUS_ZOMBIE}


@pytest.fixture
def leaves_nothing_behind():  # noqa: ANN201
    """Check that a run stops its processes, deletes its scratch folder and restores
    PYTHONPATH."""
    scratch = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    processes, folders = running_processes(), set(scratch.glob("ray-*"))
    python_path = os.environ.get("PYTHONPATH")
    yield
    assert not ray.is_initialized()
    psutil.wait_procs([psutil.Process(pid) for pid in running_processes() - processes], timeout=10)
    assert running_processes() <= processes
    assert set(scratch.glob("ray-*")) <= folders
    assert os.environ.get("PYTHONPATH") == python_path


def test_flower_equals_native_with_any_number_of_workers_and_after_a_kill(
    small_dataset: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    leaves_nothing_behind: None,
) -> None:
    """One worker, and three of which one is killed in the middle of a training: the stations, the
    records and the final model are the native engine's, byte for byte."""
    native, one, three = (tmp_path / name for name in ("native", "one", "three"))
    NativeEngine(small_dataset).run(ten_rounds(small_dataset, "engine.name=native"), 0, native)
    FlowerEngine(small_dataset).run(ten_rounds(small_dataset, "engine.workers=1"), 0, one)
    marker = tmp_path / "killed"
    monkeypatch.setenv(KILL_ONCE_VARIABLE, str(marker))
    three_workers = ten_rounds(small_dataset, "engine.workers=3")
    FlowerEngine(small_dataset, train=is_killed_once).run(three_workers, 0, three)
    assert marker.exists()
    assert differing_files(native, one) <= ENGINE_FILES
    assert differing_files(native, three) <= ENGINE_FILES


def test_an_error_at_a_station_ends_the_run_cleanly(
    small_dataset: Path, tmp_path: Path, leaves_nothing_behind: None
) -> None:
    """The message names the station, and no folder looks finished."""
    config = ten_rounds(small_dataset, "engine.workers=2")
    with pytest.raises(StationFailedError, match=r"(?s)round 1: station \d+ failed: .*made up"):
        FlowerEngine(small_dataset, train=crashes).run(config, 0, tmp_path / "run")
    assert not (tmp_path / "run").exists()
