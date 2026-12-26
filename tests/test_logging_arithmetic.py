"""The record of what decides the last digits of a result (``ambagai.logging.arithmetic``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from ambagai.engine.native import NativeEngine
from ambagai.logging import arithmetic
from ambagai.logging.log_files import EVENTS_FILE, LOG_FILE
from ambagai.logging.read_events import read_events
from tests.small_dataset import small_config


def test_the_record_says_how_this_computer_calculates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every part has a value, and only the switches that are set are named."""
    monkeypatch.setenv("OPENBLAS_CORETYPE", "Haswell")
    monkeypatch.delenv("MKL_CBWR", raising=False)
    record = arithmetic.arithmetic_record()
    assert record["processor"]
    assert record["torch"] == {
        "instructions": torch.backends.cpu.get_cpu_capability(),
        "threads": torch.get_num_threads(),
    }
    assert record["numpy"]["instructions"]  # type: ignore[index]
    pools = record["thread_pools"]
    assert "openblas" in [pool["library"] for pool in pools]  # type: ignore[attr-defined]
    assert record["switches"] == {"OPENBLAS_CORETYPE": "Haswell"} | {
        name: value for name, value in record["switches"].items() if name != "OPENBLAS_CORETYPE"
    }
    assert "MKL_CBWR" not in record["switches"]


def test_the_processor_is_named_from_the_systems_own_description() -> None:
    """The first core speaks for all of them. An ARM processor has no such line."""
    text = "processor\t: 0\nmodel name\t: Made Up CPU @ 2.10GHz\nprocessor\t: 1\n"
    assert arithmetic._name_in_cpuinfo(text) == "Made Up CPU @ 2.10GHz"
    assert arithmetic._name_in_cpuinfo("processor\t: 0\nFeatures\t: fp asimd\n") == ""


def test_a_processor_that_cannot_be_named_stops_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    """The general description is kept instead."""

    def refuses(*_: object) -> str:
        """Fail like a system that does not let a program look."""
        raise PermissionError

    for name in ("_name_in_cpuinfo", "_name_on_windows", "_name_on_macos"):
        monkeypatch.setattr(arithmetic, name, refuses)
    monkeypatch.setattr(arithmetic.platform, "processor", lambda: "")
    monkeypatch.setattr(arithmetic.platform, "machine", lambda: "x86_64")
    assert arithmetic.processor_name() == "x86_64"


def test_a_run_keeps_it_apart_from_what_is_compared(small_dataset: Path, tmp_path: Path) -> None:
    """It is in ``provenance.json`` and in the event's ``clock``, with the one thread of a run."""
    config = small_config(
        small_dataset, "engine.name=native", "selection.mechanism=baseline_fedavg", "fl.T=1"
    )
    NativeEngine(small_dataset).run(config, 0, tmp_path / "run")
    record = json.loads((tmp_path / "run/provenance.json").read_text())["arithmetic"]
    assert record["torch"]["threads"] == 1
    [noted] = [
        event
        for event in read_events(tmp_path / "run" / EVENTS_FILE)
        if event["event"] == "arithmetic_noted"
    ]
    assert noted["clock"]["arithmetic"] == record and noted["data"] == {}
    assert record["processor"] not in (tmp_path / "run" / LOG_FILE).read_text()
