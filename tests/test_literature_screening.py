"""The screening log keeps the full titles of the papers, which their file names cannot hold."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "literature_screening.py"


@pytest.fixture
def script(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the script on a made-up library with two papers and nothing included."""
    spec = importlib.util.spec_from_file_location("literature_screening", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    papers = tmp_path / "docs/topic/pdf"
    papers.mkdir(parents=True)
    for name in ("Ana2020 - Short - A Longer Part.pdf", "Ben2021 - Plain Title.pdf"):
        (papers / name).touch()
    (tmp_path / "included.csv").write_text("source_file,title,year,doi,provenance\n")
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "LOG", tmp_path / "log.csv")
    monkeypatch.setattr(module, "INCLUDED", tmp_path / "included.csv")
    return module


def titles(script: ModuleType) -> list[str]:
    """Rebuild the log and return its titles."""
    assert script.main() == 0
    with script.LOG.open(newline="", encoding="utf-8") as handle:
        return [row["title"] for row in csv.DictReader(handle)]


def test_a_new_paper_gets_its_title_from_its_file_name(script: ModuleType) -> None:
    """Without a log there is nothing better."""
    assert titles(script) == ["Short - A Longer Part", "Plain Title"]


def test_a_title_in_the_log_is_kept(script: ModuleType) -> None:
    """The colon is written in the log once, and rebuilding the log does not lose it."""
    titles(script)
    log = script.LOG.read_text(encoding="utf-8")
    script.LOG.write_text(log.replace(",Short - A", ",Short: A"), encoding="utf-8", newline="")
    assert titles(script) == ["Short: A Longer Part", "Plain Title"]
