"""Writing chosen settings into base.yaml and the reason into decisions.md."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from ambagai.config.changes import flat_settings
from ambagai.config.loader import ConfigError
from ambagai.experiments import freeze as module
from ambagai.experiments.freeze import (
    FROZEN_BY_RUNS,
    FreezeError,
    freeze,
    recorded_settings,
    replace_settings,
)
from ambagai.experiments.planner import PlanError
from ambagai.experiments.tuning import grid_conditions

BASE = Path(__file__).resolve().parents[1] / "configs/base.yaml"
CHOSEN = {
    "model.name": "lstm",
    "model.lstm.hidden_size": 16,
    "features.input_window": 6,
    "train.local_epochs": 5,
    "train.lr": 0.1,
    "timing.median_bandwidth": 12.3,
}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project with its own copy of the two files."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "configs/base.yaml").write_text(BASE.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "docs/decisions.md").write_text("# Decisions\n\n## Old one\n\nText.\n")
    monkeypatch.setattr(module, "config_dir", lambda: tmp_path / "configs")
    return tmp_path


def test_only_the_chosen_values_change_and_every_comment_stays() -> None:
    old = BASE.read_text(encoding="utf-8")
    new = replace_settings(old, CHOSEN)
    assert flat_settings(yaml.safe_load(new)) == flat_settings(yaml.safe_load(old)) | CHOSEN
    before, after = old.split("\n"), new.split("\n")
    assert len(before) == len(after)
    changed = [(a, b) for a, b in zip(before, after, strict=True) if a != b]
    assert 1 <= len(changed) <= len(CHOSEN)
    for a, b in changed:
        assert a.partition("#")[2] == b.partition("#")[2]
        assert "#" not in a or a.index("#") == b.index("#")


@pytest.mark.parametrize("key", FROZEN_BY_RUNS)
def test_every_setting_that_a_run_chooses_has_a_line(key: str) -> None:
    text = BASE.read_text(encoding="utf-8")
    now = flat_settings(yaml.safe_load(text))[key]
    assert replace_settings(text, {key: now}) == text


def test_every_combination_of_the_grid_can_be_written() -> None:
    text = BASE.read_text(encoding="utf-8")
    grid = yaml.safe_load(text)["exp"]["tuning_grid"]
    smallest = {name: values[:1] for name, values in grid.items()}
    largest = {name: values[-1:] for name, values in grid.items()}
    for condition in [*grid_conditions(smallest), *grid_conditions(largest)]:
        new = flat_settings(yaml.safe_load(replace_settings(text, condition.settings)))
        assert condition.settings.items() <= new.items()


def test_the_reason_is_added_at_the_end(root: Path) -> None:
    freeze("A title", CHOSEN, ["- **Rule:** the best one"], root)
    text = (root / "docs/decisions.md").read_text()
    assert text.startswith("# Decisions\n\n## Old one\n\nText.\n\n## 20")
    assert ": A title\n" in text and text.endswith("- **Rule:** the best one\n")
    assert "`train.lr: 0.1`" in text and '`model.name: "lstm"`' in text


def test_freezing_twice_adds_nothing(root: Path) -> None:
    freeze("A title", CHOSEN, [], root)
    files = [root / "docs/decisions.md", root / "configs/base.yaml"]
    before = [path.read_bytes() for path in files]
    freeze("A title", CHOSEN, [], root)
    assert [path.read_bytes() for path in files] == before


def test_a_choice_that_confirms_the_file_is_recorded_once(root: Path) -> None:
    now = flat_settings(yaml.safe_load(BASE.read_text(encoding="utf-8")))["fl.T"]
    base, decisions = root / "configs/base.yaml", root / "docs/decisions.md"
    # As Git for Windows checks it out: a file with nothing to change keeps its line ends too.
    base.write_bytes(BASE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    before = base.read_bytes()
    freeze("The rounds", {"fl.T": now}, ["- **Rule:** no longer rising"], root)
    freeze("The rounds", {"fl.T": now}, ["- **Rule:** no longer rising"], root)
    assert base.read_bytes() == before
    text = decisions.read_text()
    assert text.count(": The rounds\n") == 1 and f"keeps `fl.T: {now}`." in text


@pytest.mark.parametrize(
    ("settings", "error"),
    [
        ({"selection.mechanism": "f3ast"}, FreezeError),
        ({"train.local_epochs": 0}, ConfigError),
        ({"train.lr": "fast"}, ConfigError),
    ],
)
def test_a_wrong_setting_leaves_both_files_alone(
    root: Path, settings: dict[str, object], error: type[Exception]
) -> None:
    files = [root / "docs/decisions.md", root / "configs/base.yaml"]
    before = [path.read_bytes() for path in files]
    with pytest.raises(error):
        freeze("A title", settings, [], root)
    assert [path.read_bytes() for path in files] == before


def test_the_new_file_is_read_back_before_it_is_used() -> None:
    """YAML takes the second of two equal keys, so changing the first one changes nothing."""
    with pytest.raises(FreezeError, match="more than the chosen settings"):
        replace_settings("train:\n  lr: 0.01\n  lr: 0.02\n", {"train.lr": 0.1})


@pytest.mark.parametrize("line", ["train: {lr: 0.01}\n", "other: 1\n", "train:\n  lr:\n"])
def test_a_file_in_another_form_is_not_guessed_at(line: str) -> None:
    with pytest.raises(PlanError, match="base.yaml"):
        replace_settings(line, {"train.lr": 0.1})


def test_what_was_frozen_can_be_read_back(root: Path) -> None:
    """The newest entry with a title counts, and an entry without settings says nothing."""
    freeze("Chosen", CHOSEN, ["- **Why:** it won."], root)
    freeze("Chosen", CHOSEN | {"train.lr": 0.001}, ["- **Why:** again."], root)
    log = (root / "docs/decisions.md").read_text(encoding="utf-8")
    assert recorded_settings(log, "Chosen") == CHOSEN | {"train.lr": 0.001}
    assert recorded_settings(log, "Old one") == recorded_settings(log, "Never decided") == {}
