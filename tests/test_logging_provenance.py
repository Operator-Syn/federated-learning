"""Where a run came from, without naming anyone (plan chapter 12, T-LOG-01)."""

from __future__ import annotations

import getpass
import hashlib
import json
import platform
import shutil
import subprocess
from importlib import metadata
from pathlib import Path

import pytest

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.provenance import (
    CODE_PATHS,
    NO_PART_OF_A_RUN,
    ProvenanceError,
    changed_code,
    code_version,
    data_manifests,
    library_versions,
    manifest_hashes,
    start_provenance,
    utc_now,
)

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A new git repository with one committed file, ``code.py``."""
    folder = tmp_path / "repository"
    folder.mkdir()
    (folder / "code.py").write_text("x = 1\n")
    who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["init", "-q"], ["add", "code.py"], [*who, "commit", "-q", "-m", "first"]):
        subprocess.run(["git", *command], cwd=folder, check=True)
    return folder


# ------------------------------------------------------------------------------------------ code
@needs_git
def test_a_clean_checkout_gives_its_commit(repository: Path) -> None:
    """The full hash, and dirty is False."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository, capture_output=True, text=True, check=True
    ).stdout.strip()
    assert code_version(repository / "code.py") == {"commit": head, "dirty": False}


@needs_git
@pytest.mark.parametrize("name", ["code.py", "new.py"])
def test_a_changed_or_new_file_makes_it_dirty(repository: Path, name: str) -> None:
    """The commit alone would then not be the code that ran."""
    (repository / name).write_text("x = 2\n")
    assert code_version(repository / "code.py")["dirty"] is True


# Written out, and not read from the list, so that a change of the list does not pass unnoticed.
NO_RUN_READS = ("docs", "notebooks", "presentation", "results", "thesis")


def test_the_code_and_its_settings_always_count() -> None:
    """Experiment 1 writes into results/ before Experiment 2 starts; a run reads all the others."""
    assert set(NO_PART_OF_A_RUN) == set(NO_RUN_READS)
    assert set(CODE_PATHS) == {"src/ambagai", "configs", "pyproject.toml", "uv.lock"}


@needs_git
@pytest.mark.parametrize("folder", NO_RUN_READS)
def test_results_and_papers_do_not_make_it_dirty(repository: Path, folder: str) -> None:
    """Experiment 1 writes its results before Experiment 2 starts, from the same code."""
    (repository / folder).mkdir()
    (repository / folder / "new.json").write_text("{}")
    assert code_version(repository / "code.py")["dirty"] is False
    (repository / "configs").mkdir()
    (repository / "configs" / "base.yaml").write_text("fl: {K: 5}")
    assert code_version(repository / "code.py")["dirty"] is True


@needs_git
@pytest.mark.parametrize("file", ["src/ambagai/new.py", "configs/new.yaml", "data/new.json"])
def test_a_new_file_of_the_program_makes_it_dirty(repository: Path, file: str) -> None:
    (repository / file).parent.mkdir(parents=True)
    (repository / file).touch()
    assert code_version(repository / "code.py")["dirty"] is True


def _commit(repository: Path, name: str) -> str:
    """Write one file, commit it and return the commit."""
    path = repository / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(name)
    who = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid"]
    for command in (["add", name], [*who, "commit", "-q", "-m", name]):
        subprocess.run(["git", *command], cwd=repository, check=True)
    return str(code_version(repository / "code.py")["commit"])


@needs_git
def test_only_files_that_can_change_a_run_count_between_commits(repository: Path) -> None:
    """Results that were committed between two experiments are no other code."""
    first = str(code_version(repository / "code.py")["commit"])
    results = _commit(repository, "results/tau.json")
    settings = _commit(repository, "configs/base.yaml")
    assert changed_code(repository / "code.py", first, results) == []
    assert changed_code(repository / "code.py", first, settings) == ["configs/base.yaml"]
    assert changed_code(repository / "code.py", first, "0" * 40) is None


@needs_git
def test_code_outside_git_has_no_commit(repository: Path, tmp_path: Path) -> None:
    """Neither a plain folder nor a file that a repository around it does not track."""
    unknown = {"commit": None, "dirty": None}
    (tmp_path / "loose.py").touch()
    assert code_version(tmp_path / "loose.py") == unknown
    (repository / "copy").mkdir()
    (repository / "copy" / "code.py").touch()
    assert code_version(repository / "copy" / "code.py") == unknown


def test_a_computer_without_git_still_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The commit is recorded as unknown."""
    monkeypatch.setenv("PATH", str(tmp_path))
    assert code_version(Path(__file__)) == {"commit": None, "dirty": None}


@needs_git
def test_the_variables_of_a_git_hook_do_not_mislead(
    repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inside a hook git would otherwise look at the hook's repository."""
    expected = code_version(repository / "code.py")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "elsewhere"))
    assert code_version(repository / "code.py") == expected


# ------------------------------------------------------------------------------------- packages
def test_versions_cover_what_can_change_a_number() -> None:
    """Installed packages have their version and a missing one is null."""
    versions = library_versions()
    assert versions["python"] == platform.python_version()
    for name in ("numpy", "torch", "pandas", "pyarrow"):
        assert versions[name] == metadata.version(name)
    assert "flwr" in versions and "nvflare" in versions


# ----------------------------------------------------------------------------------------- data
def test_manifests_are_recorded_by_their_hash(tmp_path: Path) -> None:
    """SHA-256 of the file, under the manifest's short name."""
    (tmp_path / "manifest.json").write_bytes(b"{}")
    expected = hashlib.sha256(b"{}").hexdigest()
    assert manifest_hashes({"clients": tmp_path / "manifest.json"}) == {"clients": expected}


def test_missing_data_says_what_to_run(tmp_path: Path) -> None:
    """In a fresh clone without the workbooks all three are missing."""
    with pytest.raises(ProvenanceError, match="raw, clients, clients_stage.*data build"):
        manifest_hashes(data_manifests(tmp_path))


# --------------------------------------------------------------------------------------- privacy
def test_the_record_names_no_person_folder_or_computer(tmp_path: Path) -> None:
    """Every text value is checked against this computer's own names and paths."""
    manifest = tmp_path / "manifest.json"
    manifest.write_bytes(b"{}")
    record = start_provenance(ResolvedConfig(), 0, {"clients": manifest}, utc_now())
    # A processor may be called "... w/ Graphics @ 2.10GHz", which is no path and no address.
    record["arithmetic"].pop("processor")  # type: ignore[attr-defined]
    text = json.dumps(record)
    assert str(tmp_path) not in text and str(Path.home()) not in text
    assert "@" not in text and "/" not in text

    def values(node: object) -> list[object]:
        """Every value in a nested record."""
        if isinstance(node, dict):
            return [value for child in node.values() for value in values(child)]
        return [node]

    assert not {platform.node(), getpass.getuser()} & {str(value) for value in values(record)}


def test_the_record_identifies_the_settings() -> None:
    """Condition, hash and seed, with the end still open."""
    config = ResolvedConfig()
    record = start_provenance(config, 4, {}, utc_now())
    assert (record["config_hash"], record["seed"]) == (config.config_hash(), 4)
    assert record["condition_id"] == config.condition_id()
    assert record["ended_at"] is None and record["data_manifests"] == {}
