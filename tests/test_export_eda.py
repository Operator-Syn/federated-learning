"""The EDA export keeps one PDF, and only a finished render replaces it.

The renderers are replaced with small functions, so these tests need no LaTeX and no data.
"""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "export_eda_snapshot.py"
MANILA = timezone(timedelta(hours=8))


@pytest.fixture
def export() -> ModuleType:
    """Load the script as a module; scripts/ is not a package."""
    spec = importlib.util.spec_from_file_location("export_eda_snapshot", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(export: ModuleType, folder: Path) -> int:
    """Run the script on a notebook path, writing to ``folder``."""
    return export.main(["--notebook", "made-up.ipynb", "--out-dir", str(folder)])


def test_a_second_run_replaces_the_first(
    export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two runs leave one PDF, the newer one."""
    renders = iter([b"first", b"second"])
    monkeypatch.setattr(export, "build_pdf", lambda *_, **__: next(renders))
    assert run(export, tmp_path) == 0
    assert run(export, tmp_path) == 0
    assert [path.name for path in tmp_path.iterdir()] == ["made-up.pdf"]
    assert (tmp_path / "made-up.pdf").read_bytes() == b"second"


def test_a_failed_render_keeps_the_old_pdf(
    export: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """When the render fails, the old PDF stays and the message says so."""
    (tmp_path / "made-up.pdf").write_bytes(b"old")

    def fail(*_: object, **__: object) -> bytes:
        """Stand in for a render in which a cell raises."""
        raise RuntimeError("a cell raised")

    monkeypatch.setattr(export, "build_pdf", fail)
    assert run(export, tmp_path) == 1
    assert (tmp_path / "made-up.pdf").read_bytes() == b"old"
    assert "previous PDF is unchanged" in capsys.readouterr().err


def test_a_failed_replace_keeps_the_old_pdf_and_no_temporary_file(
    export: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When the new file cannot be put in place, nothing is left half done."""
    target = tmp_path / "made-up.pdf"
    target.write_bytes(b"old")

    def refuse(*_: object) -> None:
        """Stand in for a system that will not replace an open file."""
        raise PermissionError("the PDF is open in another program")

    monkeypatch.setattr(export.os, "replace", refuse)
    with pytest.raises(PermissionError):
        export.replace_file(target, b"new")
    assert [path.name for path in tmp_path.iterdir()] == ["made-up.pdf"]
    assert target.read_bytes() == b"old"


def test_the_run_line_names_the_date_and_the_commit(export: ModuleType) -> None:
    """The line under the title says when and from which commit, and whether cells ran."""
    when = datetime(2025, 3, 4, 9, 5, tzinfo=MANILA)
    line = export.describe_run(when, "commit abc123", executed=True)
    assert line == "Run on 2025-03-04 at 09:05 (UTC+0800) from commit abc123."
    assert export.describe_run(when, "commit abc123", executed=False).startswith("Rendered without")


@pytest.mark.parametrize(
    ("status", "expected"),
    [("", "commit abc123"), (" M a.py", "commit abc123 with uncommitted changes")],
)
def test_uncommitted_changes_are_named(
    export: ModuleType, monkeypatch: pytest.MonkeyPatch, status: str, expected: str
) -> None:
    """A PDF from edited files says that they were edited."""
    monkeypatch.setattr(
        export, "git_output", lambda *args: "abc123" if args[0] == "rev-parse" else status
    )
    assert export.describe_commit() == expected


def test_a_copy_without_git_history_still_renders(
    export: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without git the commit is called unknown and nothing fails."""
    monkeypatch.setattr(export, "git_output", lambda *_: None)
    assert export.describe_commit() == "an unknown commit"


@pytest.mark.parametrize("title", ["\\maketitle", ""])
def test_the_run_line_is_in_the_document(export: ModuleType, title: str) -> None:
    """The run line and one contents page come before the text, with or without a title."""
    latex = export.add_front_matter(f"\\begin{{document}}\n{title}\nbody", "Run on a day.")
    assert latex.index("\\begin{document}") < latex.index("Run on a day.") < latex.index("body")
    assert latex.count("\\tableofcontents") == 1


def test_the_page_style_is_in_the_preamble(export: ModuleType) -> None:
    """The layout settings come before the document starts."""
    latex = export.add_page_style("\\documentclass{article}\n\\begin{document}\nbody")
    assert latex.index("longtable") < latex.index("\\begin{document}")


def test_a_missing_program_is_named(export: ModuleType, tmp_path: Path) -> None:
    """The error names a program that is not installed."""
    with pytest.raises(RuntimeError, match="no-such-program is not installed"):
        export.run_tool(["no-such-program"], cwd=tmp_path)
