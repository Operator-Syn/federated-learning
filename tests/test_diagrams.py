"""The diagrams in the docs name only what exists, and the checker notices when they do not."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from scripts.check_diagrams import (
    REPO_ROOT,
    STYLES,
    Diagram,
    Names,
    anchor,
    anchors,
    find_diagrams,
    find_problems,
    link_problems,
    look_problems,
    missing_from_index,
    name_problems,
    read_diagram,
)

NAMES = Names(REPO_ROOT)


def diagram(*lines: str, page: str = "docs/plan/09-fl-engine.md") -> Diagram:
    """Make a diagram from its lines."""
    return Diagram(page, 1, "Two engines, one result", lines)


def test_the_docs_have_no_wrong_diagram() -> None:
    assert find_problems(REPO_ROOT) == []


# ---------------------------------------------------------------------------------- the form
def test_a_flowchart_is_read_with_every_shape_and_arrow() -> None:
    boxes, arrows, problems = read_diagram(
        diagram(
            '%%{init: {"flowchart": {"wrappingWidth": 300}}}%%',
            "flowchart TB",
            '    A["first"] -->|"yes, or no"| B(["second"])',
            '    C{"third?"}',
            '    subgraph G["a group"]',
            '    D[("fourth")]',
            "    end",
            "    B --> C --> D",
            f"    classDef later {STYLES['later']}",
            "    class A,B later",
        )
    )
    assert boxes == {
        "A": "first", "B": "second", "C": "third?", "D": "fourth", "G": "a group",
    }  # fmt: skip
    assert arrows == ["yes, or no"]
    assert problems == []


def test_a_state_diagram_is_read() -> None:
    boxes, arrows, problems = read_diagram(
        diagram("stateDiagram-v2", 'state "Online" as ON', "[*] --> ON: 0.5", "ON --> ON: stays")
    )
    assert (boxes, arrows, problems) == ({"ON": "Online"}, ["0.5", "stays"], [])


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (("graph LR", 'A["a"]'), "starts with graph LR"),
        ((), "starts with nothing"),
        (("flowchart TB", 'A["a"]', "A --> B"), "box B has no text"),
        (("flowchart TB", 'A["a"', "A --> A"), "not a box"),
        (("flowchart TB", 'A["a"] -> A'), "not a box"),
        (("flowchart TB", 'A["a"]', "class Z later"), "box Z has no text"),
        (("flowchart TB", 'subgraph G["g"]', 'A["a"]'), "do not match"),
        (("stateDiagram-v2", "[*] --> ON"), "state ON has no text"),
        (("stateDiagram-v2", "ON -> OFF"), "not a state"),
    ],
)
def test_a_mistake_in_the_form_is_noticed(lines: tuple[str, ...], expected: str) -> None:
    assert any(expected in problem for problem in read_diagram(diagram(*lines))[2])


# --------------------------------------------------------------------------------- the names
@pytest.mark.parametrize(
    "text",
    [
        "Read every block<br/>data/ingest.py",
        "src/ambagai/cli.py",
        "engine/flower/",
        "docs/mechanism_review.md",
        "summary.json, rounds.parquet",
        "Its sidecar file: .meta.json",
        "results/validation/check2.md",
        "ambagai data build",
        "ambagai exp exp1",
        "open_round, unfinished_seed_0",
        "Ch3 3.4.1 to 3.4.5 and 3.5",
        "Eq 3.15, 3.16",
        "0.7 to 1.5 x M, 3.9 standard errors",
    ],
)
def test_a_right_name_passes(text: str) -> None:
    assert list(name_problems(text, NAMES)) == []


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("data/ingests.py", "no file or folder data/ingests.py"),
        ("engine/flour/", "no file or folder engine/flour/"),
        ("roundz.parquet", "no file or folder roundz.parquet"),
        ("ambagai exp exp9", "is no command: exp9"),
        ("open_the_round", "open_the_round is nowhere in the code"),
        ("Ch3 3.4.11", "no section 3.4.11"),
        ("Ch3 3.4.1 and 3.7", "no section 3.7"),
        ("Eq 3.6, 3.21", "no equation 3.21"),
    ],
)
def test_a_wrong_name_is_noticed(text: str, expected: str) -> None:
    assert any(expected in problem for problem in name_problems(text, NAMES))


# ----------------------------------------------------------------------- the look, index and links
def test_a_diagram_that_is_too_big_or_looks_different_is_noticed() -> None:
    boxes = {f"B{number}": "text" for number in range(19)} | {"LONG": "x" * 37}
    problems = list(look_problems(diagram("flowchart TB", "classDef later fill:#fff"), boxes))
    assert len(problems) == 3
    assert re.search("20 boxes.*37 characters.*style later", " ".join(problems))


def test_a_diagram_without_a_link_from_the_entry_page_is_noticed() -> None:
    found = [diagram("flowchart TB")]
    link = "[engines](09-fl-engine.md#two-engines-one-result)"
    assert list(missing_from_index(found, link)) == []
    assert len(list(missing_from_index(found, "no link"))) == 1


def test_headings_get_the_link_targets_of_github() -> None:
    assert anchor("2026-12-26: `ambagai run` built (M3, issue #71)") == (
        "2026-12-26-ambagai-run-built-m3-issue-71"
    )
    assert anchors("# One\n\n## Two\n\n```\n# not a heading\n```\n\n## Two\n") == {
        "one", "two", "two-1",
    }  # fmt: skip


def test_a_dead_link_is_noticed(tmp_path: Path) -> None:
    (tmp_path / "other.md").write_text("# There\n", encoding="utf-8")
    text = "[a](other.md#there) [b](other.md#gone) [c](gone.md) [d](https://example.com) [e](#gone)"
    (tmp_path / "page.md").write_text(text, encoding="utf-8")
    problems = list(link_problems(tmp_path, "page.md", text))
    assert [problem.split("the link ")[1] for problem in problems] == [
        "other.md#gone leads to no heading",
        "gone.md leads to no file",
        "#gone leads to no heading",
    ]


def test_only_mermaid_blocks_are_read_and_the_heading_above_is_known() -> None:
    text = "# A\n\n```\nflowchart\n```\n\n## B\n\n```mermaid\nflowchart TB\n```\n"
    (found,) = find_diagrams("docs/x.md", text)
    assert (found.line, found.heading, found.source) == (9, "B", ("flowchart TB",))
