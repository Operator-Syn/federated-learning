"""Check the Mermaid diagrams in the docs: they parse, they stay small and what they name exists.

A diagram is only useful for tracing when every name in it is right, and names change while the
text around them stays. For every ``mermaid`` block under ``docs/`` this reads the lines and says:

  form     a line that is not a box, an arrow, a group or a style, or an arrow to a box that has no
           text (nearly always a typing mistake, which Mermaid draws as an extra box);
  names    a module, folder or file that is not in the repository or in the code, a command that
           ``ambagai`` does not have, a function or setting that is nowhere in the code, and a
           thesis section or equation that Chapter 3 does not have.

The plan's own diagrams (``docs/plan/``) have three more rules, so that all of them look alike:

  size     at most 18 boxes, and at most 36 characters in a line of a box;
  styles   the shared styles for "added later" and "not built yet", word for word;
  index    a link from ``docs/plan/16-traceability.md`` to the heading above the diagram.

It also follows every link between the pages of ``docs/``, down to the heading.

This reads the subset of Mermaid that the docs use and draws nothing. GitHub is the judge of the
picture, so look at a new diagram there, in the light and in the dark theme.

Run from anywhere, standard library only:

    uv run python scripts/check_diagrams.py

Exit status: 0 when nothing is wrong, 1 with one line per problem.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent
PLAN = "docs/plan/"
INDEX = "docs/plan/16-traceability.md"
FROZEN = "docs/literature/snapshots/"  # dated copies, kept as they were
CHAPTER_3 = "thesis/chap3/materials_and_methods_main.tex"

MAX_BOXES = 18
MAX_LINE = 36
# One look for all diagrams of the plan. The colors are readable in both of GitHub's themes.
STYLES = {
    "later": "fill:#fff1c2,stroke:#9a6700,color:#24292f",
    "planned": "stroke-dasharray:5 4",
}

# ------------------------------------------------------------------------- the Mermaid that is used
_KIND = re.compile(r"^(flowchart (?:TB|TD|LR)|stateDiagram-v2)$")
_ID = r"[A-Za-z][A-Za-z0-9_]*"
# A box with its text, in one of the four shapes of the docs: [".."] (["..."]) {"..."} [("...")].
_BOX = rf"({_ID})(?:(?:\[\(|\(\[|\[|\{{)\"([^\"]*)\"(?:\)\]|\]\)|\]|\}}))?"
_ARROW = r"\s*(?:-->|-\.->|---|~~~)(?:\|\"?([^|\"]*)\"?\|)?\s*"
_CHAIN = re.compile(rf"^{_BOX}(?:{_ARROW}{_BOX})*$")
_GROUP = re.compile(rf"^subgraph {_ID}\[\"[^\"]*\"\]$")
_STYLE = re.compile(r"^classDef (\w+) (\S.*)$")
_STYLED = re.compile(rf"^class ({_ID}(?:,{_ID})*) (\w+)$")
_STATE = re.compile(rf"^(\[\*\]|{_ID}) --> (\[\*\]|{_ID})(?:: (.+))?$")
_STATE_TEXT = re.compile(rf"^state \"([^\"]+)\" as ({_ID})$")

# -------------------------------------------------------------------------- the names in the texts
_ENDINGS = "py|md|ya?ml|json|csv|npy|parquet|txt|jsonl|pt|png|xlsx"
_PATH = re.compile(
    rf"(?<![\w/.])\.?[A-Za-z0-9_][\w.-]*(?:/[\w.-]+)*(?:/|\.(?:{_ENDINGS}))(?![\w/])"
)
_COMMAND = re.compile(r"\bambagai((?: [a-z][a-z0-9-]*)+)")
_CODE_WORD = re.compile(r"\b[A-Za-z]+(?:_[A-Za-z0-9]+)+\b")
_NUMBERS = r"((?:3\.\d+(?:\.\d+)?)(?:(?:, | and | to )3\.\d+(?:\.\d+)?)*)"
_SECTIONS = re.compile(rf"\bCh3 {_NUMBERS}")
_EQUATIONS = re.compile(rf"\bEqs? {_NUMBERS}")


@dataclass(frozen=True)
class Diagram:
    """One Mermaid block.

    Attributes:
        page: its file, relative to the repository root, with forward slashes.
        line: the number of the line with the opening fence.
        heading: the text of the heading above it, empty when there is none.
        source: its lines, without the fences.
    """

    page: str
    line: int
    heading: str
    source: tuple[str, ...]

    @property
    def place(self) -> str:
        """Where it is, for a message."""
        return f"{self.page}:{self.line}"


# --------------------------------------------------------------------------------- reading the docs
def find_diagrams(page: str, text: str) -> list[Diagram]:
    """List the Mermaid blocks of a page.

    Args:
        page: the page's path, for the messages.
        text: its content.

    Returns:
        The blocks in order.
    """
    found: list[Diagram] = []
    heading, fence, start, block = "", "", 0, []
    for number, line in enumerate(text.splitlines(), start=1):
        if fence:
            if line.strip() == "```":
                if fence == "```mermaid":
                    found.append(Diagram(page, start, heading, tuple(block)))
                fence = ""
            else:
                block.append(line)
        elif line.startswith("```"):
            fence, start, block = line.strip(), number, []
        elif line.startswith("#"):
            heading = line.lstrip("#").strip()
    return found


def anchor(heading: str) -> str:
    """Return the link target GitHub gives a heading.

    ``Order of work (M4)`` becomes ``order-of-work-m4``: lower case, no punctuation, and a hyphen
    for every space.

    Args:
        heading: the text of the heading.

    Returns:
        The part of a link after ``#``.
    """
    kept = re.sub(r"[^\w\- ]", "", heading.lower())
    return kept.replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Return the link targets of every heading of a page; a repeated one gets ``-1``, ``-2``."""
    targets: set[str] = set()
    outside = re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL)
    for heading in re.findall(r"^#+ +(.+?) *$", outside, flags=re.MULTILINE):
        target = base = anchor(heading)
        repeat = 0
        while target in targets:
            repeat += 1
            target = f"{base}-{repeat}"
        targets.add(target)
    return targets


def links(text: str) -> list[str]:
    """Return the targets of the links of a page that stay inside the repository."""
    outside = re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL)
    targets = re.findall(r"\]\(([^)\s]+)\)", outside)
    return [target for target in targets if not re.match(r"[a-z]+:", target)]


# --------------------------------------------------------------------------- the form of a diagram
def statements(diagram: Diagram) -> list[str]:
    """Return the lines that say something: no blank lines and no comments."""
    lines = (line.strip() for line in diagram.source)
    return [line for line in lines if line and not line.startswith("%%")]


def _flowchart_texts(lines: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Read the lines of a flowchart after the first.

    Args:
        lines: the statements.

    Returns:
        The text of every box that has one, the texts of the arrows, and what is wrong.
    """
    boxes: dict[str, str] = {}
    used: set[str] = set()
    arrows, problems, open_groups = [], [], 0
    for line in lines:
        if _GROUP.match(line):
            open_groups += 1
            boxes[line.split("[")[0].split()[1]] = line.split('"')[1]
        elif line == "end":
            open_groups -= 1
        elif _STYLE.match(line) or line in ("direction LR", "direction TB"):
            continue
        elif styled := _STYLED.match(line):
            used |= set(styled[1].split(","))
        elif _CHAIN.match(line):
            arrows += [text for text in re.findall(r"\|\"?([^|\"]*)\"?\|", line) if text]
            # Without the texts of the arrows, what is left between them are the boxes.
            for name, text in re.findall(_BOX, re.sub(r"\|[^|]*\|", " ", line)):
                used.add(name)
                if text:
                    boxes[name] = text
        else:
            problems.append(f"not a box, an arrow, a group or a style: {line}")
    if open_groups:
        problems.append("a subgraph and its end do not match")
    problems += [f"box {name} has no text" for name in sorted(used - boxes.keys())]
    return boxes, arrows, problems


def _state_texts(lines: list[str]) -> tuple[dict[str, str], list[str], list[str]]:
    """Read the lines of a state diagram after the first; the result is as for a flowchart."""
    boxes, used, arrows, problems = {}, set(), [], []
    for line in lines:
        if named := _STATE_TEXT.match(line):
            boxes[named[2]] = named[1]
        elif moved := _STATE.match(line):
            used |= {moved[1], moved[2]} - {"[*]"}
            arrows += [moved[3]] if moved[3] else []
        elif not _STYLE.match(line) and not _STYLED.match(line) and line != "direction LR":
            problems.append(f"not a state, a change of state or a style: {line}")
    problems += [f"state {name} has no text" for name in sorted(used - boxes.keys())]
    return boxes, arrows, problems


def read_diagram(diagram: Diagram) -> tuple[dict[str, str], list[str], list[str]]:
    """Read a diagram.

    Args:
        diagram: the block.

    Returns:
        The text of every box, the texts of the arrows, and what is wrong with its form.
    """
    lines = statements(diagram)
    if not lines or not _KIND.match(lines[0]):
        first = lines[0] if lines else "nothing"
        return {}, [], [f"starts with {first}, not with flowchart TB, flowchart LR or a state one"]
    read = _state_texts if lines[0].startswith("state") else _flowchart_texts
    return read(lines[1:])


def look_problems(diagram: Diagram, boxes: dict[str, str]) -> Iterator[str]:
    """Say where a diagram of the plan is too big to read or has a look of its own.

    Args:
        diagram: the block.
        boxes: the text of every box.

    Yields:
        One sentence per problem.
    """
    if len(boxes) > MAX_BOXES:
        yield f"{len(boxes)} boxes; split it, {MAX_BOXES} is the most that stays readable"
    for text in boxes.values():
        for line in text.split("<br/>"):
            if len(line) > MAX_LINE:
                yield f"a line of {len(line)} characters, the most is {MAX_LINE}: {line}"
    for line in statements(diagram):
        style = _STYLE.match(line)
        if style and STYLES.get(style[1]) != style[2]:
            yield f"style {style[1]} is not one of the shared ones: {line}"


# -------------------------------------------------------------------- what the diagrams may name
class Names:
    """What exists in a checkout: files, words of the code, commands, sections and equations."""

    def __init__(self, root: Path) -> None:
        """Read nothing yet.

        Args:
            root: the repository root.
        """
        self.root = root

    @cached_property
    def code(self) -> str:
        """The text of every module and config file."""
        files = [*self.root.glob("src/**/*.py"), *self.root.glob("configs/**/*.yaml")]
        return "\n".join(path.read_text(encoding="utf-8") for path in sorted(files))

    @cached_property
    def commands(self) -> set[str]:
        """Every quoted word of the command line and of the list of experiments."""
        files = ("src/ambagai/cli.py", "src/ambagai/experiments/catalog.py")
        texts = [(self.root / name).read_text(encoding="utf-8") for name in files]
        return set(re.findall(r"\"([a-z][a-z0-9-]*)\"", "\n".join(texts)))

    @cached_property
    def sections(self) -> set[str]:
        """The section numbers of Chapter 3, counted from its LaTeX headings."""
        numbers, section, subsection = set(), 0, 0
        for kind in re.findall(r"\\((?:sub)?section)\{", self._chapter):
            section, subsection = (
                (section + 1, 0) if kind == "section" else (section, subsection + 1)
            )
            numbers.add(f"3.{section}.{subsection}" if subsection else f"3.{section}")
        return numbers

    @cached_property
    def equations(self) -> set[str]:
        """The equation numbers of Chapter 3; the text numbers them 3.1, 3.2 and so on."""
        count = self._chapter.count(r"\begin{equation}")
        return {f"3.{number}" for number in range(1, count + 1)}

    @cached_property
    def _chapter(self) -> str:
        """The LaTeX source of Chapter 3."""
        return (self.root / CHAPTER_3).read_text(encoding="utf-8")

    def has_path(self, name: str) -> bool:
        """Say whether a file or folder is in the checkout, or is one that the code writes.

        A module is named from the root or from inside ``src/ambagai/``. A file that a command
        writes is not in a clone, so its name has to stand in the code.

        Args:
            name: the path as the diagram has it.

        Returns:
            True when it is known.
        """
        if any((self.root / start / name).exists() for start in ("", "src/ambagai")):
            return True
        last = name.rstrip("/").rsplit("/", 1)[-1]
        written = re.search(rf"(?<![\w]){re.escape(last)}(?!\w)", self.code) is not None
        return written and not name.endswith(".py")

    def has_word(self, word: str) -> bool:
        """Say whether a function, setting or column occurs in the code.

        ``seed_0`` is an example of ``seed_<k>``, so a number at the end may be any other.
        """
        stem = re.sub(r"_\d+$", "_", word)
        end = "" if stem.endswith("_") else r"\b"
        return re.search(rf"\b{re.escape(stem)}{end}", self.code) is not None


def _listed(pattern: re.Pattern[str], text: str) -> set[str]:
    """Return every number of the lists a pattern finds, such as 3.1 and 3.2 in "Eq 3.1, 3.2"."""
    return {number for found in pattern.findall(text) for number in re.findall(r"[\d.]+\d", found)}


def name_problems(text: str, names: Names) -> Iterator[str]:
    """Say which names in one text of a diagram do not exist.

    Args:
        text: the text of a box or an arrow.
        names: what exists.

    Yields:
        One sentence per unknown name.
    """
    for line in text.split("<br/>"):
        for path in _PATH.findall(line):
            if not names.has_path(path):
                yield f"no file or folder {path}"
        for command in _COMMAND.findall(line):
            unknown = [word for word in command.split() if word not in names.commands]
            if unknown:
                yield f"`ambagai{command}` is no command: {', '.join(unknown)}"
        for word in _CODE_WORD.findall(_PATH.sub(" ", line)):
            if not names.has_word(word):
                yield f"{word} is nowhere in the code"
        for number in sorted(_listed(_SECTIONS, line) - names.sections):
            yield f"Chapter 3 has no section {number}"
        for number in sorted(_listed(_EQUATIONS, line) - names.equations):
            yield f"Chapter 3 has no equation {number}"


# --------------------------------------------------------------------------------- whole pages
def link_problems(root: Path, page: str, text: str) -> Iterator[str]:
    """Say which links of a page lead nowhere.

    Args:
        root: the repository root.
        page: the page's path from the root.
        text: its content.

    Yields:
        One sentence per dead link.
    """
    for link in links(text):
        name, _, heading = unquote(link).partition("#")
        target = (root / page).parent / name if name else root / page
        if not target.exists():
            yield f"{page}: the link {link} leads to no file"
        elif (
            heading
            and target.suffix == ".md"
            and heading not in anchors(target.read_text(encoding="utf-8"))
        ):
            yield f"{page}: the link {link} leads to no heading"


def missing_from_index(diagrams: list[Diagram], index: str) -> Iterator[str]:
    """Say which diagrams of the plan the entry page does not link to.

    Args:
        diagrams: every diagram.
        index: the content of the entry page.

    Yields:
        One sentence per diagram without a link.
    """
    linked = set(links(index))
    for diagram in diagrams:
        if diagram.page.startswith(PLAN) and diagram.page != INDEX:
            link = f"{diagram.page.removeprefix(PLAN)}#{anchor(diagram.heading)}"
            if link not in linked:
                yield f"{diagram.place}: {INDEX} has no link to {link}"


def find_problems(root: Path) -> list[str]:
    """Check every diagram of the docs.

    Args:
        root: the repository root.

    Returns:
        One line per problem, empty when all is well.
    """
    pages = {
        path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(root.glob("docs/**/*.md"))
    }
    diagrams = [found for page, text in pages.items() for found in find_diagrams(page, text)]
    names, problems = Names(root), []
    for diagram in diagrams:
        boxes, arrows, wrong = read_diagram(diagram)
        for text in (*boxes.values(), *arrows):
            wrong += name_problems(text, names)
        if diagram.page.startswith(PLAN):
            wrong += look_problems(diagram, boxes)
        problems += [f"{diagram.place}: {problem}" for problem in wrong]
    for page, text in pages.items():
        if not page.startswith(FROZEN):
            problems += link_problems(root, page, text)
    return [*problems, *missing_from_index(diagrams, pages.get(INDEX, ""))]


def main() -> int:
    """Print every problem.

    Returns:
        The exit status.
    """
    problems = find_problems(REPO_ROOT)
    for problem in problems:
        print(problem)
    print(f"diagrams: {len(problems)} problems" if problems else "diagrams: all names exist")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
