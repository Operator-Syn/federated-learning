"""Read ``results/README.md``, the guide that says what every table and figure is for (T-REP-04).

The guide is written for people and has one table below the heading of each research question. The
trace check reads the same tables, so an output that the guide forgets is found, and so is a row
whose output does not exist.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

from ambagai.trace.outputs import Output

GUIDE_FILE = "README.md"
# The headings of the guide's tables, in their order.
COLUMNS = ("Output", "Folder", "Shows", "Measure, Chapter 3", "Runs and settings", "Command")
_HEADING = "## "
# ``results all`` does what ``results report`` does for one experiment, for all of them.
_FROM_RUNS, _ALL_AGAIN = "ambagai results ", "ambagai results all"


class GuideError(ValueError):
    """The guide cannot be read. The message says what is wrong."""


@dataclass(frozen=True)
class GuideRow:
    """One output in the guide.

    Attributes:
        question: the heading above its table: the research question and the objective.
        output: its name, for example ``T-exp1``.
        folder: where it lies, from ``results/`` on; ``sensitivity_*/tables`` stands for several.
        shows: what it shows.
        measure: the measure and the section of Chapter 3.
        origin: the runs and the settings behind it.
        command: what makes it.
    """

    question: str
    output: str
    folder: str
    shows: str
    measure: str
    origin: str
    command: str

    def is_about(self, output: Output) -> bool:
        """Whether an output is the one of this row, also when it is a trial of it."""
        return self.output == output.meant_name and fnmatchcase(output.meant_folder, self.folder)


def _cells(line: str) -> list[str]:
    """Split a row of a Markdown table into its cells."""
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def _plain(cell: str) -> str:
    """Take the code marks off a name."""
    return cell.replace("`", "")


def _as_row(question: str, cells: Sequence[str]) -> GuideRow:
    """Make a row of the guide from its cells.

    Args:
        question: the heading above the table.
        cells: the cells.

    Returns:
        The row.

    Raises:
        GuideError: when there are not as many cells as columns, or one is empty.
    """
    if len(cells) != len(COLUMNS) or not all(cells):
        raise GuideError(
            f"{GUIDE_FILE}: the row {' | '.join(cells)} needs {len(COLUMNS)} filled cells"
        )
    output, folder, shows, measure, origin, command = cells
    return GuideRow(
        question=question,
        output=_plain(output),
        folder=_plain(folder).rstrip("/") or ".",
        shows=shows,
        measure=measure,
        origin=origin,
        command=_plain(command),
    )


def _rows(text: str) -> Iterator[GuideRow]:
    """Read every row of every table that has the guide's columns."""
    question, inside = "", False
    for line in text.splitlines():
        if line.startswith(_HEADING):
            question = line.removeprefix(_HEADING).strip()
        if not line.startswith("|"):
            inside = False
            continue
        cells = _cells(line)
        if tuple(cells) == COLUMNS:
            inside = True
        elif inside and set("".join(cells)) - set("-: "):
            yield _as_row(question, cells)


def read_guide(results: Path) -> list[GuideRow]:
    """Read the guide of a results folder.

    Args:
        results: the folder ``results/``.

    Returns:
        Its rows, in the order of the guide.

    Raises:
        GuideError: when it is missing or damaged, holds no table with the right columns, or has a
            row that is not filled.
    """
    path = results / GUIDE_FILE
    if not path.is_file():
        raise GuideError(f"{path} is missing, so nothing says what the results are for")
    try:
        rows = list(_rows(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError) as error:
        raise GuideError(f"{path} cannot be read ({error!r})") from error
    if not rows:
        raise GuideError(f"{path} has no table with the columns {', '.join(COLUMNS)}")
    return rows


def commands_of(rows: Sequence[GuideRow]) -> list[str]:
    """Name the commands that make some outputs again, each once.

    Args:
        rows: their rows in the guide.

    Returns:
        The commands. One line makes every output that comes from finished runs of an experiment.
    """
    return list(
        dict.fromkeys(
            _ALL_AGAIN if row.command.startswith(_FROM_RUNS) else row.command for row in rows
        )
    )


def find_row(rows: Sequence[GuideRow], output: Output) -> GuideRow | None:
    """Find the row of an output.

    Args:
        rows: the guide.
        output: the output.

    Returns:
        Its row, or None when the guide does not have it.
    """
    return next((row for row in rows if row.is_about(output)), None)


def rows_without_output(rows: Sequence[GuideRow], outputs: Sequence[Output]) -> list[GuideRow]:
    """List the rows whose output is not there yet.

    Args:
        rows: the guide.
        outputs: every output that was found.

    Returns:
        The rows, in the order of the guide.
    """
    return [row for row in rows if not any(row.is_about(one) for one in outputs)]


def by_question(rows: Sequence[GuideRow]) -> Mapping[str, list[GuideRow]]:
    """Group the rows by the heading they stand below.

    Args:
        rows: the guide.

    Returns:
        Each heading with its rows, in the order of the guide.
    """
    groups: dict[str, list[GuideRow]] = {}
    for row in rows:
        groups.setdefault(row.question, []).append(row)
    return groups
