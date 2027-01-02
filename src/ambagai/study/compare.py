"""Hold the files in ``results/`` against the same files made again from the runs.

Every file that the runs give has to be there with the same values, and no table or figure may
stand beside them that the runs do not give.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ambagai.study.file_values import UnreadableFileError, Values, is_same, read_values

# The folders in which everything comes from a report. Beside them lie logs and trials.
_ONLY_FROM_REPORTS = ("tables", "figures")
# Longer values, such as a whole drawing, are no help in a message.
_LONGEST_SHOWN = 60


@dataclass(frozen=True)
class Difference:
    """One place at which a stored file does not say what the runs say.

    Attributes:
        file: the file, from the results folder on.
        text: where and how it differs.
    """

    file: str
    text: str

    def __str__(self) -> str:
        """Write it as one line."""
        return f"{self.file}: {self.text}"


@dataclass(frozen=True)
class FileCheck:
    """One file held against the runs.

    Attributes:
        file: the file, from the results folder on.
        values: how many values were compared.
        differences: what is not the same.
    """

    file: str
    values: int = 0
    differences: list[Difference] = field(default_factory=list)


def _shown(value: Any) -> str:
    """Write a value for a message, when it is short enough to help."""
    text = str(value)
    if not isinstance(value, (str, int, float, bool)) or len(text) > _LONGEST_SHOWN:
        return ""
    return repr(text) if isinstance(value, str) else text


def _difference_at(place: str, stored: Values, made: Values) -> str:
    """Say how one place differs."""
    if place not in stored:
        return f"{place}: missing, and the runs give {_shown(made[place]) or 'something'}"
    if place not in made:
        return f"{place}: {_shown(stored[place]) or 'something'}, and the runs give nothing"
    here, there = _shown(stored[place]), _shown(made[place])
    if not (here and there):
        return f"{place} is another one than the runs give"
    return f"{place}: {here}, and the runs give {there}"


def compare_values(file: str, stored: Values, made: Values) -> FileCheck:
    """Compare two readings of one file.

    Args:
        file: its name, for the message.
        stored: what stands in ``results/``.
        made: what the runs give.

    Returns:
        Every place that differs.
    """
    places = list(dict.fromkeys([*made, *stored]))
    wrong = [
        place
        for place in places
        if place not in stored or place not in made or not is_same(stored[place], made[place])
    ]
    found = [Difference(file, _difference_at(place, stored, made)) for place in wrong]
    return FileCheck(file, len(places), found)


def _check_file(file: str, stored: Path, made: Path) -> FileCheck:
    """Compare one stored file with the one made from the runs."""
    path = stored / file
    if not path.is_file():
        return FileCheck(file, differences=[Difference(file, "is missing")])
    try:
        values = read_values(path)
    except UnreadableFileError as error:
        return FileCheck(file, differences=[Difference(file, str(error))])
    return compare_values(file, values, read_values(made / file))


def _left_over(files: Sequence[str], stored: Path) -> list[FileCheck]:
    """Find tables and figures that the runs do not give, in the folders of those they give."""
    folders = {Path(file).parent for file in files if Path(file).parent.name in _ONLY_FROM_REPORTS}
    there = [path for folder in sorted(folders) for path in sorted((stored / folder).glob("*"))]
    extra = [name for path in there if (name := path.relative_to(stored).as_posix()) not in files]
    return [
        FileCheck(name, differences=[Difference(name, "no run gives this file")]) for name in extra
    ]


def compare_folders(stored: Path, made: Path, files: Sequence[str]) -> list[FileCheck]:
    """Compare stored results with those made from the runs.

    Args:
        stored: the folder ``results/``.
        made: the folder that the runs were written into just now.
        files: the files in it to compare, from that folder on.

    Returns:
        One check for every file, and one for every file too many.
    """
    return [*(_check_file(file, stored, made) for file in files), *_left_over(files, stored)]
