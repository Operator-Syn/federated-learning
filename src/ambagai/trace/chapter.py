"""Follow every number of a text back to the results (M9, checkpoint CP9).

``ambagai results trace --chapter FILE`` reads a text file, such as the results chapter saved from
the thesis document, and looks for each of its numbers in the tables. A number that is found shows
up with its place, and the ``.meta.json`` there names the runs. Finding it proves that the results
have such a number, and not that the sentence uses it rightly, so a person compares the two.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ambagai.config.loader import load_config
from ambagai.trace.outputs import Output
from ambagai.trace.places import Place, PlaceIndex, places_in_results, places_in_settings
from ambagai.trace.quoted import QuotedNumber, quoted_numbers


class ChapterError(ValueError):
    """The text cannot be read. The message says what to do."""


@dataclass(frozen=True)
class TracedNumber:
    """A number of a text with the places in the results that have it.

    Attributes:
        number: the number.
        places: the places; empty when no result has it.
    """

    number: QuotedNumber
    places: Sequence[Place] = ()


@dataclass(frozen=True)
class ChapterResult:
    """What was found out about a text.

    Attributes:
        file: its name.
        numbers: every number that can be a result.
        left_out: how many numbers are something else, by what they are.
    """

    file: str
    numbers: Sequence[TracedNumber]
    left_out: Mapping[str, int] = field(default_factory=dict)

    @property
    def found(self) -> list[TracedNumber]:
        """The numbers that some result has."""
        return [one for one in self.numbers if one.places]

    @property
    def not_found(self) -> list[TracedNumber]:
        """The numbers with decimals or a percent mark that no result has."""
        return [one for one in self.numbers if not one.places and not one.number.is_whole]

    @property
    def by_hand(self) -> list[TracedNumber]:
        """The whole numbers that no result has. They can count anything, such as chapters."""
        return [one for one in self.numbers if not one.places and one.number.is_whole]


def read_chapter(path: Path) -> str:
    """Read a text file.

    Args:
        path: the file.

    Returns:
        Its text.

    Raises:
        ChapterError: when it is missing or no plain text.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise ChapterError(f"{path} cannot be read: {error.strerror}") from error
    except UnicodeDecodeError:
        text = "\0"
    if "\0" in text:
        raise ChapterError(
            f"{path.name} is no plain text. In Google Docs: File, Download, Plain text (.txt)"
        )
    return text


def trace_chapter(path: Path, results: Path, outputs: Sequence[Output]) -> ChapterResult:
    """Look for every number of a text in the results and the settings.

    Args:
        path: the text file.
        results: the folder ``results/``.
        outputs: the outputs to look in.

    Returns:
        Every number with its places.

    Raises:
        ChapterError: when the text cannot be read.
        UnreadableFileError: when a result file is damaged.
    """
    numbers, left_out = quoted_numbers(read_chapter(path))
    known = [*places_in_results(results, outputs), *places_in_settings(load_config().to_dict())]
    index = PlaceIndex(known)
    traced = [TracedNumber(number, index.find(number)) for number in numbers]
    return ChapterResult(path.name, traced, left_out)
