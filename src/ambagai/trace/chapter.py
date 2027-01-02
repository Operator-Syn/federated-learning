"""Follow every number of a text back to the results (M9, checkpoint CP9).

``ambagai results trace --chapter FILE`` reads a text file, such as the results chapter saved from
the thesis document, and looks for each of its numbers in the tables. A number that is found shows
up with its place, and the ``.meta.json`` there names the runs.

That a number is found says little. The results have so many numbers that nearly every one with up
to three decimals is somewhere in them, so a typing mistake is nearly always found too. What the
command gives is the places, and a person has to compare each of them with its sentence. Only a
number that is in no result is a mistake for certain.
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
        by_chance: which share of the numbers from 0.000 to 0.999 some result has.
    """

    file: str
    numbers: Sequence[TracedNumber]
    left_out: Mapping[str, int] = field(default_factory=dict)
    by_chance: float = 0.0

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


def only_from(outputs: Sequence[Output], tables: Sequence[str]) -> list[Output]:
    """Keep the outputs that a text is about, so that fewer numbers are found by chance.

    Args:
        outputs: every output.
        tables: names such as ``T-exp3``, or places such as ``exp3/tables/T-exp3``; none for all.

    Returns:
        The outputs with one of them.

    Raises:
        ChapterError: when one of the names fits no output.
    """
    fits = {
        name: [
            one
            for one in outputs
            if name in (one.meant_name, f"{one.meant_folder}/{one.meant_name}")
        ]
        for name in tables
    }
    if unknown := [name for name, found in fits.items() if not found]:
        raise ChapterError(
            f"no output is called {', '.join(unknown)}; results/README.md has the names"
        )
    return [one for found in fits.values() for one in found] if tables else list(outputs)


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
    return ChapterResult(path.name, traced, left_out, index.share_found_by_chance())
