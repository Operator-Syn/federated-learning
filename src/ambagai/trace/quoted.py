"""Find the numbers in a text that claim to be a result.

A results chapter also has numbers that are none: years, dates, page numbers, and the numbers of
tables, equations, headings and scenarios. They are left out and counted, so nobody has to go
through them, and the count shows that they were seen.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from decimal import Decimal

_NUMBER = re.compile(
    r"(?<![\w.@])[-\u2212\u2013+]?"  # a sign, also as it is set in a printed text
    r"(?P<digits>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<percent>\s?%|\s(?:percent|per cent)\b)?"
    r"(?![\w@]|\.\d)"
)
_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December|"
    "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
# What a number is when these words stand right before it. The list after "Tables 5.1 and" counts.
_NAMED = (
    "Tables?|Figures?|Figs?\\.|Equations?|Eqs?\\.?|Sections?|Chapters?|Appendix|Appendices|"
    "Experiments?|Exp\\.?|Objectives?|Checks?|Seeds?|Steps?|Weeks?|Lines?|Scenario|pp?\\.|No\\."
)
_BEFORE = {
    "numbers of tables, sections and the like": re.compile(
        rf"\b(?:{_NAMED})\s*\(?(?:[\d.]+[a-z]?\)?\s*(?:,|and|to|or|&|\u2013|-)\s*)*$", re.IGNORECASE
    ),
    "dates": re.compile(rf"\b(?:{_MONTHS})\.?\s+(?:\d{{1,2}},?\s+)?$"),
}
_DATE_AFTER = re.compile(rf"^\s+(?:{_MONTHS})\b")
_YEAR = re.compile(r"(?:19|20)\d{2}")
_HEADING = re.compile(r"^\s*#*\s*\d+(?:\.\d+)*\.?\s+[A-Z]")
_LIST_ITEM = re.compile(r"^\s*\d+[.)]\s*$")
# So much of a line is shown on each side of a number.
_AROUND = 45


@dataclass(frozen=True)
class QuotedNumber:
    """A number as a text has it.

    Attributes:
        text: as it is written, with its sign and percent mark.
        line: in which line, counted from 1.
        around: the words around it.
        value: the number without its sign.
        decimals: how many decimals it is written with.
        is_percent: whether it is a percentage.
    """

    text: str
    line: int
    around: str
    value: Decimal
    decimals: int
    is_percent: bool

    @property
    def is_whole(self) -> bool:
        """Whether it is a plain count, which can be anything from a seed to a station."""
        return not self.decimals and not self.is_percent


def _kind_left_out(line: str, match: re.Match[str]) -> str:
    """Say what a number is when it is no result; empty when it can be one.

    Args:
        line: its line.
        match: the number in it.

    Returns:
        The kind, in the words of the summary.
    """
    before, after, digits = line[: match.start()], line[match.end() :], match["digits"]
    if not before.strip(" #\t") and _HEADING.match(line):
        return "numbers of headings"
    if _LIST_ITEM.match(line[: match.end() + 1]):
        return "numbers of list items"
    for kind, pattern in _BEFORE.items():
        if pattern.search(before):
            return kind
    if _DATE_AFTER.match(after):
        return "dates"
    return "years" if _YEAR.fullmatch(digits) else ""


def _as_quoted(line: str, number: int, match: re.Match[str]) -> QuotedNumber:
    """Describe one number of a line."""
    digits = match["digits"].replace(",", "")
    start, end = max(0, match.start() - _AROUND), match.end() + _AROUND
    return QuotedNumber(
        text=match[0].strip(),
        line=number,
        around=" ".join(line[start:end].split()),
        value=Decimal(digits),
        decimals=len(digits.partition(".")[2]),
        is_percent=match["percent"] is not None,
    )


def numbers_in_line(line: str, number: int = 1) -> list[QuotedNumber]:
    """Read every number of a line, whatever it stands for.

    Args:
        line: the line.
        number: which line of its text it is.

    Returns:
        The numbers, in their order.
    """
    return [_as_quoted(line, number, match) for match in _NUMBER.finditer(line)]


def _numbers(text: str) -> Iterator[tuple[str, QuotedNumber]]:
    """Give every number of a text with what it is when it is no result."""
    for number, line in enumerate(text.splitlines(), start=1):
        for match in _NUMBER.finditer(line):
            yield _kind_left_out(line, match), _as_quoted(line, number, match)


def quoted_numbers(text: str) -> tuple[list[QuotedNumber], Counter[str]]:
    """Find the numbers of a text that can be results.

    Args:
        text: the text.

    Returns:
        The numbers in their order, and how many of each other kind were left out.
    """
    numbers, left_out = [], Counter[str]()
    for kind, number in _numbers(text):
        if kind:
            left_out[kind] += 1
        else:
            numbers.append(number)
    return numbers, left_out
