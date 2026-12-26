"""The cleaning log: recorded checks, their statuses and the Markdown and JSON writers.

A check either compares a found value with an expected value (``PASS`` or ``FAIL``), only
records a finding (``INFO``, no expected value), or is an assertion that does not apply to this
config (``SKIP``). The log keeps every check in the order it ran, including checks that found
nothing, and ``CheckLog.raise_if_failed`` stops the build when any assertion failed (agent
rule 7).

This module only holds and writes the log. What is expected lives in ``ambagai.data.expected``
and which checks run lives in ``ambagai.data.checks``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = ["FAIL", "INFO", "PASS", "SKIP", "Check", "CheckLog", "DataCheckError"]

# the four statuses, as written in the logs
PASS, FAIL, INFO, SKIP = "pass", "fail", "info", "skipped"


class DataCheckError(RuntimeError):
    """At least one expected count did not match; the message lists every failure."""


@dataclass
class Check:
    """One check: what was looked for, what was expected and what was found.

    Attributes:
        stage: Build stage the check belongs to (``ingest``, ``window``, ``labels`` and so on).
        name: Short description of what was counted or compared.
        expected: Reference value, or None for a finding that is only recorded.
        found: Value computed from this build, or None for a skipped assertion.
        status: One of ``PASS``, ``FAIL``, ``INFO`` or ``SKIP``.
        source: Where the expected value comes from (plan section, Ch3 table, reference file).
        note: Free-text remark, or the reason an assertion was skipped.
    """

    stage: str
    name: str
    expected: object
    found: object
    status: str
    source: str = ""
    note: str = ""


@dataclass
class CheckLog:
    """The cleaning log: every check of a build, in order.

    Attributes:
        checks: The recorded checks in the order they ran.
    """

    checks: list[Check] = field(default_factory=list)

    def expect(
        self,
        stage: str,
        name: str,
        expected: object,
        found: object,
        source: str = "",
        compare: Callable[[object, object], bool] | None = None,
        note: str = "",
    ) -> Check:
        """Record an assertion that passes when ``found`` matches ``expected``.

        Args:
            stage: Build stage of the check.
            name: What was counted or compared.
            expected: Reference value.
            found: Value from this build.
            source: Where the reference value comes from.
            compare: ``compare(expected, found)`` returns True on a match; equality when None.
            note: Free-text remark.

        Returns:
            The recorded check, with status ``PASS`` or ``FAIL``.
        """
        same = compare(expected, found) if compare else expected == found
        check = Check(stage, name, expected, found, PASS if same else FAIL, source, note)
        self.checks.append(check)
        return check

    def info(self, stage: str, name: str, found: object, note: str = "") -> Check:
        """Record a finding with no expected value (it still appears when it is empty).

        Args:
            stage: Build stage of the finding.
            name: What was looked at.
            found: What was found (an empty list or dict when nothing was found).
            note: Free-text remark.

        Returns:
            The recorded check, with status ``INFO``.
        """
        check = Check(stage, name, None, found, INFO, "", note)
        self.checks.append(check)
        return check

    def skip(self, stage: str, name: str, expected: object, why: str, source: str = "") -> Check:
        """Record an assertion that does not apply to this config.

        Args:
            stage: Build stage of the check.
            name: What would have been compared.
            expected: The reference value that was not checked.
            why: Reason the assertion does not apply (stored as the note).
            source: Where the reference value comes from.

        Returns:
            The recorded check, with status ``SKIP`` and no found value.
        """
        check = Check(stage, name, expected, None, SKIP, source, why)
        self.checks.append(check)
        return check

    @property
    def failures(self) -> list[Check]:
        """The failed assertions, in the order they were recorded."""
        return [c for c in self.checks if c.status == FAIL]

    def raise_if_failed(self) -> None:
        """Stop the build when any assertion failed.

        Raises:
            DataCheckError: At least one check failed; the message gives the number of failures
                and one line per failure with its stage, name, expected and found value.
        """
        if self.failures:
            lines = [_failure_line(c) for c in self.failures]
            raise DataCheckError(
                f"{len(lines)} data check(s) failed (see the cleaning log):\n" + "\n".join(lines)
            )

    def counts(self) -> dict[str, int]:
        """Number of checks per status.

        Returns:
            A dict with the keys ``PASS``, ``FAIL``, ``INFO`` and ``SKIP`` (always all four, in
            that order, so the JSON log has a fixed shape).
        """
        out = {PASS: 0, FAIL: 0, INFO: 0, SKIP: 0}
        for check in self.checks:
            out[check.status] += 1
        return out

    def to_json(self, path: Path) -> None:
        """Write the log as JSON: the status counts and every check as a dict.

        Tuples become lists, and values that JSON cannot hold (numpy scalars, for example) are
        written through ``str``.

        Args:
            path: File to write (``cleaning_log.json``).
        """
        payload = {"counts": self.counts(), "checks": [asdict(c) for c in self.checks]}
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n")

    def to_markdown(self, path: Path) -> None:
        """Write the log as a Markdown page: a one-line summary and a table of every check.

        Args:
            path: File to write (``cleaning_log.md``).
        """
        lines = [*_markdown_header(self.counts()), *(_markdown_row(c) for c in self.checks)]
        path.write_text("\n".join(lines) + "\n")


def _failure_line(check: Check) -> str:
    """One line of the failure message: ``stage: name: expected X, found Y``."""
    return f"{check.stage}: {check.name}: expected {check.expected}, found {check.found}"


def _markdown_header(counts: dict[str, int]) -> list[str]:
    """Title, summary sentence and table header of the Markdown log.

    Args:
        counts: Number of checks per status, from ``CheckLog.counts``.

    Returns:
        The lines that come before the first table row.
    """
    return [
        "# Data build cleaning log",
        "",
        f"{counts[PASS]} checks passed, {counts[FAIL]} failed, {counts[INFO]} findings "
        f"recorded and {counts[SKIP]} skipped. Every check is listed, including the ones "
        "that found nothing.",
        "",
        "| stage | check | expected | found | status | source | note |",
        "|---|---|---|---|---|---|---|",
    ]


def _markdown_row(check: Check) -> str:
    """One table row of the Markdown log.

    A ``|`` inside a cell would end the cell early, so it is written as ``/``.

    Args:
        check: The check to show.

    Returns:
        The row, starting and ending with ``|``.
    """
    cells = [
        check.stage,
        check.name,
        _fmt(check.expected),
        _fmt(check.found),
        check.status,
        check.source,
        check.note,
    ]
    return "| " + " | ".join(cell.replace("|", "/") for cell in cells) + " |"


def _fmt(value: object) -> str:
    """Format a value for a Markdown cell.

    None becomes an empty cell. A float is written with at most four decimals and no trailing
    zeros, so 0.878 stays ``0.878``, 71.1 is ``71.1`` and 2.0 is ``2``. Anything else goes
    through ``str``.

    Args:
        value: The expected or found value of a check.

    Returns:
        The cell text.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)
