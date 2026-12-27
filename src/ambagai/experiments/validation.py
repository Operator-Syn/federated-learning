"""What the validation checks have in common (Ch3 3.5.5): rules, a verdict and a place to write.

Each check has modules of its own: ``check2_*`` compares observed with assigned availability. A
check is a list of :class:`Rule`, each with its limit and what was found, so a report always shows
how close a passed rule was. A check passes only when every rule does.

The reports go to ``results/validation/``, which is git-ignored because they have rows per station.
Stations are named by position, 0 to 46, never by id.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ambagai.config.schema import ResolvedConfig
from ambagai.logging.events import log_event
from ambagai.logging.whole_files import write_whole

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Rule:
    """One pass rule of a check, with its outcome.

    Attributes:
        name: what is compared, as a short sentence.
        limit: what is accepted.
        found: what was measured, the worst case first.
        passed: whether it is accepted.
    """

    name: str
    limit: str
    found: str
    passed: bool


@dataclass(frozen=True)
class CheckResult:
    """The outcome of one validation check.

    Attributes:
        check: its name, for example ``check2``.
        rules: every rule with its outcome.
        files: what was written, the report first.
    """

    check: str
    rules: tuple[Rule, ...]
    files: tuple[Path, ...]

    @property
    def passed(self) -> bool:
        """Whether every rule passed."""
        return all(rule.passed for rule in self.rules)


def validation_folder(root: Path) -> Path:
    """Return where the reports go.

    Args:
        root: the repository root.

    Returns:
        ``<root>/results/validation``.
    """
    return root / "results" / "validation"


def verdict_word(passed: bool) -> str:
    """Return ``passed`` or ``FAILED``, in capitals so that a failure is not overlooked."""
    return "passed" if passed else "FAILED"


def rules_table(rules: Sequence[Rule]) -> str:
    """Write the rules as a Markdown table.

    Args:
        rules: the rules with their outcomes.

    Returns:
        One row per rule.
    """
    rows = [(rule.name, rule.limit, rule.found, verdict_word(rule.passed)) for rule in rules]
    return pd.DataFrame(rows, columns=["Rule", "Limit", "Found", "Result"]).to_markdown(index=False)


def write_report(path: Path, text: str) -> Path:
    """Write a report with the same bytes on every system.

    Args:
        path: the file; its folder is created when needed.
        text: the content.

    Returns:
        ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    write_whole(path, text.encode("utf-8"))
    return path


def log_check_start(check: str, config: ResolvedConfig, facts: Mapping[str, object]) -> None:
    """Log the limits a check judges by, because they are not part of any run's config hash.

    Args:
        check: the check's name.
        config: the resolved config.
        facts: what else decides the outcome, such as the seeds.
    """
    log_event(
        _LOG,
        "validation_started",
        f"validation {check} started",
        check=check,
        limits=config.validation.model_dump(),
        inputs=dict(facts),
    )


def log_check_end(result: CheckResult) -> None:
    """Log every rule and the verdict; a failed check is a warning, because it needs a look.

    Args:
        result: the finished check.
    """
    failed = [rule.name for rule in result.rules if not rule.passed]
    log_event(
        _LOG,
        "validation_finished",
        f"validation {result.check} {verdict_word(result.passed)}"
        + (f": {'; '.join(failed)}" if failed else ""),
        level=logging.INFO if result.passed else logging.WARNING,
        check=result.check,
        passed=result.passed,
        rules=[vars(rule) for rule in result.rules],
        files=[path.name for path in result.files],
    )
