"""What the validation checks have in common (Ch3 3.5.5): rules, a verdict and a place to write.

Each check has a package of its own: :mod:`~ambagai.experiments.check1` compares federated with
centralized training and :mod:`~ambagai.experiments.check2` observed with assigned availability. A
check is a list of :class:`Rule`, each with its limit and what was found, so a report always shows
how close a passed rule was. A check passes only when every rule does.

A check with other settings than those in ``configs/`` is a trial. Its files have ``_trial`` in
their names, so a quick look with fewer scenarios or a wider limit never replaces the real report.

The reports go to ``results/validation/``, which is git-ignored because they have rows per station.
Stations are named by position, 0 to 46, never by id.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ambagai.config.changes import flat_settings
from ambagai.config.loader import load_config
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


# ----------------------------------------------------------------------------------------- trials
def _decides(key: str, check: str) -> bool:
    """Say whether a setting can change the outcome of a check.

    Args:
        key: the setting's dotted name.
        check: the check's name.

    Returns:
        False for how fast a run is or what it logs, and for the limits of the other check.
    """
    section, _, name = key.partition(".")
    if section == "validation":
        return name.startswith(check)
    return section not in ("engine", "log")


def trial_reasons(
    check: str, config: ResolvedConfig, seeds: Sequence[int], usual_seeds: Sequence[int]
) -> list[str]:
    """Say in what a check differs from the one the study needs.

    Args:
        check: the check's name.
        config: the config it runs with.
        seeds: its seeds.
        usual_seeds: the seeds the study needs.

    Returns:
        The names of the changed settings, and ``seeds`` for other seeds. Empty for the real check.
    """
    usual = flat_settings(load_config(experiment=f"validation_{check}").to_dict())
    used = flat_settings(config.to_dict())
    changed = [
        key
        for key in sorted(usual.keys() | used.keys())
        if usual.get(key) != used.get(key) and _decides(key, check)
    ]
    return changed + (["seeds"] if list(seeds) != list(usual_seeds) else [])


def file_stem(check: str, trial: Sequence[str]) -> str:
    """Return the name of a check's files without their ending: ``check2`` or ``check2_trial``."""
    return f"{check}_trial" if trial else check


def trial_sentence(trial: Sequence[str]) -> str:
    """Write what makes a check a trial, as a paragraph of its own, or nothing for the real one."""
    if not trial:
        return ""
    names = ", ".join(f"`{name}`" for name in trial)
    return (
        f"\n**This is a trial, not the result of the study.** Different from the study: {names}.\n"
    )


# ----------------------------------------------------------------------------------- the reports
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
