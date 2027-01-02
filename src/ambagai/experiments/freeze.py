"""Fix the settings that an experiment chose: ``configs/base.yaml`` and ``docs/decisions.md``.

Ch3 3.4.10 tunes once and then keeps the chosen values "for both approaches and every scenario".
Every experiment starts from ``configs/base.yaml``, so a value that is changed there holds for all.

The file is edited line by line and not written anew, because its comments explain every setting.
The result is read back before anything is saved: only the chosen settings may differ.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import yaml

from ambagai.config.changes import flat_settings
from ambagai.config.loader import build_config, config_dir
from ambagai.experiments.planner import PlanError
from ambagai.logging.events import log_event
from ambagai.logging.whole_files import write_whole

_LOG = logging.getLogger(__name__)

DECISIONS_FILE = Path("docs/decisions.md")

# Settings whose value in base.yaml comes from a run and is no longer the starting value of the
# schema (Table 3.3 of Chapter 3).
FROZEN_BY_RUNS = (
    "features.input_window",
    "model.name",
    "model.mlp.hidden",
    "model.lstm.hidden_size",
    "train.local_epochs",
    "train.lr",
    "timing.median_bandwidth",
    "fl.T",
)

# A setting as `_in_words` writes it: `train.lr: 0.01`
_RECORDED = re.compile(r"`([a-z_A-Z0-9]+(?:\.[a-z_A-Z0-9]+)+): ([^`]+)`")


class FreezeError(PlanError):
    """The settings could not be written. The message says why; no file was changed."""


# ---------------------------------------------------------------------------------------- base.yaml
def _find_line(lines: Sequence[str], key: str) -> int:
    """Find the line of a dotted key in a YAML file with one key per line.

    Args:
        lines: the file.
        key: for example ``model.mlp.hidden``.

    Returns:
        The line's index.

    Raises:
        FreezeError: when the key has no line of its own.
    """
    at, end = -1, len(lines)
    for depth, part in enumerate(key.split(".")):
        start = re.compile(rf"{'  ' * depth}{re.escape(part)}:")
        inside = range(at + 1, end)
        at = next((i for i in inside if start.match(lines[i])), -1)
        if at < 0:
            raise FreezeError(f"{key} has no line of its own in base.yaml")
        # The section ends at the next line that is not indented further.
        deeper = re.compile(rf"{'  ' * (depth + 1)}|\s*(#|$)")
        end = next((i for i in range(at + 1, end) if not deeper.match(lines[i])), end)
    return at


def _with_value(line: str, value: object) -> str:
    """Put another value in a ``key: value  # comment`` line and keep the comment in its column.

    Args:
        line: the line.
        value: the new value.

    Returns:
        The new line.
    """
    match = re.fullmatch(
        r"(?P<key>\s*[\w]+:)\s*(?P<value>[^#]*?)(?P<gap>\s*)(?P<comment>#.*)?", line
    )
    if match is None or not match["value"]:
        raise FreezeError(f"cannot change the line {line.strip()!r} of base.yaml")
    text = f"{match['key']} {json.dumps(value).strip(chr(34))}"
    if match["comment"] is None:
        return text
    column = match.start("comment")
    return f"{text.ljust(column - 1)} {match['comment']}"


def replace_settings(text: str, settings: Mapping[str, object]) -> str:
    """Change some values of ``base.yaml`` and nothing else.

    Args:
        text: the file's text.
        settings: dotted key to new value.

    Returns:
        The new text.

    Raises:
        FreezeError: when a key cannot be changed, or something else would change with it.
        ConfigError: when the new values do not make a valid config.
    """
    lines = text.split("\n")
    for key, value in settings.items():
        at = _find_line(lines, key)
        lines[at] = _with_value(lines[at], value)
    new = "\n".join(lines)
    expected = flat_settings(yaml.safe_load(text)) | dict(settings)
    if flat_settings(yaml.safe_load(new)) != expected:
        raise FreezeError("changing base.yaml would change more than the chosen settings")
    build_config(yaml.safe_load(new), ("base",))
    return new


# ------------------------------------------------------------------------------------- decisions.md
def _in_words(settings: Mapping[str, object]) -> str:
    """Write settings as in ``base.yaml``, each as code."""
    return ", ".join(f"`{key}: {json.dumps(value)}`" for key, value in settings.items())


def decision_entry(
    title: str, settings: Mapping[str, object], evidence: Sequence[str], changed: bool = True
) -> str:
    """Write an entry for ``docs/decisions.md`` in the form of the others.

    Args:
        title: what was decided.
        settings: the settings that are fixed.
        evidence: why, one point per line.
        changed: whether ``base.yaml`` had other values before.

    Returns:
        The entry.
    """
    today = date.today().isoformat()
    return "\n".join(
        [
            f"## {today}: {title}",
            "",
            f"- **Date:** {today}",
            f"- **Decision:** `configs/base.yaml` {'now has' if changed else 'keeps'} "
            f"{_in_words(settings)}.",
            *evidence,
            "",
        ]
    )


def _newest_entry(log: str, title: str) -> str:
    """Return the text of the newest entry with this title, or nothing when there is none."""
    _, found, newest = log.rpartition(f": {title}\n")
    return newest.partition("\n## ")[0] if found else ""


def _is_recorded(log: str, title: str, settings: Mapping[str, object]) -> bool:
    """Whether the newest entry with this title has these settings.

    Args:
        log: the text of ``docs/decisions.md``.
        title: what was decided.
        settings: the settings that are fixed.

    Returns:
        True when nothing new would be written.
    """
    return f" {_in_words(settings)}." in _newest_entry(log, title)


def recorded_settings(log: str, title: str) -> dict[str, object]:
    """Read back which settings the newest entry with a title fixed.

    Args:
        log: the text of ``docs/decisions.md``.
        title: what was decided, ``Experiment.decision_title``.

    Returns:
        Dotted key to value; empty when there is no such entry, or it fixes nothing.
    """
    lines = _newest_entry(log, title).splitlines()
    decision = next((line for line in lines if line.startswith("- **Decision:**")), "")
    return {key: json.loads(value) for key, value in _RECORDED.findall(decision)}


def freeze(title: str, settings: Mapping[str, object], evidence: Sequence[str], root: Path) -> None:
    """Write chosen settings into ``configs/base.yaml`` and the reason into ``docs/decisions.md``.

    A run can also confirm what the file already has. That gets an entry too, but only once, so
    freezing twice adds nothing.

    Args:
        title: what was decided.
        settings: dotted key to value.
        evidence: why, one point per line.
        root: the repository root.

    Raises:
        FreezeError: when the settings cannot be written or are not ones that a run may choose.
    """
    unknown = sorted(set(settings) - set(FROZEN_BY_RUNS))
    if unknown:
        raise FreezeError(f"no experiment may set {', '.join(unknown)}")
    base, decisions = config_dir() / "base.yaml", root / DECISIONS_FILE
    old = base.read_text(encoding="utf-8")
    new = replace_settings(old, settings)
    log = decisions.read_text(encoding="utf-8").rstrip("\n")
    if new == old and _is_recorded(log, title, settings):
        log_event(_LOG, "already_frozen", "base.yaml and the decision log have this choice already")
        return
    entry = decision_entry(title, settings, evidence, changed=new != old)
    # The reason first: a value without one is worse than a reason that is written twice.
    write_whole(decisions, f"{log}\n\n{entry}".encode())
    if new != old:
        write_whole(base, new.encode("utf-8"))
    log_event(
        _LOG,
        "settings_frozen",
        f"{'fixed' if new != old else 'confirmed'} {len(settings)} settings in base.yaml: {title}",
        settings=dict(settings),
        changed=new != old,
    )
