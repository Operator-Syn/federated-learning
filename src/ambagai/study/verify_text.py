"""Say what the check of the results found, in a few lines."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import PurePosixPath

from ambagai.study.code_versions import CodeVersions
from ambagai.study.extent import covered, not_started
from ambagai.study.verify import Verified

# So many differences are on the screen; the log has all of them.
_ON_SCREEN = 20
# The same for the files that differ between versions of the code.
_FILES_ON_SCREEN = 10


def _about_numbers(found: Verified) -> list[str]:
    """Say how many values were compared and which ones differ."""
    if not found.files:
        return ["nothing could be compared, because no experiment has all of its runs here"]
    values = sum(check.values for check in found.files)
    counted = sum(check.values for check in found.counted)
    lines = [
        f"compared {len(found.files)} files with the runs: {values:,} values, and {counted:,} "
        "numbers once more straight from the run folders"
    ]
    if not found.differences:
        return [*lines, "  all the same"]
    more = len(found.differences) - _ON_SCREEN
    return [
        *lines,
        f"  {len(found.differences)} differences:",
        *(f"  {one}" for one in found.differences[:_ON_SCREEN]),
        *([f"  and {more} more, all in the log"] if more > 0 else []),
    ]


def _about_versions(versions: CodeVersions) -> list[str]:
    """Name the versions of the code with their experiments, and the files that differ."""
    if versions.is_one:
        return []
    files = versions.changed or []
    more = len(files) - _FILES_ON_SCREEN
    return [
        *versions.by_commit,
        *(f"differs: {file}" for file in files[:_FILES_ON_SCREEN]),
        *([f"and {more} more files, all in the log"] if more > 0 else []),
    ]


def _about_origin(found: Verified) -> list[str]:
    """Say whether the runs come from a clean checkout with the frozen settings."""
    origin = found.origin
    if not origin.runs:
        return []
    lines = [
        f"looked at the origin of {origin.runs} runs: "
        + ("a clean checkout, with the frozen settings" if origin.is_clean else "not in order")
    ]
    return [
        *lines,
        *(f"  {doubt}" for doubt in origin.doubts),
        *(f"    {line}" for line in _about_versions(origin.versions)),
        *(f"  to know: {remark}" for remark in origin.remarks),
    ]


def _by_folder(files: Sequence[str]) -> list[str]:
    """Name each folder with how many of some files it has; files at the top have their names."""
    counts = Counter(str(PurePosixPath(file).parent) for file in files)
    top = [f"results/{file}" for file in files if "/" not in file]
    return top + [
        f"results/{folder}/ ({count} files)" for folder, count in counts.items() if folder != "."
    ]


def _about_full_files(found: Verified) -> list[str]:
    """Name the files of full sets that the check of a small version did not look at."""
    if not found.not_looked_at:
        return []
    return [
        "NOT looked at, because these are files of full sets and the runs are a small version:",
        *(f"  {line}" for line in _by_folder(found.not_looked_at)),
    ]


def _about_robustness(found: Verified) -> list[str]:
    """Name the columns that keep the robustness tables from being checked."""
    if not found.robustness_open:
        return []
    return [
        "robustness tables: NOT checked, because these have no numbers:",
        *(f"  {one.name}, {one.progress.value}: {one.why_open}" for one in found.robustness_open),
    ]


def _steps(found: Verified) -> list[str]:
    """Say what to do about what was found."""
    steps = []
    if found.differences:
        steps.append("make the results again with `ambagai results all`, and look at what changes")
    if found.not_checked:
        steps.append("finish the missing runs; `ambagai results all` names them with the command")
    if not found.origin.versions.is_one:
        steps.append(
            'repeat no run yet: docs/run-experiments.md, "When the runs come from different '
            'versions", says how this is settled'
        )
    if not found.origin.is_clean:
        steps.append("don't use these numbers for the thesis before that is settled")
    return steps


def _verdict(found: Verified) -> str:
    """Say whether it passed, and never call a small version a result."""
    if found.numbers_match and not found.origin.is_clean:
        return (
            "the numbers match their runs, but where the runs come from is not in order: "
            "the check did NOT pass"
        )
    if not found.passed:
        return "the check did NOT pass"
    if found.is_small:
        return "passed as a small version only; the full sets are still needed for a result"
    return f"passed: the results of {covered([one.name for one in found.remade])} match their runs"


def describe_verified(found: Verified) -> list[str]:
    """Say everything a person needs to know about the check.

    Args:
        found: what it found.

    Returns:
        The lines for the screen.
    """
    steps: Sequence[str] = _steps(found)
    return [
        *_about_numbers(found),
        *(f"{one.name}: NOT checked, {one.why}" for one in found.not_checked),
        *_about_robustness(found),
        *_about_origin(found),
        *_about_full_files(found),
        *not_started([one.name for one in found.remade]),
        *(["what to do:"] if steps else []),
        *(f"  {step}" for step in steps),
        _verdict(found),
    ]
