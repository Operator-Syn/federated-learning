#!/usr/bin/env python3
"""Check that the onboarding repository map still matches the checkout. Read-only, stdlib only.

What it checks, in order:

  scope      The workspace is the project: pyproject.toml names AmbagAI. Anything else exits 2,
             so a wrong working directory is never reported as a broken map.
  paths      Every path written in a code span of the map exists. Globs must match something.
             Folders the project creates on first run are allowed and never checked.
  coverage   Every tracked file a rule requires is indexed: by its own path, or by a folder span
             where the rule allows one. A glob span satisfies coverage for everything it matches,
             so a folder is cited with a trailing slash and never as a tree-wide pattern.
  targets    Every ``make <target>`` named in the map exists in a Makefile in this repository. The
             map routes a reader by target name, so a renamed target misroutes them silently.
  ignored    No source, script or document file sits on disk ignored and untracked: a clone would
             not have it, yet every local check passes.
  skill      Files that SKILL.md points at inside the skill folder exist.

Untracked files that a coverage rule would require are listed as NOTE lines. They do not fail the
check, because they are not in the baseline yet; index them when they are committed.

Usage:
    python3 -B check_repository_map.py                 # root found from this file's location
    python3 -B check_repository_map.py --root PATH     # PATH is the git root
    python3 -B check_repository_map.py --map FILE      # check another map file

Exit status: 0 clean, 1 the map is out of date, 2 wrong workspace or unusable arguments.
"""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

# ---- CONFIGURE --------------------------------------------------------------------------------
PROJECT_NAME = "AmbagAI"  # the name pyproject.toml declares; scope fails until it matches
PROJECT_DIR = "."  # folder that holds MANIFEST, relative to the git root ("." when it is the root)
MANIFEST = "pyproject.toml"  # file that names the project
NAME_PATTERN = r'^name\s*=\s*"{name}"\s*$'
# Folders the project creates on first use. A map may name them; they need not exist in a clone.
LOCAL_ONLY = (".git/", ".venv/", "runs/", "data/", "data/reference/", "results/")
# Trees where an ignored file on disk is a defect (relative to PROJECT_DIR).
CHECKED_TREES = ("src/", "scripts/", "tests/", "docs/")
# Ignored paths that are not defects: editor configuration and LaTeX build outputs. The repository
# ignores them on purpose and a clone regenerates them, so they are not source that went missing.
IGNORED_OK = ("docs/.obsidian/", "docs/spec/technical-spec.")
# Paths the map names because they are absent. The map's boundary section depends on that, so the
# check is inverted: if one of these appears, the boundary is stale and the map must be updated.
ABSENT_ON_PURPOSE = (
    "src/ambagai_eda/federation/",
    "src/ambagai_eda/evaluation/",
    "src/ambagai_eda/figures.py",
)
# Makefiles whose targets a map may name.
MAKE_TARGET_SOURCES = ("Makefile", "docs/spec/Makefile")
# -----------------------------------------------------------------------------------------------

PREFIX = "" if PROJECT_DIR in ("", ".") else PROJECT_DIR.strip("/") + "/"
# A bare name (no slash) counts as a path only with one of these suffixes.
BARE_PATH_SUFFIXES = (
    ".md",
    ".toml",
    ".lock",
    ".json",
    ".yaml",
    ".yml",
    ".txt",
    ".csv",
    ".tex",
    ".ipynb",
)
SPAN = re.compile(r"`([^`\n]+)`")
PATH_CHARS = re.compile(r"^[A-Za-z0-9_./*-]+$")
# A name such as .gitignore or .python-version has no slash and no suffix, but is still a path.
DOTFILE = re.compile(r"\.[A-Za-z0-9_-]+")
TARGET_RULE = re.compile(r"^([A-Za-z][\w-]*):")
TARGET_PHONY = re.compile(r"^\.PHONY:\s*(.+)$")
TARGET_MENTION = re.compile(r"\bmake(?:\s+-C\s+\S+)?\s+([A-Za-z][\w-]*)")
DEBRIS = (
    "__pycache__/",
    ".pyc",
    ".pytest_cache/",
    ".ruff_cache/",
    ".mypy_cache/",
    ".ipynb_checkpoints/",
)


class Rule(NamedTuple):
    """One coverage rule: files it requires, and whether a folder span may stand in for each."""

    name: str
    match: Callable[[str], bool]
    folder_ok: bool


def tree(
    prefix: str, suffixes: tuple[str, ...] = (), depth_min: int = 0, depth_max: int | None = None
) -> Callable[[str], bool]:
    """Predicate for files under PROJECT_DIR/prefix; depth 0 is directly inside it."""
    base = PREFIX + prefix

    def match(path: str) -> bool:
        if not path.startswith(base) or (suffixes and not path.endswith(suffixes)):
            return False
        depth = path[len(base) :].count("/")
        return depth >= depth_min and (depth_max is None or depth <= depth_max)

    return match


def names(*files: str) -> Callable[[str], bool]:
    """Predicate for exact files, relative to the git root."""
    return lambda path: path in set(files)


def rules() -> list[Rule]:
    """Coverage rules, derived from this repository's layout.

    AGENTS.md is the standing instruction file; the READMEs are the governing documents and are
    covered below. tests/ is covered by one folder span, like scripts/; its suite is described by
    the tests row in the repository map and runs under `make test`.
    """
    return [
        Rule("instructions", names(PREFIX + "AGENTS.md"), False),
        Rule(
            "READMEs",
            names(
                PREFIX + "README.md",
                PREFIX + "docs/README.md",
                PREFIX + "docs/spec/README.md",
                PREFIX + "notebooks/README.md",
                PREFIX + "scripts/README.md",
            ),
            False,
        ),
        Rule(
            "build inputs",
            names(
                PREFIX + MANIFEST,
                PREFIX + "uv.lock",
                PREFIX + ".python-version",
                PREFIX + ".gitignore",
            ),
            False,
        ),
        Rule("documents", tree("docs/", (".md",)), False),
        Rule("source modules", tree("src/", (".py",)), False),
        Rule("tests", tree("tests/", (".py",)), True),
        # scripts/ is covered by one folder span: every script is documented row by row in
        # scripts/README.md, and duplicating that table here would be a second copy to keep true.
        Rule("scripts", tree("scripts/"), True),
        # The specification's sections are a numbered series that the paper cites by number.
        Rule("spec sections", tree("docs/spec/sections/", (".tex",)), True),
        Rule("notebooks", tree("notebooks/", (".ipynb",)), False),
    ]


def run_git(root: Path, *args: str) -> list[str] | None:
    """Output lines of a read-only git command, or None when git is unavailable."""
    try:
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return [line for line in done.stdout.splitlines() if line]


def find_root(start: Path) -> Path | None:
    """Walk up from `start` to the first folder that holds PROJECT_DIR/MANIFEST."""
    for candidate in (start, *start.parents):
        if (candidate / PROJECT_DIR / MANIFEST).is_file():
            return candidate
    return None


def verify_scope(root: Path) -> str | None:
    """A message when `root` is not the project, or None when it is."""
    manifest = root / PROJECT_DIR / MANIFEST
    if not manifest.is_file():
        return f"{manifest} is missing: this workspace is not the {PROJECT_NAME} project"
    pattern = NAME_PATTERN.format(name=re.escape(PROJECT_NAME))
    text = manifest.read_text(encoding="utf-8")
    if not re.search(pattern, text, flags=re.MULTILINE):
        return f"{manifest} does not declare {PROJECT_NAME}: not the {PROJECT_NAME} project"
    return None


def local_only(span: str) -> bool:
    """Whether a path is made on each computer and is never in the repository."""
    prefixes = tuple(PREFIX + folder for folder in LOCAL_ONLY) + (".git/",)
    return any(span.startswith(p) or span.rstrip("/") + "/" == p for p in prefixes)


def absent_ok(span: str) -> bool:
    """True for a path the map names because it is absent, and a boundary depends on that."""
    return span.startswith(tuple(PREFIX + p for p in ABSENT_ON_PURPOSE))


def tracked_files(root: Path) -> tuple[list[str], bool]:
    """The coverage baseline and whether it came from git. Without git it is every file on disk."""
    listed = run_git(root, "ls-files")
    if listed is not None:
        return sorted(listed), True
    found = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        if local_only(rel) or any(d in rel for d in DEBRIS):
            continue
        found.append(rel)
    return sorted(found), False


def looks_like_path(span: str) -> bool:
    """True for a file or folder reference, false for a command, flag or identifier."""
    if span.startswith("-") or any(c in span for c in "<> ") or not PATH_CHARS.match(span):
        return False
    # A bare dotfile such as .gitignore has no slash and no suffix, but is still a path.
    return "/" in span or span.endswith(BARE_PATH_SUFFIXES) or DOTFILE.fullmatch(span) is not None


def path_exists(root: Path, span: str, tracked: list[str]) -> bool:
    """A literal path must exist on disk; a glob must match a tracked or on-disk file."""
    if "*" in span:
        return any(fnmatch.fnmatchcase(name, span) for name in tracked) or any(root.glob(span))
    return (root / span).exists()


def covers(span: str, path: str, folder_ok: bool = True) -> bool:
    """Whether an indexed span accounts for a file: itself, a glob, or (if allowed) its folder."""
    if "*" in span:
        return fnmatch.fnmatchcase(path, span)
    return span == path or (folder_ok and span.endswith("/") and path.startswith(span))


def skill_pointers(skill_dir: Path) -> list[str]:
    """Files inside the skill folder that SKILL.md names, relative to the skill folder."""
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return []
    text = skill_md.read_text(encoding="utf-8")
    return sorted(set(re.findall(r"`((?:references|scripts|templates)/[A-Za-z0-9_./-]+)`", text)))


def make_targets(root: Path) -> tuple[set[str], list[str]]:
    """Every target declared by MAKE_TARGET_SOURCES, plus any Makefile that is missing."""
    found: set[str] = set()
    missing: list[str] = []
    for rel in MAKE_TARGET_SOURCES:
        path = root / PREFIX / rel
        if not path.is_file():
            missing.append(rel)
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if hit := TARGET_RULE.match(line):
                found.add(hit.group(1))
            elif phony := TARGET_PHONY.match(line):
                found.update(phony.group(1).split())
    return found, missing


def ignored_sources(root: Path) -> list[str]:
    """Files on disk in a checked tree that git ignores, so a clone would be missing them."""
    listed = run_git(root, "ls-files", "--others", "--ignored", "--exclude-standard")
    if listed is None:
        return []
    trees = tuple(PREFIX + t for t in CHECKED_TREES)
    ok = tuple(PREFIX + p for p in IGNORED_OK)
    return sorted(
        p
        for p in listed
        if p.startswith(trees) and not p.startswith(ok) and not any(d in p for d in DEBRIS)
    )


def check(root: Path, map_path: Path, skill_dir: Path) -> tuple[list[str], list[str], list[str]]:
    """(failures, notes, passes) for a root and a map."""
    failures: list[str] = []
    notes: list[str] = []
    passes: list[str] = []
    if not map_path.is_file():
        return [f"map not found: {map_path}"], notes, passes
    text = map_path.read_text(encoding="utf-8")
    spans = [m.group(1).strip() for m in SPAN.finditer(text)]
    paths = sorted({s for s in spans if looks_like_path(s)})
    tracked, from_git = tracked_files(root)
    if not from_git:
        notes.append("not a git checkout: the baseline is every file on disk, ignored included")

    missing = [
        s
        for s in paths
        if not local_only(s) and not absent_ok(s) and not path_exists(root, s, tracked)
    ]
    failures += [f"indexed path does not exist: {s}" for s in missing]
    returned = [s for s in paths if absent_ok(s) and (root / s).exists()]
    failures += [f"named as absent but present: {s}; the boundary is stale" for s in returned]
    if not missing and not returned:
        passes.append(f"paths: {len(paths)} indexed paths exist, local-only, or absent as recorded")

    active = rules()
    indexed = [s for s in paths if not local_only(s)]
    for rule in active:
        required = [p for p in tracked if rule.match(p)]
        if not required:
            notes.append(f"rule matches no tracked file (fix it or delete it): {rule.name}")
            continue
        gaps = [p for p in required if not any(covers(s, p, rule.folder_ok) for s in indexed)]
        failures += [f"not indexed ({rule.name}): {p}" for p in gaps]
        if not gaps:
            passes.append(f"coverage: {rule.name}: {len(required)} tracked files covered")

    declared, without_makefile = make_targets(root)
    if without_makefile:
        failures += [
            f"{path} is missing, so make targets cannot be checked" for path in without_makefile
        ]
    else:
        cited = sorted(set(TARGET_MENTION.findall(text)))
        unknown = [target for target in cited if target not in declared]
        failures += [f"make target named in the map does not exist: {target}" for target in unknown]
        if not unknown:
            passes.append(f"targets: {len(cited)} make targets named, all declared")

    hidden = ignored_sources(root)
    failures += [f"ignored and untracked, missing from a clone: {p}" for p in hidden]
    if not hidden:
        passes.append("ignored: no ignored source, script or document files on disk")

    # A span such as `scripts/README.md` may name a file in the repository rather than in this
    # skill; only a span that resolves inside neither place is a dead pointer.
    pointers = [
        p
        for p in skill_pointers(skill_dir)
        if not (skill_dir / p).is_file() and not (root / p).exists()
    ]
    failures += [f"SKILL.md points at {p}, absent here and in the repo" for p in pointers]
    if not pointers:
        passes.append("skill: files named by SKILL.md exist")

    listed = run_git(root, "ls-files", "--others", "--exclude-standard") or []
    for path in sorted(listed):
        for rule in active:
            if rule.match(path) and not any(covers(s, path, rule.folder_ok) for s in indexed):
                notes.append(f"untracked, not in the baseline yet: {path}")
                break
    return failures, notes, passes


class Args(argparse.Namespace):
    """The options of the command line."""

    root: Path | None = None
    map_path: Path | None = None


def main(argv: list[str] | None = None) -> int:
    """Compare the map with the checkout and return the exit status."""
    skill_dir = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Check the repository map against the checkout.")
    _ = parser.add_argument(
        "--root", type=Path, help="git root, or any folder that holds the project"
    )
    _ = parser.add_argument(
        "--map", type=Path, dest="map_path", help="map file; default references/repository-map.md"
    )
    args = parser.parse_args(argv, namespace=Args())

    root = args.root.resolve() if args.root else find_root(skill_dir)
    if root is None:
        print(
            f"scope error: no {PROJECT_DIR}/{MANIFEST} above {skill_dir}; pass --root",
            file=sys.stderr,
        )
        return 2
    problem = verify_scope(root)
    if problem:
        print(f"scope error: {problem}", file=sys.stderr)
        return 2
    print(f"scope ok: {PROJECT_NAME} project at {root}")

    map_path = (args.map_path or skill_dir / "references" / "repository-map.md").resolve()
    failures, notes, passes = check(root, map_path, skill_dir)
    for line in passes:
        print(f"PASS  {line}")
    for line in notes:
        print(f"NOTE  {line}")
    for line in failures:
        print(f"FAIL  {line}")
    if failures:
        print(f"\n{len(failures)} failure(s): update {map_path.name} or fix the checkout")
        return 1
    print("\nmap matches the checkout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
