#!/usr/bin/env python3
"""Run a notebook and keep one PDF of the latest run.

The committed notebook is stored with its outputs stripped, so it records the code and not a
run. This script runs the notebook and renders the result to a PDF, so a reader can see what
the numbers looked like.

There is one PDF per notebook, with a fixed name, and each run replaces it. The date of the run
and the commit it came from are printed under the title, so the file says which version it is.
The old PDF is replaced only after the new one has been built: a run that fails leaves it as it
was.

The PDF is written under ``runs/``, which git ignores, because a rendered run shows values and
station ids from the partner's records.

Usage:
    export_eda_snapshot.py [--notebook PATH] [--out-dir PATH] [--no-execute]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK = REPO_ROOT / "notebooks" / "01-lrd-eda.ipynb"
# runs/ is git-ignored: a render shows values from the partner's records, so it stays local.
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "eda-snapshots"
# The two passes let longtable and the table of contents settle.
XELATEX_PASSES = 2
# Layout for a page instead of a screen. The headings already carry their numbers and the run line
# carries the date, so LaTeX adds neither. Wide tables get small type, and a long column name may
# break after an underscore so that it stays inside its own column.
PAGE_STYLE = r"""
\usepackage{etoolbox}
\geometry{margin=0.7in}
\setcounter{secnumdepth}{-1}
\date{}
\let\plainunderscore\_
\AtBeginEnvironment{longtable}{\scriptsize\def\_{\plainunderscore\allowbreak}}
"""


def pdf_path(out_dir: Path, notebook: Path) -> Path:
    """Return the one path that every run of ``notebook`` writes to."""
    return out_dir / f"{notebook.stem}.pdf"


def git_output(*args: str) -> str | None:
    """Return what a git command prints, or None when git or the history is not there."""
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def describe_commit() -> str:
    """Name the commit the code is at, and say when tracked files differ from it."""
    commit = git_output("rev-parse", "--short=12", "HEAD")
    if not commit:
        return "an unknown commit"
    # Without this note, an edited notebook would pass for the committed one.
    changed = git_output("status", "--porcelain", "--untracked-files=no")
    return f"commit {commit}" + (" with uncommitted changes" if changed else "")


def describe_run(when: datetime, commit: str, *, executed: bool) -> str:
    """Return the line that tells a reader which run the PDF shows."""
    action = "Run" if executed else "Rendered without running"
    return f"{action} on {when.strftime('%Y-%m-%d at %H:%M (UTC%z)')} from {commit}."


def render_latex(notebook: Path, tex_path: Path, *, execute: bool) -> str:
    """Convert the notebook to LaTeX with nbconvert and return the text.

    Args:
        notebook: notebook to render.
        tex_path: where nbconvert writes the LaTeX and its figures.
        execute: run the notebook before rendering it.

    Raises:
        RuntimeError: when nbconvert fails, which includes a cell that raises.
    """
    # --no-input: the notebook keeps the code, and the PDF shows what the run produced.
    command = ["jupyter", "nbconvert", "--to", "latex", "--no-input", "--output", str(tex_path)]
    if execute:
        command += ["--execute", "--ExecutePreprocessor.timeout=900"]
    # No MPLBACKEND here: the notebook selects the inline backend itself, and forcing Agg
    # would silently drop every figure from the PDF.
    result = run_tool([*command, str(notebook)], cwd=REPO_ROOT)
    if result.returncode != 0 or not tex_path.exists():
        raise RuntimeError(f"nbconvert failed ({result.returncode}):\n{result.stderr[-2000:]}")
    return tex_path.read_text(encoding="utf-8")


def add_page_style(latex: str) -> str:
    """Add ``PAGE_STYLE`` at the end of the preamble, where it overrides nbconvert's settings."""
    return latex.replace("\\begin{document}", PAGE_STYLE + "\\begin{document}", 1)


def add_front_matter(latex: str, run_line: str) -> str:
    """Put the run line and a contents page after the title block, when there is one."""
    anchor = "\\maketitle" if "\\maketitle" in latex else "\\begin{document}"
    front = f"{anchor}\n\\begin{{center}}{run_line}\\end{{center}}"
    if "\\tableofcontents" not in latex:
        front += "\n\\tableofcontents\n\\newpage"
    return latex.replace(anchor, front, 1)


def declare_caption_counter(latex: str) -> str:
    """Declare the counter that Pandoc 3.14 names for a table without a caption.

    Pandoc emits ``\\def\\LTcaptype{none}`` there, and current TeX Live reads that argument as a
    counter name, so xelatex stops with "No counter 'none' defined". Text without the pattern
    comes back unchanged.
    """
    if "\\LTcaptype{none}" not in latex or "\\newcounter{none}" in latex:
        return latex
    return latex.replace("\\begin{document}", "\\newcounter{none}\n\\begin{document}", 1)


def compile_pdf(tex_path: Path) -> bytes:
    """Build the PDF next to ``tex_path`` with xelatex and return its bytes.

    Raises:
        RuntimeError: when xelatex fails or writes no PDF.
    """
    pdf = tex_path.with_suffix(".pdf")
    for _ in range(XELATEX_PASSES):
        build = run_tool(
            ["xelatex", "-interaction=nonstopmode", tex_path.name], cwd=tex_path.parent
        )
        if build.returncode != 0 or not pdf.exists():
            raise RuntimeError(f"xelatex failed:\n{build.stdout[-2000:]}")
    return pdf.read_bytes()


def run_tool(command: list[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run an outside program and return its result.

    Raises:
        RuntimeError: when the program is not installed.
    """
    try:
        # errors="replace": a TeX log can hold bytes that are not UTF-8.
        return subprocess.run(
            command,
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(f"{command[0]} is not installed or not on PATH") from exc


def replace_file(target: Path, payload: bytes) -> None:
    """Put ``payload`` at ``target`` in one step, so a reader never finds half a file.

    The bytes go to a temporary file in the same folder first, because a rename is only atomic
    within one file system. If anything fails, the old ``target`` stays and the temporary file
    is removed.

    Raises:
        OSError: when the folder can't be written, or on Windows when the old PDF is open.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.stem}-", suffix=".tmp")
    scratch = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
        os.replace(scratch, target)
    finally:
        scratch.unlink(missing_ok=True)


def build_pdf(notebook: Path, run_line: str, *, execute: bool) -> bytes:
    """Render the notebook in a scratch folder and return the finished PDF.

    Raises:
        RuntimeError: when a step fails, carrying that tool's own output.
    """
    with tempfile.TemporaryDirectory() as scratch:
        tex_path = Path(scratch) / "run.tex"
        latex = render_latex(notebook, tex_path, execute=execute)
        latex = declare_caption_counter(add_page_style(add_front_matter(latex, run_line)))
        tex_path.write_text(latex, encoding="utf-8")
        return compile_pdf(tex_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--no-execute",
        action="store_true",
        help="render the notebook as saved instead of re-running it",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the PDF, then replace the previous one."""
    args = parse_args(argv)
    execute = not args.no_execute
    notebook = args.notebook.resolve()
    target = pdf_path(args.out_dir.resolve(), notebook)
    run_line = describe_run(datetime.now().astimezone(), describe_commit(), executed=execute)

    try:
        payload = build_pdf(notebook, run_line, execute=execute)
        replace_file(target, payload)
    except (OSError, RuntimeError) as exc:
        kept = f"\nThe previous PDF is unchanged: {target}" if target.exists() else ""
        print(f"error: {exc}{kept}", file=sys.stderr)
        return 1

    print(f"pdf: {target}")
    print(run_line)
    print(f"bytes: {len(payload):,}  sha256: {hashlib.sha256(payload).hexdigest()[:16]}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
