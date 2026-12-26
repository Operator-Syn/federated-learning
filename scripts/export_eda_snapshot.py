#!/usr/bin/env python3
"""Execute a notebook and keep a PDF snapshot of that run.

The committed notebook is stored with its outputs stripped, which makes it a record of the
code and not of any particular run. This script runs the notebook and writes the rendered
result to a timestamped PDF, so a copy of the run survives the strip and a reader can see
what the numbers actually looked like on the day they were produced.

Every invocation is a new run and therefore a new file. The target name carries a UTC
timestamp down to the second, and the file is created exclusively, so a second run can
never overwrite the first — two runs an hour apart are two records, which is the point.

The PDF is written under ``runs/``, which git ignores, because a rendered run shows values and
station names from the partner's records.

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
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NOTEBOOK = REPO_ROOT / "notebooks" / "01-lrd-eda.ipynb"
# runs/ is git-ignored: a render shows values from the partner's records, so it stays local.
DEFAULT_OUT_DIR = REPO_ROOT / "runs" / "eda-snapshots"


def snapshot_path(out_dir: Path, notebook: Path, when: datetime) -> Path:
    """Return the timestamped path this run will occupy.

    Args:
        out_dir: directory holding the snapshots.
        notebook: notebook being exported, whose stem names the file.
        when: the moment the run started.

    Returns:
        A path ending in ``<stem>-<UTC stamp>Z.pdf``.
    """
    stamp = when.strftime("%Y%m%dT%H%M%SZ")
    return out_dir / f"{notebook.stem}-{stamp}.pdf"


def export(notebook: Path, target: Path, *, execute: bool) -> None:
    """Render the notebook to PDF and place it at ``target`` without overwriting.

    The conversion runs in a scratch directory: nbconvert writes where it is told, and a
    snapshot must never be replaced by a later run.

    Pandoc 3.14 emits ``\\def\\LTcaptype{none}`` for a table with no caption, and current
    TeX Live reads that argument as a counter name, so xelatex aborts with "No counter
    'none' defined". Declaring the counter before ``\\begin{document}`` is the documented
    workaround and costs nothing when the table is absent.

    Args:
        notebook: notebook to render.
        target: final path, which must not already exist.
        execute: run the notebook before rendering it.

    Raises:
        FileExistsError: when ``target`` already exists, which happens only if two runs
            started in the same second.
        RuntimeError: when nbconvert or xelatex fails, carrying that tool's own output.
    """
    if target.exists():
        raise FileExistsError(f"refusing to overwrite an existing snapshot: {target}")

    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        tex_path = work / "run.tex"
        command = [
            "jupyter",
            "nbconvert",
            "--to",
            "latex",
            # The notebook keeps the code; the snapshot's job is to show what the run produced,
            # so hiding input turns twenty pages of source into a readable record.
            "--no-input",
            "--output",
            str(tex_path),
        ]
        if execute:
            command += ["--execute", "--ExecutePreprocessor.timeout=900"]
        command.append(str(notebook))

        # No MPLBACKEND here: the notebook selects the inline backend itself, and forcing Agg
        # would silently drop every figure from the rendered record.
        env = dict(os.environ)
        result = subprocess.run(command, capture_output=True, text=True, check=False, env=env)
        if result.returncode != 0 or not tex_path.exists():
            raise RuntimeError(f"nbconvert failed ({result.returncode}):\n{result.stderr[-2000:]}")

        latex = tex_path.read_text(encoding="utf-8")

        # A contents page, inserted once, after the title block when there is one.
        if "\\tableofcontents" not in latex:
            anchor = "\\maketitle" if "\\maketitle" in latex else "\\begin{document}"
            latex = latex.replace(anchor, anchor + "\n\\tableofcontents\n\\newpage", 1)

        # Pandoc 3.14 emits \def\LTcaptype{none} for a table without a caption, and current
        # TeX Live reads that argument as a counter name, so xelatex aborts. Declaring the
        # counter costs nothing when the pattern is absent.
        if "\\LTcaptype{none}" in latex and "\\newcounter{none}" not in latex:
            latex = latex.replace("\\begin{document}", "\\newcounter{none}\n\\begin{document}", 1)

        tex_path.write_text(latex, encoding="utf-8")

        # Twice, because longtable and the table of contents need a second pass to settle.
        for _ in range(2):
            build = subprocess.run(
                ["xelatex", "-interaction=nonstopmode", tex_path.name],
                cwd=work,
                capture_output=True,
                text=True,
                check=False,
            )
            if build.returncode != 0 or not (work / "run.pdf").exists():
                raise RuntimeError(f"xelatex failed:\n{build.stdout[-2000:]}")
        payload = (work / "run.pdf").read_bytes()

    # Create the destination exclusively: if a file appeared at this path since the check
    # above, this raises instead of replacing a record someone else may already cite.
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "xb") as handle:
        handle.write(payload)


def main() -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--no-execute",
        action="store_true",
        help="render the notebook as saved instead of re-running it",
    )
    args = parser.parse_args()

    started = datetime.now(UTC)
    notebook = args.notebook.resolve()
    target = snapshot_path(args.out_dir.resolve(), notebook, started)

    try:
        export(notebook, target, execute=not args.no_execute)
    except (FileExistsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
    size = target.stat().st_size
    print(f"snapshot: {target}")
    print(f"bytes: {size:,}  sha256: {digest}…")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
