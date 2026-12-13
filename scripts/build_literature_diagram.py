"""Generate the Mermaid process diagram from the method logs.

The diagram in the note is the simplified view of the same facts the SVG carries: two routes into
one set, then the checks. Its numbers are typed nowhere — this writes the file from the logs, and
``check_literature_method`` refuses a note whose fenced block disagrees with it, for the same reason
the figure is generated: a hand-typed diagram is a second copy of a count.

Run from the repository root:

    uv run python scripts/build_literature_diagram.py

Writes ``docs/literature/method/literature-process.mmd``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_literature_figure import METHOD, REPO_ROOT, counts  # noqa: E402

OUTPUT = METHOD / "literature-process.mmd"


def diagram(n: dict[str, int]) -> str:
    """Return the diagram, with every count taken from the logs."""
    by_reading = n["cited"] - n["found"]
    window = (
        f"{n['in_window']} inside the window<br/>"
        f"{n['foundational']} foundational, {n['statute']} statute, {n['outside']} outside"
    )
    lines = [
        "flowchart TB",
        '    REF["Chapter 1 and Chapter 2<br/>reference lists"]',
        f'    LIB["Library: {n["held"]} PDFs<br/>searched for, found and downloaded"]',
        '    SS["Nine strings, run 2026-12-13<br/>OpenAlex and Crossref"]',
        f'    REC["{n["retrieved"]:,} records<br/>{n["distinct"]:,} after deduplication"]',
        '    SNOW["Read by topic and by citation<br/>chaining, backward then forward"]',
        f'    R1["{by_reading} of the {n["cited"]} reached by reading"]',
        f'    R2["{n["found"]} of the {n["cited"]} returned by the strings"]',
        f'    CITED["{n["cited"]} works cited"]',
        f'    REG["{n["registry"]} resolve by DOI<br/>title, year and author agree"]',
        f'    WEB["{n["web"]} traced to a web page<br/>engine, query and date recorded"]',
        f'    WIN["{window}"]',
        "",
        "    SS --> REC",
        "    REC --> R2",
        "    LIB --> SNOW",
        "    SNOW --> R1",
        "    REF --> CITED",
        "    R1 --> CITED",
        "    R2 --> CITED",
        "    CITED --> REG",
        "    CITED --> WEB",
        "    REG --> WIN",
        "    WEB --> WIN",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Write the diagram and report where it landed."""
    OUTPUT.write_text(diagram(counts()), encoding="utf-8")
    print(f"{OUTPUT.relative_to(REPO_ROOT)} written from the logs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
