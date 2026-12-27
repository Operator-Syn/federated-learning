"""Make a thesis figure and write it as PNG and PDF, with the runs it comes from (plan chapter 12).

Every figure starts with :func:`thesis_style` and ends with :func:`write_figure`. What is drawn in
between is the business of the figure's own module.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib import resources
from io import BytesIO
from pathlib import Path

from matplotlib import style
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ambagai.logging.events import log_event
from ambagai.logging.finished_run import FinishedRun
from ambagai.logging.whole_files import write_whole
from ambagai.reporting.origin import TRIAL_MARK, marked_title, write_origin

_LOG = logging.getLogger(__name__)

STYLE_FILE = "style.mplstyle"
# Per kind of file, the notes that matplotlib would add: its version and the time. Without them the
# same runs give the same bytes.
_NO_NOTES = {
    "png": {"Software": None},
    "pdf": {"Creator": None, "Producer": None, "CreationDate": None},
}
_WIDTH = 7.2  # inches, for a page with its margins
_PANEL_HEIGHT = 1.9
_PANELS_IN_A_ROW = 4


@contextmanager
def thesis_style() -> Iterator[None]:
    """Draw with the style of the thesis inside the block, whatever this computer's own style is.

    Yields:
        Nothing; every figure made in the block has the style.
    """
    path = resources.files("ambagai.reporting") / STYLE_FILE
    with style.context(["default", str(path)]):
        yield


def scenario_panels(
    labels: Sequence[str], xlabel: str = "", ylabel: str = ""
) -> tuple[Figure, list[Axes]]:
    """Make a figure with one panel per scenario, all with the same axes.

    Args:
        labels: the short names of the scenarios, the titles of the panels.
        xlabel: what the horizontal axes show, written under the lowest panel of each column.
        ylabel: what the vertical axes show, written once for all.

    Returns:
        The figure and its panels in the order of the labels.
    """
    columns = min(_PANELS_IN_A_ROW, len(labels))
    rows = -(-len(labels) // columns)
    # Made without pyplot, so no window system is ever looked for.
    figure = Figure(figsize=(_WIDTH, 0.7 + _PANEL_HEIGHT * rows), layout="constrained")
    grid = figure.subplots(rows, columns, sharex=True, sharey=True, squeeze=False).flatten()
    for axes in grid[len(labels) :]:
        axes.remove()
    panels = list(grid[: len(labels)])
    for axes, label in zip(panels, labels, strict=True):
        axes.set_title(label)
    for axes in panels[-columns:]:
        axes.set_xlabel(xlabel)
        # A shared axis has its numbers in the last row only, where a panel can be missing.
        axes.tick_params(labelbottom=True)
    figure.supylabel(ylabel, fontsize="medium")
    return figure, panels


def _mark_trial(figure: Figure) -> None:
    """Write the trial mark across the top of a figure, so that a copied picture keeps it."""
    figure.suptitle(TRIAL_MARK, x=0.01, ha="left", color="#c0392b", fontweight="bold", fontsize=10)


def _drawn(figure: Figure, kind: str) -> bytes:
    """Return the figure as the bytes of one kind of file."""
    buffer = BytesIO()
    figure.savefig(buffer, format=kind, metadata=_NO_NOTES[kind])
    return buffer.getvalue()


def write_figure(
    folder: Path,
    name: str,
    figure: Figure,
    title: str,
    runs: Sequence[FinishedRun],
    why_trial: Sequence[str] = (),
) -> Path:
    """Write ``<name>.png``, ``<name>.pdf`` and ``<name>.meta.json``, replacing earlier ones.

    Call it inside :func:`thesis_style`, because some of the style is read only while writing.

    Args:
        folder: where they go; created when needed.
        name: the file name without an ending.
        figure: the figure.
        title: what it shows. It goes into the meta file and not into the picture, because the
            thesis puts a caption below it.
        runs: every run it comes from.
        why_trial: why it shows no results. With a reason, the picture and the meta file are marked.

    Returns:
        The path of the PNG.
    """
    folder.mkdir(parents=True, exist_ok=True)
    if why_trial:
        _mark_trial(figure)
    for kind in _NO_NOTES:
        write_whole(folder / f"{name}.{kind}", _drawn(figure, kind))
    write_origin(folder, name, title, runs, why_trial)
    log_event(
        _LOG,
        "figure_written",
        f"wrote {name}: {marked_title(title, why_trial)} (from {len(runs)} runs)",
        name_of_figure=name,
        runs=[f"{run.condition_id}/seed_{run.seed}" for run in runs],
        why_trial=list(why_trial),
    )
    return folder / f"{name}.png"
