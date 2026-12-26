"""Show results in a notebook cell: Markdown text, tables and saved figures."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display
from matplotlib.figure import Figure

from fl_thesis.eda.render import markdown_table
from fl_thesis.viz.figures import save_figure


def show_text(text: str) -> None:
    """Display a Markdown string."""
    display(Markdown(text))


def show_table(frame: pd.DataFrame, decimals: int = 1) -> None:
    """Display a table as Markdown, so the PDF snapshot carries a table and not a code block."""
    show_text(markdown_table(frame, decimals))


def show_figure(figure: Figure, path: Path) -> None:
    """Save a figure and display the saved file."""
    display(Image(filename=str(save_figure(figure, path)), width=800))
