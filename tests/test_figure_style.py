"""Every figure of the project has the style of the thesis, whichever part draws it."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import rcParams
from matplotlib.colors import to_hex
from PIL import Image

from ambagai.experiments.check2.figure import draw_figure
from ambagai.reporting.looks import TIER_LOOKS
from ambagai_eda.eda.figures import co_surge_figure, zero_share_figure
from ambagai_eda.viz.figures import availability_figure, save_figure


def picture_of_check2(folder: Path) -> bytes:
    """The figure of validation check 2 for two stations."""
    stations = pd.DataFrame(
        {
            "scenario": ["S0", "S0"], "station": [0, 1], "tier": ["high", "low"],
            "assigned": [1.0, 0.5], "observed": [1.0, 0.4],
            "gap": [0.0, -0.1], "limit": [0.0, 0.2],
        }
    )  # fmt: skip
    return draw_figure(stations)


def picture_of_the_exploration(folder: Path) -> bytes:
    """A figure of the exploratory notebook, saved the way it does."""
    return save_figure(co_surge_figure(pd.Series([1, 1, 2])), folder / "a.png").read_bytes()


def picture_of_the_workspace_check(folder: Path) -> bytes:
    """The figure of the first notebook."""
    return save_figure(availability_figure(np.array([3, 4, 5])), folder / "b.png").read_bytes()


@pytest.mark.parametrize(
    "draw", [picture_of_check2, picture_of_the_exploration, picture_of_the_workspace_check]
)
def test_a_figure_outside_the_reports_has_300_dpi(
    draw: Callable[[Path], bytes], tmp_path: Path
) -> None:
    """The style decides, and this computer's own settings are the same afterwards."""
    before = dict(rcParams)
    with Image.open(BytesIO(draw(tmp_path))) as picture:
        assert picture.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    assert dict(rcParams) == before


def zero_shares() -> pd.DataFrame:
    """Three made-up stations. The lowest share belongs to the low tier, so the order is mixed."""
    return pd.DataFrame(
        {
            "station_id": ["a", "b", "c"],
            "zero_share": [0.3, 0.1, 0.2],
            "tier": ["high", "low", "medium"],
        }
    )


def test_the_notebook_gives_every_tier_its_colour() -> None:
    """From the lowest share to the highest: low, medium, high, as in the reports."""
    [axes] = zero_share_figure(zero_shares()).axes
    wanted = [TIER_LOOKS[tier].colour for tier in ("low", "medium", "high")]
    assert [to_hex(bar.get_facecolor()) for bar in axes.patches] == wanted


def test_the_figures_of_the_notebooks_use_the_serif_font() -> None:
    """The font is fixed while drawing, so saving in the style alone would be too late."""
    for figure in (
        co_surge_figure(pd.Series([1, 1, 2])),
        availability_figure(np.array([3, 4])),
        zero_share_figure(zero_shares()),
    ):
        [axes] = figure.axes
        assert axes.title.get_fontfamily() == axes.xaxis.label.get_fontfamily() == ["serif"]
        assert not axes.spines["top"].get_visible()
