"""The whole study in small: Experiments 1 to 3 with runs that count as the full sets.

The settings that make the experiments small are written into a copy of ``configs/``, so they are
the experiments' own. Everything that only happens with a full set then happens in a test too: tau
is written, Experiment 2 chooses, and Experiment 3 reads both.
"""

from __future__ import annotations

import io
import shutil
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml
from matplotlib import image

from ambagai.config.loader import CONFIG_DIR_ENV, deep_merge, given_settings
from ambagai.experiments.exp2 import choice
from ambagai.reporting import exp2 as reporting_exp2
from ambagai.reporting import figures
from ambagai.study.remake import STUDY
from tests.small_plans import copy_dataset


def _one_point() -> bytes:
    """Return a PNG with a single point."""
    buffer = io.BytesIO()
    image.imsave(buffer, np.zeros((1, 1, 3)), format="png")
    return buffer.getvalue()


PICTURES = {"png": _one_point(), "pdf": b"%PDF-1.4\n%%EOF\n"}
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# One configuration, whose runs Experiment 3 has done too, so Experiment 2 has to choose it.
ONE_CELL = (
    "exp2.mechanisms=[f3ast]",
    "exp2.K_grid=[10]",
    "exp2.rho_grid=[0.1]",
    "exp2.max_extensions=0",
)


def write_own_configs(place: Path, settings: Sequence[str]) -> Path:
    """Copy ``configs/`` and give the three experiments other settings of their own.

    Args:
        place: the folder to make.
        settings: ``key=value`` strings.

    Returns:
        The folder, for ``AMBAGAI_CONFIG_DIR``.
    """
    shutil.copytree(CONFIGS, place)
    given = given_settings(None, settings)
    # An experiment's own file wins over base.yaml, and both have some of these settings.
    for name in ("base", *(f"experiments/{one}" for one in STUDY)):
        file = place / f"{name}.yaml"
        own = deep_merge(yaml.safe_load(file.read_text(encoding="utf-8")), given)
        file.write_text(yaml.safe_dump(own), encoding="utf-8")
    return place


def enter_study(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Work in a project from :func:`build_study` with its own settings, until the test ends.

    Args:
        root: the project.
        monkeypatch: undoes everything after the test.
    """
    monkeypatch.setenv(CONFIG_DIR_ENV, str(root / "configs"))
    monkeypatch.chdir(root)
    # After two rounds most stations were never selected, so no configuration would be feasible.
    for module in (choice, reporting_exp2):
        monkeypatch.setattr(module, "is_feasible", lambda outcome, target, feasible_if: True)


def draw_nothing(monkeypatch: pytest.MonkeyPatch, *roots: Path) -> None:
    """Write the same small picture for every figure, because drawing takes most of the time.

    Args:
        monkeypatch: undoes it after the test.
        roots: projects whose stored figures become that picture too.
    """
    monkeypatch.setattr(figures, "_drawn", lambda figure, kind: PICTURES[kind])
    for root in roots:
        for path in (root / "results").rglob("figures/F-*"):
            if (picture := PICTURES.get(path.suffix[1:])) is not None:
                path.write_bytes(picture)


def build_study(small_experiments: tuple[Path, list[str]], place: Path) -> Path:
    """Put the runs of all three experiments and their settings into one project.

    Args:
        small_experiments: the shared fixture with the runs of Experiments 1 and 3.
        place: a folder that does not exist yet.

    Returns:
        The project root, with its settings in ``configs/`` and no results yet.
    """
    root, changed = small_experiments
    study = copy_dataset(root, place)
    shutil.rmtree(study / "results")
    [chosen] = (study / "runs/exp3").glob("f3ast_S2_*")
    shutil.copytree(chosen, study / "runs/exp2" / chosen.name)
    write_own_configs(study / "configs", [*changed, *ONE_CELL])
    return study
