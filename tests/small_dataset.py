"""A small prepared dataset with made-up numbers, for the tests that need a whole run.

It goes through the real ``data build``: two made-up workbooks with 47 made-up stations over the 24
months of the study. No partner data is involved, so these tests run in CI too.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ambagai.config.loader import load_config
from ambagai.config.schema import ResolvedConfig
from ambagai.data.pipeline import build
from tests.synthetic_workbooks import write_workbook

MEDICINES = ("Med A 10mg", "Med B 5mg")


def made_up_cell(station: int, band: int, month: int) -> tuple[object, object, object]:
    """Give one station-month's (allocation, distributed, registered).

    Registered patients move around a station's own level, with a few high and low months, so that
    all three demand levels occur. Some allocations are 0, more often at later stations, so the
    stations differ in their zero-allocation share.

    Args:
        station: station index from 0.
        band: year band from 0.
        month: month from 0.

    Returns:
        The three cell values; the same position always gives the same values.
    """
    rng = np.random.default_rng([station, band, month])
    registered = max(1, round((10 + station) * rng.choice([0.5, 1.0, 1.0, 1.0, 2.0])))
    allocation = 0 if rng.random() < station / 60 else registered
    return allocation, allocation, registered


def _mark_checks_passed(root: Path) -> None:
    """Clear the failed checks of the build.

    The expected counts describe the partner workbooks, so made-up ones cannot meet them, and a
    run refuses data with failed checks.

    Args:
        root: the project root of the build.
    """
    path = root / "data/processed/cleaning_log.json"
    log = json.loads(path.read_text())
    log["counts"]["fail"] = 0
    path.write_text(json.dumps(log))


def data_overrides(root: Path) -> list[str]:
    """Return the ``--set`` values that point a config at the small dataset.

    Args:
        root: the project root of the build.

    Returns:
        ``key=value`` strings.
    """
    return [
        f"data.raw_dir={root / 'data/raw'}",
        f"data.medicine_groups_file={root / 'groups.csv'}",
        # The dataset is the same whatever window the study uses.
        "features.input_window=3",
    ]


def small_config(root: Path, *overrides: str, experiment: str | None = None) -> ResolvedConfig:
    """Load the project config on the small dataset.

    Args:
        root: the project root of the build.
        *overrides: further ``key=value`` strings, applied last.
        experiment: experiment overlay, if any.

    Returns:
        The resolved config.
    """
    return load_config(experiment=experiment, overrides=[*data_overrides(root), *overrides])


def build_small_dataset(root: Path) -> None:
    """Write the workbooks and the medicine groups, and run the data build on them.

    Args:
        root: an empty folder that becomes the project root.
    """
    raw = root / "data" / "raw"
    raw.mkdir(parents=True)
    for medicine in MEDICINES:
        write_workbook(raw / f"{medicine}.xlsx", medicine, [2024, 2025], values=made_up_cell)
    lines = [f"{name},{name},Group {number}" for number, name in enumerate(MEDICINES, start=1)]
    (root / "groups.csv").write_text("\n".join(["medicine,display_name,group", *lines, ""]))
    build(small_config(root), root, strict=False)
    _mark_checks_passed(root)
    # Provenance hashes the list of workbooks. It is added after the build, which would otherwise
    # look for the partner files the real list names.
    (root / "data/lrd-manifest.json").write_text('{"files": []}\n')
