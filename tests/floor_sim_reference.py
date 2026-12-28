"""Run the floor simulation that Chapter 3 was written with, as it stands in the repository.

``docs/plan/reference/data-check-scripts/floor_sim.py`` was written before this package and shares
no code with it, so it is a second opinion on F3AST and the floor. It reads partner files when it is
started, so only its function ``run`` is taken out and given made-up stations here.
"""

from __future__ import annotations

import ast
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

SCRIPT = (
    Path(__file__).resolve().parent.parent
    / "docs/plan/reference/data-check-scripts/floor_sim.py"
)  # fmt: skip


def _function_run() -> ast.FunctionDef:
    """Find the script's function ``run``."""
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    [found] = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run"]
    return found


def reference_run(
    n_train: Sequence[int], chances: Sequence[float], k: int, rho: float, rounds: int, seed: int
) -> dict[str, Any]:
    """Play the script's own simulation of F3AST with the floor of Eq 3.12.

    Args:
        n_train: training rows of 47 stations; the script knows no other number.
        chances: each station's chance to be online.
        k: K.
        rho: the floor.
        rounds: T.
        seed: seed of the script's own availability draw.

    Returns:
        ``share`` (selections / T), ``r`` (final rates), ``fl`` (share of places the floor filled)
        and ``over`` (rounds with more than K stations behind).
    """
    total = sum(n_train)
    names: dict[str, Any] = {
        "random": random,
        "p": [rows / total for rows in n_train],
        "avail": {"test": list(chances)},
    }
    exec(compile(ast.Module([_function_run()], []), str(SCRIPT), "exec"), names)  # noqa: S102
    return names["run"]("running", "test", K=k, rho=rho, T=rounds, seed=seed)


def reference_availability(chances: Sequence[float], rounds: int, seed: int) -> NDArray[np.bool_]:
    """Draw the availability matrix that the script draws with this seed."""
    rng = random.Random(seed)
    return np.array([[rng.random() < chance for chance in chances] for _ in range(rounds)])
