"""Settings that make a run repeat exactly on the same machine (plan chapter 09, Ch3 3.5.5).

The seed fixes every random number (:mod:`ambagai.engine.seeds`), but torch can still give slightly
different sums: several threads add numbers in a changing order, and some operations have a faster
version that does not repeat. These settings close both gaps.
"""

from __future__ import annotations

import os

import torch

from ambagai.config.schema import EngineConfig

# On a GPU the matrix library repeats its results only with this fixed work space. It is read when
# the GPU is first used, so it has to be set before any tensor goes there.
_GPU_WORKSPACE_VARIABLE = "CUBLAS_WORKSPACE_CONFIG"
_GPU_WORKSPACE = ":4096:8"


def pin_determinism(config: EngineConfig) -> None:
    """Make torch repeat its results in this process. Call it before a model is built.

    One thread is used in every run, because the runs themselves are what goes side by side (one
    process per run, M6). With ``engine.deterministic`` on, torch also refuses an operation that
    cannot repeat, with an error naming it, instead of quietly giving another result.

    The settings hold for the whole process, until the next call.

    Args:
        config: the ``engine`` section.
    """
    torch.set_num_threads(1)
    if config.deterministic:
        os.environ.setdefault(_GPU_WORKSPACE_VARIABLE, _GPU_WORKSPACE)
    torch.use_deterministic_algorithms(config.deterministic)
