"""Tie torch's own random numbers to one of the run's named streams.

PyTorch draws starting weights and dropout masks from one global generator. Seeding it from a
named stream makes them follow the run's seed (plan chapter 09), and putting the old state back
afterwards means that no other part of the program notices.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import torch

# The seeds a torch generator is given: any whole number below this.
_SEED_LIMIT = 2**63


@contextmanager
def torch_seeded_from(rng: np.random.Generator) -> Iterator[None]:
    """Run a block with torch's generator seeded by one number from ``rng``.

    Args:
        rng: The named stream, moved forward by one draw.

    Yields:
        Nothing; torch's earlier random state is back when the block ends.
    """
    # Without devices=[] torch would also save the state of every GPU, on every call.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(rng.integers(_SEED_LIMIT)))
        yield
